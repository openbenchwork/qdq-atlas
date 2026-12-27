"""Run exhaustive QDQ maps, classify differences, and aggregate criteria."""

from __future__ import annotations

import hashlib
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Callable, Iterable

import numpy as np

from . import __version__
from .configs import DOMAIN_SIZE, Config, generate_configs
from .engines import ORT_LEVEL_NAMES, OV_NAME, run_openvino, run_ort, runtime_info
from .model import build_onnx_model
from .reference import (
    decode_pair,
    hypothesis_maps,
    pair_grid,
)

RUNTIME_NAMES = (*ORT_LEVEL_NAMES, OV_NAME)
EXPLAINED_RUNTIME_CLASSES = {
    "clean",
    "zero_point_inside_rounding",
    "alt_stage_rounding",
}
NP_DTYPE = {"uint8": np.uint8, "int8": np.int8}


def _sha256_array(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _flatten(array: np.ndarray, config: Config) -> np.ndarray:
    if config.family == "per_axis":
        return np.asarray(array).reshape(len(config.params), DOMAIN_SIZE)
    return np.asarray(array).reshape(DOMAIN_SIZE)


def make_feeds(config: Config) -> dict[str, np.ndarray]:
    """Construct the two input tensors covering all ordered pairs."""

    x_flat, y_flat = pair_grid(config.dtype)
    x_grid = x_flat.reshape(256, 256).astype(NP_DTYPE[config.dtype])
    y_grid = y_flat.reshape(256, 256).astype(NP_DTYPE[config.dtype])
    if config.family == "per_axis":
        x = np.stack([x_grid] * len(config.params))
        y = np.stack([y_grid] * len(config.params))
    elif config.broadcast:
        x = x_grid
        y = y_grid[0:1, :]
    else:
        x = x_grid
        y = y_grid
    return {"x": np.ascontiguousarray(x), "y": np.ascontiguousarray(y)}


def _prior_art(config: Config, runtimes: dict[str, Any]) -> list[str]:
    labels: list[str] = []
    ov = runtimes[OV_NAME]
    if (
        ov["error"] is None
        and ov["diff_count"] > 0
        and ov["classification"] == "zero_point_inside_rounding"
    ):
        labels.append("openvino#38755")
    ort_fused_diff = any(
        runtimes[name]["error"] is None
        and runtimes[name]["diff_count"] > 0
        and runtimes[name]["classification"]
        in ("zero_point_inside_rounding", "alt_stage_rounding")
        for name in ("ort_enable_extended", "ort_enable_all")
    )
    if ort_fused_diff:
        ops = {config.op1}
        if config.op2 is not None:
            ops.add(config.op2)
        if ops == {"Mul"}:
            labels.append("candidate:qlinear_mul_rounding")
        elif "Add" in ops:
            labels.append("onnxruntime#34867")
            labels.append("onnxruntime#32132")
        else:
            labels.append("candidate:other_ort_fusion")
    return labels


def _overall_classification(runtimes: dict[str, Any], error_count: int) -> str:
    if error_count:
        return "engine_error"
    diff_names = [
        name for name, item in runtimes.items() if item["diff_count"] > 0
    ]
    if not diff_names:
        return "clean"
    if any(item["classification"] == "unexplained" for item in runtimes.values()):
        return "unexplained"
    ortb = any(
        runtimes[name]["diff_count"] > 0
        for name in ("ort_disable_all", "ort_enable_basic")
    )
    orta = any(
        runtimes[name]["diff_count"] > 0
        for name in ("ort_enable_extended", "ort_enable_all")
    )
    ovd = runtimes[OV_NAME]["diff_count"] > 0
    if ortb:
        return "ort_unfused_difference"
    if orta and ovd:
        return "ort_and_openvino_rounding"
    if orta:
        return "ort_only_rounding"
    if ovd:
        return "openvino_only_rounding"
    return "other"


def _witness(
    config: Config,
    reference: np.ndarray,
    maps: dict[str, np.ndarray],
    runtimes: dict[str, Any],
) -> dict[str, Any] | None:
    preference = (
        "ort_enable_all",
        OV_NAME,
        "ort_enable_extended",
        "ort_enable_basic",
        "ort_disable_all",
    )
    for runtime_name in preference:
        key = f"{runtime_name}/{config.id}"
        if key not in maps:
            continue
        flat = maps[key]
        differing = np.argwhere(flat != reference)
        if differing.size == 0:
            continue
        if config.family == "per_axis":
            channel = int(differing[0][0])
            pair_index = int(differing[0][1])
            ref_value = int(reference[channel, pair_index])
        else:
            channel = None
            pair_index = int(differing[0][0])
            ref_value = int(reference[pair_index])
        x, y = decode_pair(config.dtype, pair_index)
        values: dict[str, int | None] = {"reference": ref_value}
        for name in RUNTIME_NAMES:
            candidate = maps.get(f"{name}/{config.id}")
            if candidate is None:
                values[name] = None
            elif channel is not None:
                values[name] = int(candidate[channel, pair_index])
            else:
                values[name] = int(candidate[pair_index])
        alt_key = f"alt/{config.id}"
        if alt_key in maps:
            values["alt_hypothesis"] = (
                int(maps[alt_key][channel, pair_index])
                if channel is not None
                else int(maps[alt_key][pair_index])
            )
        return {
            "runtime": runtime_name,
            "x": x,
            "y": y,
            "channel": channel,
            "pair_index": pair_index,
            "values": values,
        }
    return None


def run_config(config: Config) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Build, run, and classify one configuration over its entire input domain."""

    hypotheses = hypothesis_maps(config)
    reference = hypotheses["spec"]
    alt_map = hypotheses["alt"]
    maps: dict[str, np.ndarray] = {
        f"reference/{config.id}": reference,
        f"alt/{config.id}": alt_map,
    }
    feeds = make_feeds(config)
    model = build_onnx_model(config)
    model_bytes = model.SerializeToString()
    model_sha256 = hashlib.sha256(model_bytes).hexdigest()

    runtimes: dict[str, Any] = {}
    error_count = 0
    for runtime_name in RUNTIME_NAMES:
        try:
            if runtime_name == OV_NAME:
                output = run_openvino(model_bytes, feeds)
            else:
                output = run_ort(model_bytes, feeds, runtime_name)
            flat = _flatten(output, config)
            if flat.shape != reference.shape:
                raise RuntimeError(
                    f"output shape {flat.shape} != reference shape {reference.shape}"
                )
            if flat.dtype != reference.dtype:
                raise RuntimeError(
                    f"output dtype {flat.dtype} != reference dtype {reference.dtype}"
                )
            maps[f"{runtime_name}/{config.id}"] = flat
            diff_count = int(np.count_nonzero(flat != reference))
            max_abs_diff = (
                int(
                    np.max(
                        np.abs(flat.astype(np.int64) - reference.astype(np.int64))
                    )
                )
                if diff_count
                else 0
            )
            matched = [
                name
                for name, hypothesis in hypotheses.items()
                if np.array_equal(flat, hypothesis)
            ]
            if diff_count == 0:
                classification = "clean"
            elif "alt" in matched:
                classification = "zero_point_inside_rounding"
            elif any(name.startswith("alt_") for name in matched):
                classification = "alt_stage_rounding"
            else:
                classification = "unexplained"
            runtimes[runtime_name] = {
                "name": runtime_name,
                "shape": list(flat.shape),
                "dtype": str(flat.dtype),
                "sha256": _sha256_array(flat),
                "diff_count": diff_count,
                "max_abs_diff": max_abs_diff,
                "matched_hypotheses": matched,
                "classification": classification,
                "error": None,
            }
        except Exception as exc:  # engine/runtime failure is recorded, never hidden
            error_count += 1
            runtimes[runtime_name] = {
                "name": runtime_name,
                "shape": None,
                "dtype": None,
                "sha256": None,
                "diff_count": None,
                "max_abs_diff": None,
                "matched_hypotheses": [],
                "classification": "engine_error",
                "error": f"{type(exc).__name__}: {exc}",
            }

    overall = _overall_classification(runtimes, error_count)
    witness = _witness(config, reference, maps, runtimes)
    result = {
        "config": config.to_dict(),
        "model_sha256": model_sha256,
        "reference": {
            "shape": list(reference.shape),
            "dtype": str(reference.dtype),
            "sha256": _sha256_array(reference),
            "formula": "saturate(round_to_even(x/scale)+zero_point)",
        },
        "alt_hypothesis": {
            "shape": list(alt_map.shape),
            "dtype": str(alt_map.dtype),
            "sha256": _sha256_array(alt_map),
            "formula": "saturate(round_to_even(x/scale+zero_point))",
        },
        "runtimes": runtimes,
        "classification": overall,
        "prior_art": _prior_art(config, runtimes),
        "witness": witness,
        "error_count": error_count,
    }
    return result, maps


def summarize_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    families = Counter(item["config"]["family"] for item in results)
    classifications = Counter(item["classification"] for item in results)
    runtime_diff_configs: dict[str, int] = {}
    total_diff_cells: dict[str, int] = {}
    max_diff_cells: dict[str, int] = {}
    for name in RUNTIME_NAMES:
        entries = [item["runtimes"][name] for item in results]
        runtime_diff_configs[name] = sum(
            1 for entry in entries if entry["diff_count"] and entry["diff_count"] > 0
        )
        total_diff_cells[name] = sum(
            entry["diff_count"] or 0 for entry in entries
        )
        max_diff_cells[name] = max(
            (entry["diff_count"] or 0 for entry in entries), default=0
        )
    pair_cells = sum(item["config"]["pair_count"] for item in results)
    return {
        "configs": len(results),
        "pair_cells_per_runtime": pair_cells,
        "map_arrays_stored": len(results) * (2 + len(RUNTIME_NAMES)),
        "families": dict(sorted(families.items())),
        "classifications": dict(sorted(classifications.items())),
        "clean_configs": classifications.get("clean", 0),
        "configs_with_disagreement": len(results)
        - classifications.get("clean", 0),
        "runtime_diff_configs": runtime_diff_configs,
        "total_diff_cells": total_diff_cells,
        "max_diff_cells": max_diff_cells,
        "engine_errors": sum(int(item["error_count"]) for item in results),
        "unexplained_configs": [
            item["config"]["id"]
            for item in results
            if item["classification"] == "unexplained"
            or any(
                entry["classification"] == "unexplained"
                for entry in item["runtimes"].values()
            )
        ],
    }


def evaluate_criteria(results: list[dict[str, Any]]) -> dict[str, Any]:
    engine_errors = sum(int(item["error_count"]) for item in results)
    clean_configs = sum(
        1 for item in results if item["classification"] == "clean"
    )
    unexplained: list[str] = []
    ort_basic_clean = True
    for item in results:
        for name, entry in item["runtimes"].items():
            if entry["classification"] not in EXPLAINED_RUNTIME_CLASSES:
                if entry["classification"] != "engine_error":
                    unexplained.append(f"{item['config']['id']}:{name}")
        basic = item["runtimes"]["ort_enable_basic"]
        if basic["error"] is not None or basic["diff_count"] != 0:
            ort_basic_clean = False
    mul_candidates = [
        item["config"]["id"]
        for item in results
        if "candidate:qlinear_mul_rounding" in item["prior_art"]
        and item["runtimes"]["ort_enable_basic"]["diff_count"] == 0
    ]
    add_known = [
        item["config"]["id"]
        for item in results
        if "onnxruntime#34867" in item["prior_art"]
    ]
    ov_known = [
        item["config"]["id"]
        for item in results
        if "openvino#38755" in item["prior_art"]
    ]
    per_axis_disagreement = [
        item["config"]["id"]
        for item in results
        if item["config"]["family"] == "per_axis"
        and item["runtimes"]["ort_enable_all"]["diff_count"] == 0
        and (item["runtimes"][OV_NAME]["diff_count"] or 0) > 0
    ]
    exhaustive = all(
        item["config"]["pair_count"]
        == DOMAIN_SIZE * len(item["config"]["params"])
        for item in results
    )
    criteria = {
        "published_config_maps": len(results) >= 100,
        "config_count": len(results),
        "exhaustive_domain_pairs": exhaustive,
        "domain_pairs_per_channel": DOMAIN_SIZE,
        "clean_control_configs": clean_configs,
        "engine_errors": engine_errors,
        "ort_unfused_matches_reference_all_configs": ort_basic_clean,
        "undefined_formula_maps": len(unexplained),
        "undefined_map_ids": sorted(unexplained),
        "known_ort_qlinearadd_tie_configs": len(add_known),
        "known_openvino_quantizelinear_tie_configs": len(ov_known),
        "candidate_qlinear_mul_rounding_configs": len(mul_candidates),
        "candidate_qlinear_mul_rounding_ids": sorted(set(mul_candidates)),
        "per_axis_runtime_disagreement_configs": len(per_axis_disagreement),
    }
    criteria["success"] = bool(
        criteria["published_config_maps"]
        and exhaustive
        and engine_errors == 0
        and ort_basic_clean
        and len(unexplained) == 0
        and len(mul_candidates) >= 1
        and len(add_known) >= 1
        and len(ov_known) >= 1
        and clean_configs >= 1
    )
    return criteria


def run_atlas(
    configs: Iterable[Config] | None = None,
    *,
    progress: Callable[[str], None] | None = None,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Run all configs and return (JSON-serializable payload, map arrays)."""

    config_list = list(configs) if configs is not None else generate_configs()
    results: list[dict[str, Any]] = []
    maps: dict[str, np.ndarray] = {}
    total = len(config_list)
    for index, config in enumerate(config_list, start=1):
        if progress:
            progress(f"[{index}/{total}] {config.id} ...")
        result, config_maps = run_config(config)
        results.append(result)
        maps.update(config_maps)
        if progress:
            witness = result["witness"]
            witness_text = ""
            if witness:
                witness_text = (
                    f" witness x={witness['x']} y={witness['y']} "
                    f"ref={witness['values']['reference']} "
                    f"ort_all={witness['values']['ort_enable_all']} "
                    f"ov={witness['values'][OV_NAME]}"
                )
            progress(
                f"[{index}/{total}] {config.id}: {result['classification']}"
                f"{witness_text}"
            )
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "qdq_atlas_version": __version__,
        "environment": runtime_info(),
        "settings": {
            "domain_pairs_per_channel": DOMAIN_SIZE,
            "pair_order": (
                "flat index = (x - dtype_min) * 256 + (y - dtype_min); "
                "per-axis maps are shaped (channels, 65536)"
            ),
            "scales": "powers of two only, so all reference arithmetic is exact dyadic/rational",
            "reference_arithmetic": "integer/dyadic round-to-nearest ties-to-even, then saturate",
            "ort_optimization_levels": list(ORT_LEVEL_NAMES),
            "openvino_execution": "CPU plugin default compile configuration",
            "map_npz_key_format": "reference/<id>, alt/<id>, <runtime_name>/<id>",
        },
        "summary": summarize_results(results),
        "criteria": evaluate_criteria(results),
        "configs": results,
    }
    return payload, maps
