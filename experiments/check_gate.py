#!/usr/bin/env python3
"""Recompute the qdq-atlas local gate from checked-in evidence.

Observations are recomputed from `reports/config-maps.json`, `reports/maps.npz`,
the deterministic configuration manifest, and the exact reference/model code.
Expected outcomes are never hardcoded, and missing, stale, or tampered evidence
fails closed (`gate_passed = false`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from qdq_atlas.atlas import (
    RUNTIME_NAMES,
    evaluate_criteria,
    summarize_results,
)
from qdq_atlas.configs import DOMAIN_SIZE, generate_configs
from qdq_atlas.model import build_onnx_model
from qdq_atlas.reference import hypothesis_maps

PROJECT = "qdq-atlas"
CRITERIA_SOURCE = "GATE.md (retro-gate of original proposal local measurable criteria; external adoption/maintainer clauses removed)"
MIN_PUBLISHED_CONFIGS = 100
PAIRS_PER_CHANNEL = DOMAIN_SIZE
MAX_ENGINE_ERRORS = 0
MAX_UNEXPLAINED_MAPS = 0
MAX_UNFUSED_ORT_DIFF_CELLS = 0
MIN_CANDIDATE_QLINEAR_MUL_CONFIGS = 1
MIN_KNOWN_ORT_ADD_CONFIGS = 1
MIN_KNOWN_OPENVINO_CONFIGS = 1
MIN_CLEAN_CONTROL_CONFIGS = 1
KILL_CONFIG_THRESHOLD = 500
MAP_PREFIXES = ("reference", "alt", *RUNTIME_NAMES)
ORT_UNFUSED_NAMES = ("ort_disable_all", "ort_enable_basic")
ORT_FUSED_NAMES = ("ort_enable_extended", "ort_enable_all")
DEFAULT_REPORTS_DIR = Path(__file__).resolve().parent.parent / "reports"
PROJECT_ROOT = Path(__file__).resolve().parent.parent

CRITERIA_SPECS = (
    {
        "id": "published_config_maps",
        "description": "Checked-in atlas publishes at least 100 configuration maps.",
        "threshold": f">= {MIN_PUBLISHED_CONFIGS} configurations",
    },
    {
        "id": "exhaustive_domain_and_evidence_integrity",
        "description": (
            "Every config covers all 65,536 ordered pairs per channel with all 7 "
            "required exact maps present; recomputed reference/alt maps, ONNX model "
            "hashes, per-map hashes/diffs/classifications, summary, and criteria "
            "match checked-in evidence with zero mismatches."
        ),
        "threshold": "all checked-in configs verified; evidence mismatches == 0",
    },
    {
        "id": "zero_engine_errors",
        "description": "No runtime, shape, or dtype engine errors in checked-in evidence.",
        "threshold": f"engine errors == {MAX_ENGINE_ERRORS}",
    },
    {
        "id": "maps_explained_and_unfused_ort_exact",
        "description": (
            "Every runtime difference is explained by the spec/alt formula hypotheses "
            "and unfused ORT (ORT_DISABLE_ALL, ORT_ENABLE_BASIC) equals the exact "
            "reference on all configs."
        ),
        "threshold": (
            f"unexplained runtime maps == {MAX_UNEXPLAINED_MAPS}; "
            f"unfused ORT differing cells == {MAX_UNFUSED_ORT_DIFF_CELLS}"
        ),
    },
    {
        "id": "candidate_qlinear_mul_discrepancy",
        "description": (
            "At least one checked-in config whose ops are only Mul has fused ORT "
            "differing from exact reference and matching alt exactly while unfused "
            "ORT is exact (local candidate, not maintainer-confirmed)."
        ),
        "threshold": f">= {MIN_CANDIDATE_QLINEAR_MUL_CONFIGS} candidate configs",
    },
    {
        "id": "known_prior_art_and_clean_controls",
        "description": (
            "Known ORT Add tie-rounding class, known OpenVINO QuantizeLinear alt "
            "class, and clean controls are all present in checked-in evidence."
        ),
        "threshold": (
            f"ORT Add >= {MIN_KNOWN_ORT_ADD_CONFIGS}; "
            f"OpenVINO >= {MIN_KNOWN_OPENVINO_CONFIGS}; "
            f"clean controls >= {MIN_CLEAN_CONTROL_CONFIGS}"
        ),
    },
)

KILL_SPECS = (
    {
        "id": "kill_all_differences_known_after_500",
        "description": (
            "Kill if after >= 500 checked-in configurations all observed differences "
            "are already documented/known (no candidate undocumented discrepancy)."
        ),
        "threshold": (
            f">= {KILL_CONFIG_THRESHOLD} checked-in configs and candidate count == 0"
        ),
    },
    {
        "id": "kill_no_candidate_discrepancy",
        "description": (
            "Kill if valid checked-in evidence has zero candidate QLinearMul "
            "discrepancies (all differences are known prior-art classes only)."
        ),
        "threshold": "valid evidence and candidate count == 0",
    },
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_array(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _map_digest(maps: dict[str, np.ndarray]) -> str:
    digest = hashlib.sha256()
    for key in sorted(maps):
        digest.update(key.encode("utf-8"))
        digest.update(b"\0")
        digest.update(np.ascontiguousarray(maps[key]).tobytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _file_info(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"file": path.name, "sha256": None, "bytes": None}
    return {
        "file": path.name,
        "sha256": _sha256_file(path),
        "bytes": int(path.stat().st_size),
    }


def _source_file_hashes() -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for relative in (
        "src/qdq_atlas/configs.py",
        "src/qdq_atlas/reference.py",
        "src/qdq_atlas/model.py",
        "experiments/check_gate.py",
    ):
        path = PROJECT_ROOT / relative
        if path.is_file():
            result[relative] = {
                "sha256": _sha256_file(path),
                "bytes": int(path.stat().st_size),
            }
        else:
            result[relative] = {"sha256": None, "bytes": None}
    return result


def _empty_criteria(observed: Any = None) -> list[dict[str, Any]]:
    return [
        {
            "id": spec["id"],
            "description": spec["description"],
            "threshold": spec["threshold"],
            "observed": observed,
            "passed": False,
        }
        for spec in CRITERIA_SPECS
    ]


def _empty_kill_criteria(observed: Any = None) -> list[dict[str, Any]]:
    return [
        {
            "id": spec["id"],
            "description": spec["description"],
            "threshold": spec["threshold"],
            "observed": observed,
            "triggered": False,
        }
        for spec in KILL_SPECS
    ]


def _failed_result(
    reports_dir: Path,
    errors: list[str],
    maps: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    evidence: dict[str, Any] = {
        "inputs": {
            "config-maps.json": _file_info(reports_dir / "config-maps.json"),
            "maps.npz": _file_info(reports_dir / "maps.npz"),
        },
        "source_files": _source_file_hashes(),
        "map_arrays": None,
    }
    if maps is not None:
        evidence["map_arrays"] = {
            "count": len(maps),
            "aggregate_sha256": _map_digest(maps),
        }
    return {
        "project": PROJECT,
        "criteria_source": CRITERIA_SOURCE,
        "evidence": evidence,
        "criteria": _empty_criteria(),
        "kill_criteria": _empty_kill_criteria(),
        "all_success_passed": False,
        "kill_triggered": False,
        "gate_passed": False,
        "evidence_mismatches": 0,
        "evidence_mismatch_details": [],
        "errors": errors,
    }


def _overall_classification(
    computed: dict[str, dict[str, Any]], engine_error_count: int
) -> str:
    if engine_error_count:
        return "engine_error"
    diff_names = [
        name
        for name, item in computed.items()
        if (item.get("diff_count") or 0) > 0
    ]
    if not diff_names:
        return "clean"
    if any(
        item.get("classification") == "unexplained"
        for item in computed.values()
    ):
        return "unexplained"
    ortb = any(
        (computed.get(name, {}).get("diff_count") or 0) > 0
        for name in ORT_UNFUSED_NAMES
    )
    orta = any(
        (computed.get(name, {}).get("diff_count") or 0) > 0
        for name in ORT_FUSED_NAMES
    )
    ovd = (computed.get("openvino_cpu", {}).get("diff_count") or 0) > 0
    if ortb:
        return "ort_unfused_difference"
    if orta and ovd:
        return "ort_and_openvino_rounding"
    if orta:
        return "ort_only_rounding"
    if ovd:
        return "openvino_only_rounding"
    return "other"


def evaluate_gate(reports_dir: Path | str) -> dict[str, Any]:
    reports_dir = Path(reports_dir)
    json_path = reports_dir / "config-maps.json"
    npz_path = reports_dir / "maps.npz"
    errors: list[str] = []

    if not json_path.is_file():
        errors.append(f"missing evidence file: {json_path}")
    if not npz_path.is_file():
        errors.append(f"missing evidence file: {npz_path}")
    if errors:
        return _failed_result(reports_dir, errors)

    try:
        payload = json.loads(json_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return _failed_result(
            reports_dir, [f"cannot parse {json_path}: {type(exc).__name__}: {exc}"]
        )
    if not isinstance(payload, dict) or not isinstance(payload.get("configs"), list):
        return _failed_result(
            reports_dir,
            [f"{json_path} must be a JSON object with a configs list"],
        )

    try:
        with np.load(npz_path, allow_pickle=False) as archive:
            maps = {name: np.asarray(archive[name]) for name in archive.files}
    except Exception as exc:
        return _failed_result(
            reports_dir, [f"cannot load {npz_path}: {type(exc).__name__}: {exc}"]
        )

    rows: list[Any] = payload["configs"]
    source_configs = {config.id: config for config in generate_configs()}
    mismatch_count = 0
    mismatch_details: list[str] = []

    def mismatch(message: str) -> None:
        nonlocal mismatch_count
        mismatch_count += 1
        if len(mismatch_details) < 25:
            mismatch_details.append(message)

    seen_ids: set[str] = set()
    expected_keys: set[str] = set()
    verified_configs = 0
    coverage_ok_count = 0
    engine_errors = 0
    unexplained_maps = 0
    unfused_ort_diff_cells = 0
    candidate_ids: list[str] = []
    known_add_ids: list[str] = []
    known_ov_ids: list[str] = []
    clean_ids: list[str] = []
    family_counts: dict[str, int] = {}
    classification_counts: dict[str, int] = {}

    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("config"), dict):
            errors.append("config row must be an object with a config object")
            continue
        config_meta = row["config"]
        cid = config_meta.get("id")
        if not isinstance(cid, str) or not cid:
            errors.append("config row missing string id")
            continue
        if cid in seen_ids:
            errors.append(f"duplicate config id: {cid}")
            continue
        seen_ids.add(cid)
        expected_keys.update(f"{prefix}/{cid}" for prefix in MAP_PREFIXES)
        config_mismatch_start = mismatch_count
        config_ok = True
        coverage_ok = True
        maps_all_present = True

        source = source_configs.get(cid)
        if source is None:
            mismatch(f"{cid}: config id not present in source manifest")
            config_ok = False
            coverage_ok = False
        else:
            if config_meta != source.to_dict():
                mismatch(f"{cid}: config metadata differs from source manifest")
                config_ok = False
            family = source.family
            family_counts[family] = family_counts.get(family, 0) + 1

        channels = len(source.params) if source is not None else len(config_meta.get("params", []))
        expected_pairs = PAIRS_PER_CHANNEL * channels
        pair_count_ok = (
            source is not None
            and channels > 0
            and source.pair_count() == expected_pairs
            and config_meta.get("pair_count") == expected_pairs
        )
        if not pair_count_ok:
            mismatch(
                f"{cid}: pair_count/coverage does not equal "
                f"{PAIRS_PER_CHANNEL} pairs per channel"
            )
            coverage_ok = False

        hypotheses: dict[str, np.ndarray] = {}
        reference: np.ndarray | None = None
        alt_map: np.ndarray | None = None
        if source is not None:
            hypotheses = hypothesis_maps(source)
            reference = hypotheses["spec"]
            alt_map = hypotheses["alt"]
            try:
                model_sha256 = hashlib.sha256(
                    build_onnx_model(source).SerializeToString()
                ).hexdigest()
            except Exception as exc:
                model_sha256 = None
                mismatch(
                    f"{cid}: failed to rebuild ONNX model: "
                    f"{type(exc).__name__}: {exc}"
                )
            if model_sha256 != row.get("model_sha256"):
                mismatch(f"{cid}: model_sha256 differs from rebuilt ONNX graph")

            for prefix, expected_map in (
                ("reference", reference),
                ("alt_hypothesis", alt_map),
            ):
                map_prefix = "reference" if prefix == "reference" else "alt"
                key = f"{map_prefix}/{cid}"
                entry = row.get(prefix)
                if key not in maps:
                    mismatch(f"{cid}: missing checked-in map {key}")
                    config_ok = False
                    coverage_ok = False
                    maps_all_present = False
                    continue
                array = maps[key]
                if not np.array_equal(array, expected_map):
                    mismatch(f"{cid}: {key} differs from recomputed {map_prefix} map")
                    config_ok = False
                if array.shape != expected_map.shape or array.dtype != expected_map.dtype:
                    mismatch(f"{cid}: {key} shape/dtype mismatch")
                    config_ok = False
                    coverage_ok = False
                if not isinstance(entry, dict) or (
                    entry.get("shape") != list(array.shape)
                    or entry.get("dtype") != str(array.dtype)
                    or entry.get("sha256") != _sha256_array(array)
                ):
                    mismatch(f"{cid}: {key} metadata/sha256 mismatch")
                    config_ok = False

        computed: dict[str, dict[str, Any]] = {}
        runtimes = row.get("runtimes")
        if not isinstance(runtimes, dict):
            mismatch(f"{cid}: missing runtimes object")
            config_ok = False
            maps_all_present = False
            runtimes = {}

        engine_errors_here = 0
        for name in RUNTIME_NAMES:
            entry = runtimes.get(name)
            if not isinstance(entry, dict):
                mismatch(f"{cid}: missing runtime entry {name}")
                config_ok = False
                maps_all_present = False
                continue
            if entry.get("error") is not None:
                engine_errors_here += 1
                maps_all_present = False
                computed[name] = {
                    "error": True,
                    "diff_count": None,
                    "classification": "engine_error",
                    "matched_hypotheses": [],
                }
                if entry.get("classification") != "engine_error":
                    mismatch(f"{cid}: {name} error entry is not classified engine_error")
                    config_ok = False
                continue
            key = f"{name}/{cid}"
            if key not in maps:
                mismatch(f"{cid}: missing checked-in map {key}")
                config_ok = False
                coverage_ok = False
                maps_all_present = False
                continue
            array = maps[key]
            if reference is None:
                mismatch(f"{cid}: cannot compare {name} map without reference config")
                config_ok = False
                coverage_ok = False
                continue
            if array.shape != reference.shape or array.dtype != reference.dtype:
                mismatch(f"{cid}: {key} shape/dtype does not match exact reference")
                config_ok = False
                coverage_ok = False
                compute_fields = {
                    "shape": list(array.shape),
                    "dtype": str(array.dtype),
                    "sha256": _sha256_array(array),
                }
                differing = [
                    field
                    for field, value in compute_fields.items()
                    if entry.get(field) != value
                ]
                if differing:
                    mismatch(f"{cid}: {key} metadata row differs in {differing}")
                config_ok = False
                continue

            diff_count = int(np.count_nonzero(array != reference))
            if diff_count:
                max_abs_diff = int(
                    np.max(
                        np.abs(
                            array.astype(np.int64)
                            - reference.astype(np.int64)
                        )
                    )
                )
            else:
                max_abs_diff = 0
            matched = [
                hypothesis_name
                for hypothesis_name, hypothesis_map in hypotheses.items()
                if np.array_equal(array, hypothesis_map)
            ]
            if diff_count == 0:
                classification = "clean"
            elif "alt" in matched:
                classification = "zero_point_inside_rounding"
            elif any(item.startswith("alt_") for item in matched):
                classification = "alt_stage_rounding"
            else:
                classification = "unexplained"
            computed[name] = {
                "error": False,
                "diff_count": diff_count,
                "classification": classification,
                "matched_hypotheses": matched,
            }

            expected_fields = {
                "name": name,
                "shape": list(array.shape),
                "dtype": str(array.dtype),
                "sha256": _sha256_array(array),
                "diff_count": diff_count,
                "max_abs_diff": max_abs_diff,
                "matched_hypotheses": matched,
                "classification": classification,
            }
            differing = [
                field
                for field, value in expected_fields.items()
                if entry.get(field) != value
            ]
            if differing:
                mismatch(f"{cid}: {key} evidence fields differ in {differing}")
                config_ok = False

            if classification == "unexplained":
                unexplained_maps += 1
            if name in ORT_UNFUSED_NAMES and diff_count > 0:
                unfused_ort_diff_cells += diff_count

        if row.get("error_count") != engine_errors_here:
            mismatch(
                f"{cid}: error_count {row.get('error_count')!r} != "
                f"recomputed {engine_errors_here}"
            )
            config_ok = False
        engine_errors += engine_errors_here

        if source is not None and reference is not None:
            ops = {source.op1}
            if source.op2 is not None:
                ops.add(source.op2)
            all_runtimes_computed = all(
                name in computed for name in RUNTIME_NAMES
            )
            if all_runtimes_computed:
                unfused_exact = all(
                    not computed[name]["error"]
                    and computed[name]["diff_count"] == 0
                    for name in ORT_UNFUSED_NAMES
                )
                fused_explained = any(
                    not computed[name]["error"]
                    and (computed[name]["diff_count"] or 0) > 0
                    and computed[name]["classification"]
                    in ("zero_point_inside_rounding", "alt_stage_rounding")
                    for name in ORT_FUSED_NAMES
                )
                fused_alt = any(
                    not computed[name]["error"]
                    and (computed[name]["diff_count"] or 0) > 0
                    and computed[name]["classification"]
                    == "zero_point_inside_rounding"
                    for name in ORT_FUSED_NAMES
                )
                ov_computed = computed.get("openvino_cpu", {})
                ov_alt = (
                    not ov_computed.get("error")
                    and (ov_computed.get("diff_count") or 0) > 0
                    and ov_computed.get("classification")
                    == "zero_point_inside_rounding"
                )
                if ops == {"Mul"} and unfused_exact and fused_alt:
                    candidate_ids.append(cid)
                if "Add" in ops and fused_explained:
                    known_add_ids.append(cid)
                if ov_alt:
                    known_ov_ids.append(cid)

                recomputed_classification = _overall_classification(
                    computed, engine_errors_here
                )
                classification_counts[recomputed_classification] = (
                    classification_counts.get(recomputed_classification, 0) + 1
                )
                if row.get("classification") != recomputed_classification:
                    mismatch(
                        f"{cid}: classification {row.get('classification')!r} != "
                        f"recomputed {recomputed_classification!r}"
                    )
                    config_ok = False
                if recomputed_classification == "clean":
                    clean_ids.append(cid)

                recomputed_prior_art: list[str] = []
                if ov_alt:
                    recomputed_prior_art.append("openvino#38755")
                if fused_explained:
                    if ops == {"Mul"}:
                        recomputed_prior_art.append(
                            "candidate:qlinear_mul_rounding"
                        )
                    elif "Add" in ops:
                        recomputed_prior_art.extend(
                            ["onnxruntime#34867", "onnxruntime#32132"]
                        )
                    else:
                        recomputed_prior_art.append(
                            "candidate:other_ort_fusion"
                        )
                if row.get("prior_art") != recomputed_prior_art:
                    mismatch(
                        f"{cid}: prior_art {row.get('prior_art')!r} != "
                        f"recomputed {recomputed_prior_art!r}"
                    )
                    config_ok = False

        if coverage_ok and pair_count_ok:
            coverage_ok_count += 1
        if (
            source is not None
            and config_ok
            and maps_all_present
            and mismatch_count == config_mismatch_start
        ):
            verified_configs += 1

    extra_keys = sorted(set(maps) - expected_keys)
    if extra_keys:
        mismatch_count += len(extra_keys)
        if len(mismatch_details) < 25:
            mismatch_details.append(
                f"{len(extra_keys)} unexpected map keys, e.g. {extra_keys[:3]}"
            )

    try:
        recomputed_summary = summarize_results(rows)
        if payload.get("summary") != recomputed_summary:
            mismatch("payload summary does not match recomputed summaries")
    except Exception as exc:
        mismatch(f"cannot recompute summary from rows: {type(exc).__name__}: {exc}")
    try:
        recomputed_payload_criteria = evaluate_criteria(rows)
        if payload.get("criteria") != recomputed_payload_criteria:
            mismatch("payload criteria does not match recomputed criteria")
    except Exception as exc:
        mismatch(
            f"cannot recompute payload criteria from rows: "
            f"{type(exc).__name__}: {exc}"
        )

    config_count = len(rows)
    candidate_count = len(candidate_ids)
    known_add_count = len(known_add_ids)
    known_ov_count = len(known_ov_ids)
    clean_count = len(clean_ids)
    criteria = [
        {
            "id": "published_config_maps",
            "description": CRITERIA_SPECS[0]["description"],
            "threshold": CRITERIA_SPECS[0]["threshold"],
            "observed": config_count,
            "passed": config_count >= MIN_PUBLISHED_CONFIGS and not errors,
        },
        {
            "id": "exhaustive_domain_and_evidence_integrity",
            "description": CRITERIA_SPECS[1]["description"],
            "threshold": CRITERIA_SPECS[1]["threshold"],
            "observed": {
                "verified_configs": verified_configs,
                "total_configs": config_count,
                "coverage_compliant_configs": coverage_ok_count,
                "evidence_mismatches": mismatch_count,
            },
            "passed": (
                config_count > 0
                and verified_configs == config_count
                and coverage_ok_count == config_count
                and mismatch_count == 0
                and not errors
            ),
        },
        {
            "id": "zero_engine_errors",
            "description": CRITERIA_SPECS[2]["description"],
            "threshold": CRITERIA_SPECS[2]["threshold"],
            "observed": engine_errors,
            "passed": config_count > 0 and engine_errors == MAX_ENGINE_ERRORS,
        },
        {
            "id": "maps_explained_and_unfused_ort_exact",
            "description": CRITERIA_SPECS[3]["description"],
            "threshold": CRITERIA_SPECS[3]["threshold"],
            "observed": {
                "unexplained_runtime_maps": unexplained_maps,
                "unfused_ort_diff_cells": unfused_ort_diff_cells,
            },
            "passed": (
                config_count > 0
                and verified_configs == config_count
                and unexplained_maps == MAX_UNEXPLAINED_MAPS
                and unfused_ort_diff_cells == MAX_UNFUSED_ORT_DIFF_CELLS
            ),
        },
        {
            "id": "candidate_qlinear_mul_discrepancy",
            "description": CRITERIA_SPECS[4]["description"],
            "threshold": CRITERIA_SPECS[4]["threshold"],
            "observed": candidate_count,
            "passed": (
                config_count > 0
                and candidate_count >= MIN_CANDIDATE_QLINEAR_MUL_CONFIGS
            ),
        },
        {
            "id": "known_prior_art_and_clean_controls",
            "description": CRITERIA_SPECS[5]["description"],
            "threshold": CRITERIA_SPECS[5]["threshold"],
            "observed": {
                "known_ort_add_configs": known_add_count,
                "known_openvino_configs": known_ov_count,
                "clean_control_configs": clean_count,
            },
            "passed": (
                config_count > 0
                and known_add_count >= MIN_KNOWN_ORT_ADD_CONFIGS
                and known_ov_count >= MIN_KNOWN_OPENVINO_CONFIGS
                and clean_count >= MIN_CLEAN_CONTROL_CONFIGS
            ),
        },
    ]

    kill_criteria = [
        {
            "id": "kill_all_differences_known_after_500",
            "description": KILL_SPECS[0]["description"],
            "threshold": KILL_SPECS[0]["threshold"],
            "observed": {
                "checked_in_configs": config_count,
                "candidate_qlinear_mul_configs": candidate_count,
            },
            "triggered": (
                config_count >= KILL_CONFIG_THRESHOLD and candidate_count == 0
            ),
        },
        {
            "id": "kill_no_candidate_discrepancy",
            "description": KILL_SPECS[1]["description"],
            "threshold": KILL_SPECS[1]["threshold"],
            "observed": {
                "checked_in_configs": config_count,
                "candidate_qlinear_mul_configs": candidate_count,
            },
            "triggered": (
                config_count > 0
                and verified_configs == config_count
                and candidate_count == 0
            ),
        },
    ]

    all_success_passed = (
        all(item["passed"] for item in criteria)
        and mismatch_count == 0
        and not errors
    )
    kill_triggered = any(item["triggered"] for item in kill_criteria)
    gate_passed = bool(
        all_success_passed and not kill_triggered and mismatch_count == 0 and not errors
    )

    evidence: dict[str, Any] = {
        "inputs": {
            "config-maps.json": _file_info(json_path),
            "maps.npz": _file_info(npz_path),
        },
        "source_files": _source_file_hashes(),
        "map_arrays": {
            "count": len(maps),
            "aggregate_sha256": _map_digest(maps),
        },
    }
    return {
        "project": PROJECT,
        "criteria_source": CRITERIA_SOURCE,
        "evidence": evidence,
        "criteria": criteria,
        "kill_criteria": kill_criteria,
        "all_success_passed": bool(all_success_passed),
        "kill_triggered": bool(kill_triggered),
        "gate_passed": gate_passed,
        "observations": {
            "configs": config_count,
            "families": dict(sorted(family_counts.items())),
            "classifications": dict(sorted(classification_counts.items())),
            "verified_configs": verified_configs,
            "coverage_compliant_configs": coverage_ok_count,
            "engine_errors": engine_errors,
            "unexplained_runtime_maps": unexplained_maps,
            "unfused_ort_diff_cells": unfused_ort_diff_cells,
            "candidate_qlinear_mul_configs": candidate_count,
            "candidate_qlinear_mul_ids": sorted(candidate_ids),
            "known_ort_add_configs": known_add_count,
            "known_openvino_configs": known_ov_count,
            "clean_control_configs": clean_count,
            "evidence_mismatches": mismatch_count,
        },
        "evidence_mismatches": mismatch_count,
        "evidence_mismatch_details": mismatch_details,
        "errors": errors,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reports-dir",
        default=str(DEFAULT_REPORTS_DIR),
        help="directory containing config-maps.json and maps.npz",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="gate JSON output path (default: <reports-dir>/gate.json)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify existing gate JSON matches a fresh recomputation and passes",
    )
    args = parser.parse_args(argv)
    reports_dir = Path(args.reports_dir)
    output = Path(args.output) if args.output else reports_dir / "gate.json"
    result = evaluate_gate(reports_dir)

    if args.check:
        if not output.is_file():
            print(f"gate check failed: missing {output}", file=sys.stderr)
            return 1
        try:
            existing = json.loads(output.read_text(encoding="utf-8"))
        except Exception as exc:
            print(
                f"gate check failed: cannot parse {output}: "
                f"{type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
            return 1
        if existing != result:
            print(
                f"gate check failed: {output} is stale relative to checked-in evidence",
                file=sys.stderr,
            )
            return 1
        if not result["gate_passed"]:
            print(
                "gate check failed: gate_passed is false "
                f"(errors={result['errors']}, "
                f"evidence_mismatches={result['evidence_mismatches']})",
                file=sys.stderr,
            )
            return 1
        print(
            f"gate fresh and passed: {len(result['criteria'])} criteria passed, "
            f"{len(result['kill_criteria'])} kill criteria not triggered"
        )
        return 0

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(
        f"gate_passed={str(result['gate_passed']).lower()} "
        f"all_success_passed={str(result['all_success_passed']).lower()} "
        f"kill_triggered={str(result['kill_triggered']).lower()} "
        f"wrote {output}"
    )
    return 0 if result["gate_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
