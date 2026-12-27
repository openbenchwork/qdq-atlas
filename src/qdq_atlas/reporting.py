"""Report export for the QDQ Atlas configuration maps."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from .engines import ORT_LEVEL_NAMES, OV_NAME


def _scales_text(config: dict[str, Any]) -> str:
    return json.dumps(
        [param["scales"] for param in config["params"]],
        sort_keys=True,
        separators=(",", ":"),
    )


def _zero_points_text(config: dict[str, Any]) -> str:
    return json.dumps(
        [param["zero_points"] for param in config["params"]],
        sort_keys=True,
        separators=(",", ":"),
    )


def export_reports(
    payload: dict[str, Any],
    maps: dict[str, np.ndarray],
    output_dir: Path | str,
    *,
    write_maps: bool = True,
) -> None:
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    (target / "config-maps.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    with (target / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(
            [
                "id",
                "family",
                "pattern",
                "dtype",
                "opset",
                "scales",
                "zero_points",
                "pair_cells",
                "classification",
                "prior_art",
                "ort_disable_all_diff",
                "ort_enable_basic_diff",
                "ort_enable_extended_diff",
                "ort_enable_all_diff",
                "openvino_cpu_diff",
                "ort_all_vs_ov_diff",
                "witness_runtime",
                "witness_x",
                "witness_y",
                "witness_channel",
                "reference_value",
                "ort_all_value",
                "openvino_value",
            ]
        )
        for item in payload["configs"]:
            config = item["config"]
            runtimes = item["runtimes"]
            witness = item.get("witness") or {}
            values = witness.get("values") or {}
            writer.writerow(
                [
                    config["id"],
                    config["family"],
                    config["pattern"],
                    config["dtype"],
                    config["opset"],
                    _scales_text(config),
                    _zero_points_text(config),
                    config["pair_count"],
                    item["classification"],
                    ";".join(item["prior_art"]),
                    runtimes["ort_disable_all"]["diff_count"],
                    runtimes["ort_enable_basic"]["diff_count"],
                    runtimes["ort_enable_extended"]["diff_count"],
                    runtimes["ort_enable_all"]["diff_count"],
                    runtimes[OV_NAME]["diff_count"],
                    (
                        int(
                            np.count_nonzero(
                                maps[f"ort_enable_all/{config['id']}"]
                                != maps[f"{OV_NAME}/{config['id']}"]
                            )
                        )
                        if f"ort_enable_all/{config['id']}" in maps
                        and f"{OV_NAME}/{config['id']}" in maps
                        else ""
                    ),
                    witness.get("runtime", ""),
                    witness.get("x", ""),
                    witness.get("y", ""),
                    "" if witness.get("channel") is None else witness.get("channel"),
                    values.get("reference", ""),
                    values.get("ort_enable_all", ""),
                    values.get(OV_NAME, ""),
                ]
            )
    (target / "summary.md").write_text(
        format_summary_markdown(payload), encoding="utf-8"
    )
    if write_maps:
        ordered = {key: maps[key] for key in sorted(maps)}
        np.savez_compressed(target / "maps.npz", **ordered)


def _witness_row(item: dict[str, Any]) -> list[str]:
    witness = item.get("witness") or {}
    values = witness.get("values") or {}
    config = item["config"]
    pair = f"({witness.get('x', '?')}, {witness.get('y', '?')})"
    if witness.get("channel") is not None:
        pair = f"ch{witness['channel']} {pair}"
    return [
        f"`{config['id']}`",
        item["classification"],
        ", ".join(item["prior_art"]) or "—",
        witness.get("runtime", "—"),
        pair,
        str(values.get("reference", "—")),
        str(values.get("ort_enable_basic", "—")),
        str(values.get("ort_enable_all", "—")),
        str(values.get(OV_NAME, "—")),
    ]


def format_summary_markdown(payload: dict[str, Any]) -> str:
    env = payload.get("environment", {})
    packages = env.get("packages", {})
    criteria = payload.get("criteria", {})
    summary = payload.get("summary", {})
    configs = payload.get("configs", [])
    lines = [
        "# QDQ Atlas CPU quantization disagreement maps",
        "",
        f"Generated: {payload.get('generated_at', '')}  ",
        f"Runtimes: ONNX Runtime {packages.get('onnxruntime', '?')}, "
        f"OpenVINO {packages.get('openvino', '?')}, ONNX {packages.get('onnx', '?')}, "
        f"NumPy {packages.get('numpy', '?')}  ",
        f"CPU: {env.get('cpu', '?')}  ",
        f"Configurations: {summary.get('configs', 0)}; "
        f"pair cells per runtime: {summary.get('pair_cells_per_runtime', 0):,}; "
        f"stored map arrays: {summary.get('map_arrays_stored', 0):,}",
        "",
        "## Success criteria",
        "",
        "| Criterion | Result |",
        "|---|---|",
        f"| Published configuration maps >= 100 | **{summary.get('configs', 0)}** ({criteria.get('published_config_maps')}) |",
        f"| Exhaustive pair domain (65,536 ordered pairs per channel) | {criteria.get('exhaustive_domain_pairs')} |",
        f"| ONNX Runtime unfused (`ORT_ENABLE_BASIC`) matches exact rational reference on all configs | {criteria.get('ort_unfused_matches_reference_all_configs')} |",
        f"| Runtime maps not explained by a known/hypothesis formula | {criteria.get('undefined_formula_maps')} |",
        f"| Engine / runtime errors | {criteria.get('engine_errors')} |",
        f"| Clean controls (all runtimes equal reference) | {criteria.get('clean_control_configs')} |",
        f"| Known ONNX Runtime QLinearAdd tie-rounding configs (#34867/#32132) | {criteria.get('known_ort_qlinearadd_tie_configs')} |",
        f"| Known OpenVINO QuantizeLinear tie-rounding configs (#38755) | {criteria.get('known_openvino_quantizelinear_tie_configs')} |",
        f"| Candidate undocumented QLinearMul rounding configs | {criteria.get('candidate_qlinear_mul_rounding_configs')} |",
        f"| Per-axis runtime disagreement configs (ORT exact, OpenVINO shifted) | {criteria.get('per_axis_runtime_disagreement_configs')} |",
        f"| **Overall success** | **{criteria.get('success')}** |",
        "",
        "## Configuration families",
        "",
        "| Family | Configs | Classification counts |",
        "|---|---:|---|",
    ]
    for family in sorted(summary.get("families", {})):
        subset = [item for item in configs if item["config"]["family"] == family]
        counts: dict[str, int] = {}
        for item in subset:
            counts[item["classification"]] = counts.get(item["classification"], 0) + 1
        lines.append(
            f"| {family} | {len(subset)} | {json.dumps(dict(sorted(counts.items())), sort_keys=True)} |"
        )
    lines.extend(
        [
            "",
            "## Runtime difference totals",
            "",
            "| Runtime | Configs with differences | Total differing cells | Max differing cells in one config |",
            "|---|---:|---:|---:|",
        ]
    )
    for name in (*ORT_LEVEL_NAMES, OV_NAME):
        lines.append(
            f"| `{name}` | {summary.get('runtime_diff_configs', {}).get(name, 0)} | "
            f"{summary.get('total_diff_cells', {}).get(name, 0):,} | "
            f"{summary.get('max_diff_cells', {}).get(name, 0):,} |"
        )
    lines.extend(
        [
            "",
            "## Configuration classifications",
            "",
            "| Classification | Configs |",
            "|---|---:|",
        ]
    )
    for key, value in summary.get("classifications", {}).items():
        lines.append(f"| {key} | {value} |")
    lines.extend(
        [
            "",
            "## Targeted witnesses",
            "",
            "| Config | Classification | Prior art / label | Witness runtime | (x, y) | Reference | ORT basic | ORT all | OpenVINO CPU |",
            "|---|---|---|---|---|---:|---:|---:|---:|",
        ]
    )
    preferred_ids = [
        "single-mul-u8-o13-tie-odd",
        "single-add-u8-o13-tie-odd",
        "single-mul-u8-o13-clean-even",
        "peraxis-mul-u8-o13-both-odd",
        "chain-addmul-u8-o13-both-odd",
        "int8-mul-i8-o13-odd-pos",
        "broadcast-add-u8-o13-tie-odd",
    ]
    by_id = {item["config"]["id"]: item for item in configs}
    emitted: set[str] = set()
    for config_id in preferred_ids:
        item = by_id.get(config_id)
        if item is None:
            continue
        emitted.add(config_id)
        lines.append("| " + " | ".join(_witness_row(item)) + " |")
    # Add one witness from every classification/prior-art family not yet shown.
    for item in configs:
        if item["config"]["id"] in emitted or not item.get("witness"):
            continue
        key = (item["classification"], tuple(item["prior_art"]))
        if key in {
            (by_id[cid]["classification"], tuple(by_id[cid]["prior_art"]))
            for cid in emitted
            if cid in by_id
        }:
            continue
        emitted.add(item["config"]["id"])
        lines.append("| " + " | ".join(_witness_row(item)) + " |")
        if len(emitted) >= 16:
            break
    lines.extend(
        [
            "",
            "## Map files",
            "",
            f"- `config-maps.json`: full per-configuration metadata, reference/hypothesis hashes, "
            f"per-runtime diff counts, matched hypotheses, witnesses, and criteria ({len(configs)} configs).",
            "- `maps.npz`: compressed exact output maps. Keys are `reference/<id>`, `alt/<id>`, "
            "`ort_disable_all/<id>`, `ort_enable_basic/<id>`, `ort_enable_extended/<id>`, "
            "`ort_enable_all/<id>`, and `openvino_cpu/<id>`. Non-per-axis maps are flat arrays of "
            "65,536 values in canonical pair order; per-axis maps have shape `(channels, 65536)`.",
            "- `summary.csv`: one row per configuration with diff counts and witness values.",
            "",
        ]
    )
    return "\n".join(lines)
