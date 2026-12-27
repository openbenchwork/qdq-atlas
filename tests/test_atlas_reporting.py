from __future__ import annotations

import json

import numpy as np

from qdq_atlas import atlas as atlas_module
from qdq_atlas.atlas import evaluate_criteria, run_config, summarize_results
from qdq_atlas.configs import generate_configs
from qdq_atlas.reference import exact_reference_map
from qdq_atlas.reporting import export_reports, format_summary_markdown


def _fake_success_results() -> list[dict]:
    results = []
    for config in generate_configs():
        ops = {config.op1} | ({config.op2} if config.op2 else set())
        is_alt = (config.params[0].zo % 2 == 1) and config.id.endswith(
            ("tie-odd", "odd-pos", "odd-neg", "asym-odd", "saturate-odd", "both-odd", "mid-odd", "final-odd", "channel0-odd")
        )
        # Build minimal result shape needed by evaluate_criteria and summarize.
        runtime = {}
        for name in atlas_module.RUNTIME_NAMES:
            diff = 0
            cls = "clean"
            if is_alt and name in ("openvino_cpu", "ort_enable_extended", "ort_enable_all") and config.family != "per_axis":
                diff = 10
                cls = "zero_point_inside_rounding"
            if is_alt and name == "openvino_cpu" and config.family == "per_axis":
                diff = 10
                cls = "zero_point_inside_rounding"
            runtime[name] = {
                "diff_count": diff,
                "classification": cls,
                "error": None,
            }
        prior = []
        if runtime["openvino_cpu"]["diff_count"]:
            prior.append("openvino#38755")
        if runtime["ort_enable_all"]["diff_count"]:
            if ops == {"Mul"}:
                prior.append("candidate:qlinear_mul_rounding")
            else:
                prior.extend(["onnxruntime#34867", "onnxruntime#32132"])
        results.append(
            {
                "config": config.to_dict(),
                "classification": "clean" if not prior else "ort_and_openvino_rounding",
                "prior_art": prior,
                "runtimes": runtime,
                "error_count": 0,
            }
        )
    return results


def test_summarize_and_evaluate_criteria_with_synthetic_results():
    results = _fake_success_results()
    summary = summarize_results(results)
    assert summary["configs"] == 160
    assert summary["pair_cells_per_runtime"] == 160 * 65536 + 16 * 65536
    assert summary["families"] == {
        "broadcast": 16,
        "chain": 32,
        "int8": 24,
        "per_axis": 16,
        "single": 72,
    }
    criteria = evaluate_criteria(results)
    assert criteria["success"] is True
    assert criteria["published_config_maps"] is True
    assert criteria["exhaustive_domain_pairs"] is True
    assert criteria["engine_errors"] == 0
    assert criteria["undefined_formula_maps"] == 0
    assert criteria["clean_control_configs"] > 0
    assert criteria["candidate_qlinear_mul_rounding_configs"] >= 1
    assert criteria["known_ort_qlinearadd_tie_configs"] >= 1
    assert criteria["known_openvino_quantizelinear_tie_configs"] >= 1
    assert "single-mul-u8-o13-tie-odd" in criteria["candidate_qlinear_mul_rounding_ids"]

    bad = [dict(item) for item in results]
    bad[0]["error_count"] = 1
    assert evaluate_criteria(bad)["success"] is False
    bad2 = [dict(item) for item in results]
    bad2[0]["runtimes"] = dict(bad2[0]["runtimes"])
    bad2[0]["runtimes"]["openvino_cpu"] = {
        "diff_count": 5,
        "classification": "unexplained",
        "error": None,
    }
    assert evaluate_criteria(bad2)["success"] is False
    assert evaluate_criteria(bad2)["undefined_formula_maps"] == 1


def test_run_config_and_export_reports_with_fake_runtimes(tmp_path, monkeypatch):
    by_id = {cfg.id: cfg for cfg in generate_configs()}
    mul = by_id["single-mul-u8-o13-tie-odd"]
    clean = by_id["single-mul-u8-o13-clean-even"]
    maps_by_config = {
        mul.id: (exact_reference_map(mul, alt=False), exact_reference_map(mul, alt=True)),
        clean.id: (exact_reference_map(clean, alt=False), exact_reference_map(clean, alt=False)),
    }

    # run_config calls the five runtimes in fixed order; supply outputs per config.
    calls = {"n": 0}
    sequence = []
    for config in (mul, clean):
        spec, alt = maps_by_config[config.id]
        sequence.extend([spec, spec, alt, alt, alt])  # disable/basic/extended/all/ov
    def next_output():
        value = sequence[calls["n"]]
        calls["n"] += 1
        return value
    monkeypatch.setattr(atlas_module, "run_ort", lambda *args, **kwargs: next_output())
    monkeypatch.setattr(atlas_module, "run_openvino", lambda *args, **kwargs: next_output())

    result_mul, maps_mul = run_config(mul)
    assert result_mul["classification"] == "ort_and_openvino_rounding"
    assert result_mul["witness"]["x"] == 1 and result_mul["witness"]["y"] == 1
    assert result_mul["witness"]["values"]["reference"] == 1
    assert result_mul["witness"]["values"]["ort_enable_all"] == 2
    assert result_mul["witness"]["values"]["openvino_cpu"] == 2
    assert "candidate:qlinear_mul_rounding" in result_mul["prior_art"]
    assert set(maps_mul) == {
        f"reference/{mul.id}",
        f"alt/{mul.id}",
        f"ort_disable_all/{mul.id}",
        f"ort_enable_basic/{mul.id}",
        f"ort_enable_extended/{mul.id}",
        f"ort_enable_all/{mul.id}",
        f"openvino_cpu/{mul.id}",
    }
    result_clean, maps_clean = run_config(clean)
    assert result_clean["classification"] == "clean"
    assert result_clean["witness"] is None
    assert result_clean["runtimes"]["ort_enable_all"]["diff_count"] == 0

    # Build a small payload for export functions.
    payload = {
        "generated_at": "2026-12-27T00:00:00+00:00",
        "qdq_atlas_version": "0.1.0",
        "environment": {"cpu": "test-cpu", "packages": {"onnxruntime": "x", "openvino": "y"}},
        "summary": summarize_results([result_mul, result_clean]),
        "criteria": evaluate_criteria([result_mul, result_clean]),
        "configs": [result_mul, result_clean],
    }
    assert payload["criteria"]["success"] is False  # fewer than 100 maps
    maps = {**maps_mul, **maps_clean}
    out = tmp_path / "reports"
    export_reports(payload, maps, out)
    assert (out / "config-maps.json").exists()
    saved = json.loads((out / "config-maps.json").read_text())
    assert saved["summary"]["configs"] == 2
    assert saved["configs"][0]["witness"]["values"]["reference"] == 1
    csv_text = (out / "summary.csv").read_text()
    assert "id,family,pattern" in csv_text
    assert "single-mul-u8-o13-tie-odd" in csv_text
    assert "candidate:qlinear_mul_rounding" in csv_text
    md_text = (out / "summary.md").read_text()
    assert "# QDQ Atlas CPU quantization disagreement maps" in md_text
    assert "candidate:qlinear_mul_rounding" in md_text
    assert md_text == format_summary_markdown(payload)
    loaded = np.load(out / "maps.npz")
    assert f"reference/{mul.id}" in loaded.files
    assert f"openvino_cpu/{mul.id}" in loaded.files
    assert loaded[f"reference/{mul.id}"].shape == (65536,)

    no_maps = tmp_path / "no-maps"
    export_reports(payload, maps, no_maps, write_maps=False)
    assert not (no_maps / "maps.npz").exists()
    assert (no_maps / "summary.md").exists()
    assert "ort_and_openvino_rounding" in md_text
