from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.live

pytest.importorskip("onnxruntime")
pytest.importorskip("openvino")

from qdq_atlas.atlas import run_atlas, run_config  # noqa: E402
from qdq_atlas.configs import generate_configs  # noqa: E402
from qdq_atlas.reference import exact_reference_map  # noqa: E402


def _config(case_id: str):
    return next(config for config in generate_configs() if config.id == case_id)


def test_live_qlinear_mul_tie_odd_matches_alt_only_when_fused():
    config = _config("single-mul-u8-o13-tie-odd")
    result, maps = run_config(config)
    assert result["error_count"] == 0
    runtimes = result["runtimes"]
    assert runtimes["ort_disable_all"]["diff_count"] == 0
    assert runtimes["ort_enable_basic"]["diff_count"] == 0
    expected = exact_reference_map(config, alt=True)
    for level in ("ort_enable_extended", "ort_enable_all", "openvino_cpu"):
        assert runtimes[level]["diff_count"] == 735, level
        assert runtimes[level]["max_abs_diff"] == 1
        assert runtimes[level]["matched_hypotheses"] == ["alt"]
        assert np.array_equal(maps[f"{level}/{config.id}"], expected)
    assert result["classification"] == "ort_and_openvino_rounding"
    assert "candidate:qlinear_mul_rounding" in result["prior_art"]
    witness = result["witness"]
    assert (witness["x"], witness["y"]) == (1, 1)
    assert witness["values"]["reference"] == 1
    assert witness["values"]["ort_enable_basic"] == 1
    assert witness["values"]["ort_enable_all"] == 2
    assert witness["values"]["openvino_cpu"] == 2


def test_live_qlinear_add_tie_odd_and_clean_control():
    add = _config("single-add-u8-o13-tie-odd")
    result, _ = run_config(add)
    assert result["error_count"] == 0
    runtimes = result["runtimes"]
    assert runtimes["ort_enable_basic"]["diff_count"] == 0
    assert runtimes["ort_enable_all"]["diff_count"] == 32766
    assert runtimes["openvino_cpu"]["diff_count"] == 32766
    assert result["classification"] == "ort_and_openvino_rounding"
    assert "onnxruntime#34867" in result["prior_art"]
    assert "openvino#38755" in result["prior_art"]
    witness = result["witness"]
    assert (witness["x"], witness["y"]) == (0, 1)
    assert witness["values"]["reference"] == 1
    assert witness["values"]["ort_enable_all"] == 2
    assert witness["values"]["openvino_cpu"] == 2

    clean = _config("single-mul-u8-o13-clean-even")
    clean_result, _ = run_config(clean)
    assert clean_result["classification"] == "clean"
    assert clean_result["witness"] is None
    assert all(
        entry["diff_count"] == 0 for entry in clean_result["runtimes"].values()
    )


def test_live_per_axis_ort_exact_but_openvino_shifted():
    config = _config("peraxis-mul-u8-o13-both-odd")
    result, maps = run_config(config)
    assert result["error_count"] == 0
    runtimes = result["runtimes"]
    assert runtimes["ort_enable_basic"]["diff_count"] == 0
    assert runtimes["ort_enable_all"]["diff_count"] == 0
    assert runtimes["openvino_cpu"]["diff_count"] == 2432
    assert np.array_equal(
        maps[f"ort_enable_all/{config.id}"], exact_reference_map(config, alt=False)
    )
    assert np.array_equal(
        maps[f"openvino_cpu/{config.id}"], exact_reference_map(config, alt=True)
    )
    assert result["classification"] == "openvino_only_rounding"
    witness = result["witness"]
    assert witness["runtime"] == "openvino_cpu"
    assert (witness["x"], witness["y"]) == (0, 0)
    assert witness["values"]["reference"] == 1
    assert witness["values"]["ort_enable_all"] == 1
    assert witness["values"]["openvino_cpu"] == 2


def test_live_full_atlas_criteria_success():
    payload, _ = run_atlas()
    assert payload["criteria"]["success"] is True
    assert payload["criteria"]["config_count"] == 160
    assert payload["criteria"]["engine_errors"] == 0
    assert payload["criteria"]["undefined_formula_maps"] == 0
    assert payload["criteria"]["ort_unfused_matches_reference_all_configs"] is True
    assert payload["criteria"]["exhaustive_domain_pairs"] is True
    assert payload["criteria"]["clean_control_configs"] >= 1
    assert payload["criteria"]["known_ort_qlinearadd_tie_configs"] >= 1
    assert payload["criteria"]["known_openvino_quantizelinear_tie_configs"] >= 1
    assert payload["criteria"]["candidate_qlinear_mul_rounding_configs"] >= 1
    assert "single-mul-u8-o13-tie-odd" in payload["criteria"]["candidate_qlinear_mul_rounding_ids"]
    assert payload["criteria"]["per_axis_runtime_disagreement_configs"] >= 1
    assert payload["summary"]["configs"] == 160
    assert payload["summary"]["engine_errors"] == 0
    # Every runtime map is accounted for by the exact reference or the
    # zero-point-inside-rounding hypothesis (no unexplained maps).
    assert payload["summary"]["unexplained_configs"] == []
    assert set(payload["summary"]["classifications"]) <= {
        "clean",
        "ort_and_openvino_rounding",
        "openvino_only_rounding",
    }
