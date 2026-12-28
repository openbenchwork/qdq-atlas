from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _load_check_gate():
    path = ROOT / "experiments" / "check_gate.py"
    spec = importlib.util.spec_from_file_location("qdq_check_gate", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


check_gate = _load_check_gate()


def _copy_reports(tmp_path: Path) -> Path:
    target = tmp_path / "reports"
    target.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "reports" / "config-maps.json", target / "config-maps.json")
    shutil.copy2(ROOT / "reports" / "maps.npz", target / "maps.npz")
    return target


def _criteria_by_id(result: dict) -> dict[str, dict]:
    return {item["id"]: item for item in result["criteria"]}


def test_checked_in_gate_passes_and_is_fresh():
    result = check_gate.evaluate_gate(ROOT / "reports")
    assert result["gate_passed"] is True
    assert result["all_success_passed"] is True
    assert result["kill_triggered"] is False
    assert result["evidence_mismatches"] == 0
    assert result["errors"] == []

    criteria = _criteria_by_id(result)
    assert set(criteria) == {
        "published_config_maps",
        "exhaustive_domain_and_evidence_integrity",
        "zero_engine_errors",
        "maps_explained_and_unfused_ort_exact",
        "candidate_qlinear_mul_discrepancy",
        "known_prior_art_and_clean_controls",
    }
    assert all(item["passed"] for item in criteria.values())
    assert criteria["published_config_maps"]["observed"] == 160
    assert criteria["candidate_qlinear_mul_discrepancy"]["observed"] == 36
    assert all(not item["triggered"] for item in result["kill_criteria"])

    evidence = result["evidence"]
    assert evidence["inputs"]["config-maps.json"]["sha256"]
    assert evidence["inputs"]["maps.npz"]["sha256"]
    assert evidence["map_arrays"]["count"] == 1120
    assert evidence["map_arrays"]["aggregate_sha256"]

    saved = json.loads((ROOT / "reports" / "gate.json").read_text(encoding="utf-8"))
    assert saved == result
    assert check_gate.main(["--check"]) == 0


def test_gate_check_rejects_missing_or_stale_gate_json(tmp_path):
    reports = _copy_reports(tmp_path)
    assert check_gate.main(["--reports-dir", str(reports), "--check"]) == 1

    assert check_gate.main(["--reports-dir", str(reports)]) == 0
    assert check_gate.main(["--reports-dir", str(reports), "--check"]) == 0

    gate_path = reports / "gate.json"
    stale = json.loads(gate_path.read_text(encoding="utf-8"))
    stale["criteria"][0]["observed"] = 159
    gate_path.write_text(json.dumps(stale, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    assert check_gate.main(["--reports-dir", str(reports), "--check"]) == 1


def test_gate_fails_closed_on_tampered_map_array(tmp_path):
    reports = _copy_reports(tmp_path)
    with np.load(reports / "maps.npz", allow_pickle=False) as archive:
        arrays = {name: np.asarray(archive[name]).copy() for name in archive.files}
    key = "ort_enable_all/single-mul-u8-o13-tie-odd"
    tampered = arrays[key]
    tampered.flat[0] = np.uint8((int(tampered.flat[0]) + 1) % 256)
    arrays[key] = tampered
    np.savez_compressed(reports / "maps.npz", **arrays)

    result = check_gate.evaluate_gate(reports)
    assert result["gate_passed"] is False
    assert result["all_success_passed"] is False
    assert result["evidence_mismatches"] > 0
    assert not _criteria_by_id(result)["exhaustive_domain_and_evidence_integrity"]["passed"]


def test_gate_fails_closed_on_tampered_metadata(tmp_path):
    reports = _copy_reports(tmp_path)
    payload = json.loads((reports / "config-maps.json").read_text(encoding="utf-8"))
    payload["configs"][0]["runtimes"]["ort_enable_all"]["diff_count"] = 1
    (reports / "config-maps.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )

    result = check_gate.evaluate_gate(reports)
    assert result["gate_passed"] is False
    assert result["all_success_passed"] is False
    assert result["evidence_mismatches"] > 0
    assert not _criteria_by_id(result)["exhaustive_domain_and_evidence_integrity"]["passed"]


def test_gate_fails_closed_on_missing_evidence(tmp_path):
    reports = tmp_path / "reports"
    reports.mkdir()
    result = check_gate.evaluate_gate(reports)
    assert result["gate_passed"] is False
    assert result["all_success_passed"] is False
    assert result["errors"]
    assert all(not item["passed"] for item in result["criteria"])

    assert check_gate.main(["--reports-dir", str(reports)]) == 1
    written = json.loads((reports / "gate.json").read_text(encoding="utf-8"))
    assert written["gate_passed"] is False
    assert written["errors"]


def test_gate_fails_closed_on_missing_map_key(tmp_path):
    reports = _copy_reports(tmp_path)
    with np.load(reports / "maps.npz", allow_pickle=False) as archive:
        arrays = {name: np.asarray(archive[name]) for name in archive.files}
    missing_key = "openvino_cpu/single-mul-u8-o13-tie-odd"
    del arrays[missing_key]
    np.savez_compressed(reports / "maps.npz", **arrays)

    result = check_gate.evaluate_gate(reports)
    assert result["gate_passed"] is False
    assert result["evidence_mismatches"] > 0
    assert not _criteria_by_id(result)["exhaustive_domain_and_evidence_integrity"]["passed"]
    assert not _criteria_by_id(result)["maps_explained_and_unfused_ort_exact"]["passed"]
