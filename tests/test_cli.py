from __future__ import annotations

import json

import pytest

from qdq_atlas import cli
from qdq_atlas.configs import generate_configs


def test_cli_list_text_json_manifest_and_family_filter(tmp_path, capsys):
    assert cli.main(["list"]) == 0
    output = capsys.readouterr().out
    assert "160 configuration(s)" in output
    assert "single-mul-u8-o13-tie-odd" in output
    assert "peraxis-mul-u8-o21-both-odd" in output

    assert cli.main(["list", "--family", "chain"]) == 0
    output = capsys.readouterr().out
    assert "32 configuration(s)" in output
    assert "chain-addmul-u8-o13-both-odd" in output
    assert "single-add" not in output

    assert cli.main(["list", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert len(payload) == 160
    assert payload[0]["id"] == "single-add-u8-o13-clean-even"

    manifest = tmp_path / "configs.json"
    assert cli.main(["list", "--manifest", str(manifest)]) == 0
    capsys.readouterr()
    saved = json.loads(manifest.read_text())
    assert len(saved) == 160
    assert {item["id"] for item in saved} == {cfg.id for cfg in generate_configs()}


def test_cli_version_and_input_errors(capsys, monkeypatch):
    try:
        cli.main(["--version"])
    except SystemExit as exc:
        assert exc.code == 0
    else:  # pragma: no cover
        raise AssertionError("expected SystemExit")
    assert "qdq-atlas 0.1.0" in capsys.readouterr().out

    assert cli.main(["map", "--config", "does-not-exist"]) == 2
    assert "unknown config id" in capsys.readouterr().err

    assert cli.main(["run", "--config", "does-not-exist"]) == 2
    assert "unknown config id" in capsys.readouterr().err

    with pytest.raises(SystemExit) as excinfo:
        cli.main(["list", "--family", "bogus"])
    assert excinfo.value.code == 2

    monkeypatch.setattr(cli, "runtimes_installed", lambda: False)
    assert cli.main(["map", "--config", "single-mul-u8-o13-tie-odd"]) == 2
    assert "onnxruntime and openvino are required" in capsys.readouterr().err
    assert cli.main(["run", "--config", "single-mul-u8-o13-tie-odd"]) == 2
    assert "onnxruntime and openvino are required" in capsys.readouterr().err
