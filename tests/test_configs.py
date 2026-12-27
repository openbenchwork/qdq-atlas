from __future__ import annotations

import json

import pytest

from qdq_atlas.configs import (
    DOMAIN_SIZE,
    EXPECTED_CONFIG_COUNT,
    SUPPORTED_OPSETS,
    Config,
    Params,
    config_manifest,
    dyadic_exponent,
    generate_configs,
)


def test_config_set_counts_and_unique_ids():
    configs = generate_configs()
    assert len(configs) == EXPECTED_CONFIG_COUNT == 160
    ids = [config.id for config in configs]
    assert len(set(ids)) == len(ids)
    families: dict[str, int] = {}
    for config in configs:
        families[config.family] = families.get(config.family, 0) + 1
        assert config.op1 in ("Add", "Mul")
        assert config.opset in SUPPORTED_OPSETS
        assert config.description()
        assert config.pair_count() == DOMAIN_SIZE * config.channels()
    assert families == {
        "single": 72,
        "broadcast": 16,
        "int8": 24,
        "chain": 32,
        "per_axis": 16,
    }
    assert generate_configs() == configs


def test_params_scale_and_zero_point_validation():
    assert dyadic_exponent(1.0) == 0
    assert dyadic_exponent(0.5) == -1
    assert dyadic_exponent(0.25) == -2
    assert dyadic_exponent(4.0) == 2
    with pytest.raises(ValueError):
        dyadic_exponent(0.3)
    with pytest.raises(ValueError):
        dyadic_exponent(0.0)
    with pytest.raises(ValueError):
        dyadic_exponent(-1.0)
    with pytest.raises(ValueError):
        Params(sx=1, sy=1, so=1, zx=0, zy=0, zo=0, si=2.0)
    with pytest.raises(ValueError):
        Config("bad", "single", "Add", None, "uint8", 13, (256, 256), (Params(1, 1, 1, 0, 0, 256),))
    with pytest.raises(ValueError):
        Config("bad", "int8", "Add", None, "int8", 13, (256, 256), (Params(1, 1, 1, 0, 0, 128),))


def test_config_validation_rejects_bad_shapes_and_dtypes():
    p = Params(sx=1, sy=1, so=1, zx=0, zy=0, zo=0)
    with pytest.raises(ValueError):
        Config("bad", "int8", "Add", None, "uint8", 13, (256, 256), (p,))
    with pytest.raises(ValueError):
        Config("bad", "per_axis", "Add", None, "uint8", 13, (2, 256, 256), (p,))
    with pytest.raises(ValueError):
        Config("bad", "chain", "Add", None, "uint8", 13, (256, 256), (p,))
    with pytest.raises(ValueError):
        Config("bad", "broadcast", "Add", None, "uint8", 13, (256, 256), (p,))
    with pytest.raises(ValueError):
        Config("bad", "single", "Add", None, "uint8", 12, (256, 256), (p,))


def test_config_manifest_serializes_and_flags_families():
    manifest = config_manifest()
    text = json.dumps(manifest)
    assert "candidate" not in text  # config manifest is data only; labels live in results
    assert len(manifest) == 160
    assert manifest[0]["family"] == "single"
    by_id = {item["id"]: item for item in manifest}
    assert by_id["single-mul-u8-o13-tie-odd"]["params"][0]["scale_exponents"] == {
        "sx": 0,
        "sy": 0,
        "so": 1,
    }
    assert by_id["chain-addmul-u8-o13-both-odd"]["op2"] == "Mul"
    assert by_id["chain-addmul-u8-o13-both-odd"]["params"][0]["scales"]["si"] == 2.0
    assert by_id["broadcast-add-u8-o13-tie-odd"]["broadcast"] is True
    assert by_id["peraxis-mul-u8-o13-both-odd"]["axis"] == 0
    assert by_id["peraxis-mul-u8-o13-both-odd"]["pair_count"] == 131072
    assert by_id["int8-add-i8-o13-odd-neg"]["dtype"] == "int8"
    assert by_id["int8-add-i8-o13-odd-neg"]["opset"] == 13
