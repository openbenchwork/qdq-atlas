from __future__ import annotations

import random
from fractions import Fraction

import numpy as np

from qdq_atlas.configs import Config, Params, generate_configs
from qdq_atlas.reference import (
    decode_pair,
    exact_reference_map,
    hypothesis_maps,
    pair_grid,
    round_div_pow2,
)

BOUNDS = {"uint8": (0, 255), "int8": (-128, 127)}


def _round_even_fraction(value: Fraction) -> int:
    floor = value.numerator // value.denominator
    remainder = value - floor
    half = Fraction(1, 2)
    if remainder > half:
        return floor + 1
    if remainder < half:
        return floor
    return floor if floor % 2 == 0 else floor + 1


def _quantize(value: Fraction, scale: float, zp: int, bounds: tuple[int, int], alt: bool) -> int:
    scale_fraction = Fraction(scale)
    if alt:
        rounded = _round_even_fraction(value / scale_fraction + zp)
    else:
        rounded = _round_even_fraction(value / scale_fraction) + zp
    return max(bounds[0], min(bounds[1], rounded))


def _oracle_single(op: str, p: Params, dtype: str, alt: bool, x: int, y: int) -> int:
    xf = Fraction(x - p.zx) * Fraction(p.sx)
    yf = Fraction(y - p.zy) * Fraction(p.sy)
    value = xf + yf if op == "Add" else xf * yf
    return _quantize(value, p.so, p.zo, BOUNDS[dtype], alt)


def _oracle_chain(config: Config, p: Params, alt: bool, x: int, y: int) -> int:
    assert config.op2 is not None and p.si is not None and p.zi is not None
    bounds = BOUNDS[config.dtype]
    xf = Fraction(x - p.zx) * Fraction(p.sx)
    yf = Fraction(y - p.zy) * Fraction(p.sy)
    value1 = xf + yf if config.op1 == "Add" else xf * yf
    q1 = _quantize(value1, p.si, p.zi, bounds, alt)
    u = Fraction(q1 - p.zi) * Fraction(p.si)
    value2 = u + yf if config.op2 == "Add" else u * yf
    return _quantize(value2, p.so, p.zo, bounds, alt)


def test_round_div_pow2_matches_fraction_half_to_even():
    values = np.array([-9, -7, -5, -3, -2, -1, 0, 1, 2, 3, 5, 7, 9, 15], dtype=np.int64)
    for exponent in (-3, -2, -1, 0, 1, 2):
        factor = Fraction(2) ** exponent
        expected = np.array(
            [_round_even_fraction(Fraction(int(v)) * factor) for v in values],
            dtype=np.int64,
        )
        assert np.array_equal(round_div_pow2(values, exponent), expected), exponent
    assert round_div_pow2(np.array([1]), -1).tolist() == [0]  # 0.5 -> 0
    assert round_div_pow2(np.array([3]), -1).tolist() == [2]  # 1.5 -> 2
    assert round_div_pow2(np.array([-1]), -1).tolist() == [0]  # -0.5 -> 0
    assert round_div_pow2(np.array([-3]), -1).tolist() == [-2]  # -1.5 -> -2


def test_pair_grid_and_decode_roundtrip():
    for dtype, (lo, hi) in BOUNDS.items():
        x, y = pair_grid(dtype)
        assert x.shape == y.shape == (65536,)
        assert int(x[0]) == int(y[0]) == lo
        assert int(x[1]) == lo and int(y[1]) == lo + 1
        assert int(x[256]) == lo + 1
        assert int(x[-1]) == int(y[-1]) == hi
        for index in (0, 1, 255, 256, 257, 65535):
            pair = decode_pair(dtype, index)
            lo2, _ = BOUNDS[dtype]
            assert (pair[0] - lo2) * 256 + (pair[1] - lo2) == index


def _sample_indices(dtype: str, count: int = 80) -> list[int]:
    rng = random.Random(1234)
    lo, hi = BOUNDS[dtype]
    indices = {
        0,
        1,
        255,
        256,
        257,
        255 * 256 + 255,
        128 * 256 + 128,
        (lo + 127 - lo) * 256 + (hi - lo),
        (hi - lo) * 256 + (lo - lo),
    }
    while len(indices) < count:
        x = rng.randint(lo, hi)
        y = rng.randint(lo, hi)
        indices.add((x - lo) * 256 + (y - lo))
    return sorted(indices)


def test_exact_reference_matches_fraction_oracle_on_sampled_workloads():
    by_id = {cfg.id: cfg for cfg in generate_configs()}
    cases = (
        "single-add-u8-o13-tie-odd",
        "single-add-u8-o13-tie-odd-inputzp",
        "single-mul-u8-o13-tie-odd-quarter",
        "int8-mul-i8-o13-odd-neg",
        "int8-add-i8-o21-asym-odd",
        "peraxis-mul-u8-o13-both-odd",
        "chain-addmul-u8-o13-both-odd",
        "chain-muladd-u8-o21-final-odd",
        "chain-mulmul-u8-o13-mid-odd",
    )
    for case_id in cases:
        config = by_id[case_id]
        for alt in (False, True):
            reference = exact_reference_map(config, alt=alt)
            indices = _sample_indices(config.dtype)
            if config.family == "per_axis":
                assert reference.shape == (2, 65536)
                for channel, params in enumerate(config.params):
                    for index in indices:
                        x, y = decode_pair(config.dtype, index)
                        expected = _oracle_single(
                            config.op1, params, config.dtype, alt, x, y
                        )
                        assert int(reference[channel, index]) == expected, (
                            case_id,
                            alt,
                            channel,
                            x,
                            y,
                        )
            else:
                assert reference.shape == (65536,)
                params = config.params[0]
                for index in indices:
                    x, y = decode_pair(config.dtype, index)
                    if config.family == "chain":
                        expected = _oracle_chain(config, params, alt, x, y)
                    else:
                        expected = _oracle_single(
                            config.op1, params, config.dtype, alt, x, y
                        )
                    assert int(reference[index]) == expected, (case_id, alt, x, y)


def test_known_witness_cells_and_counts():
    by_id = {cfg.id: cfg for cfg in generate_configs()}
    mul = by_id["single-mul-u8-o13-tie-odd"]
    spec = exact_reference_map(mul, alt=False)
    alt = exact_reference_map(mul, alt=True)
    index = 1 * 256 + 1  # x=1, y=1
    assert int(spec[index]) == 1
    assert int(alt[index]) == 2
    assert int(np.count_nonzero(spec != alt)) == 735

    add = by_id["single-add-u8-o13-tie-odd"]
    spec_add = exact_reference_map(add, alt=False)
    alt_add = exact_reference_map(add, alt=True)
    index_add = 0 * 256 + 1  # x=0, y=1
    assert int(spec_add[index_add]) == 1
    assert int(alt_add[index_add]) == 2
    assert int(np.count_nonzero(spec_add != alt_add)) == 32766

    clean = by_id["single-mul-u8-o13-clean-even"]
    assert np.array_equal(
        exact_reference_map(clean, alt=False), exact_reference_map(clean, alt=True)
    )


def test_hypothesis_maps_shapes_and_clean_equality():
    by_id = {cfg.id: cfg for cfg in generate_configs()}
    clean = hypothesis_maps(by_id["single-add-u8-o13-clean-even"])
    assert set(clean) == {"spec", "alt"}
    assert np.array_equal(clean["spec"], clean["alt"])
    chain = hypothesis_maps(by_id["chain-addmul-u8-o13-both-odd"])
    assert {"spec", "alt"} <= set(chain)
    assert not np.array_equal(chain["spec"], chain["alt"])
    assert chain["alt"].dtype == np.uint8
    periodic = hypothesis_maps(by_id["peraxis-mul-u8-o13-both-odd"])
    assert periodic["spec"].shape == (2, 65536)
    assert periodic["alt"].shape == (2, 65536)
