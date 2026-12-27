"""Exact dyadic/rational reference maps for QDQ Add/Mul graphs.

All scales in the atlas are powers of two, so every dequantized value, sum and
product has an exact finite binary representation.  This module performs the
reference arithmetic with integers and exact rounding (round-to-nearest, ties
to even), never floating point, then saturates to the output dtype.

The ONNX QuantizeLinear formula is::

    y = saturate(round_to_even(x / scale) + zero_point)

The alternative hypothesis maps the case where a fused runtime adds the output
zero point *before* rounding (``round_to_even(x / scale + zero_point)``).
"""

from __future__ import annotations

import numpy as np

from .configs import Config, Params, dyadic_exponent

DTYPE_BOUNDS = {"uint8": (0, 255), "int8": (-128, 127)}
NP_DTYPE = {"uint8": np.uint8, "int8": np.int8}


def pair_grid(dtype: str) -> tuple[np.ndarray, np.ndarray]:
    """Return flat (x, y) arrays in canonical pair order.

    For uint8 the index is ``x * 256 + y`` with x, y in 0..255.
    For int8 the index is ``(x + 128) * 256 + (y + 128)``.
    """

    lo, hi = DTYPE_BOUNDS[dtype]
    values = np.arange(lo, hi + 1, dtype=np.int64)
    x = np.repeat(values, 256)
    y = np.tile(values, 256)
    return x, y


def decode_pair(dtype: str, index: int) -> tuple[int, int]:
    """Decode a pair index in canonical order back to (x, y) values."""

    lo, _ = DTYPE_BOUNDS[dtype]
    return index // 256 + lo, index % 256 + lo


def round_div_pow2(numerator: np.ndarray, exponent: int) -> np.ndarray:
    """Exactly round ``numerator * 2**exponent`` to nearest integer, ties to even."""

    num = np.asarray(numerator, dtype=np.int64)
    if exponent >= 0:
        return num << exponent
    shift = -exponent
    denominator = 1 << shift
    half = 1 << (shift - 1)
    sign = np.where(num < 0, -1, 1)
    magnitude = np.abs(num)
    quotient = magnitude >> shift
    remainder = magnitude & (denominator - 1)
    increment = (remainder > half) | ((remainder == half) & ((quotient & 1) == 1))
    rounded = quotient + increment.astype(np.int64)
    return sign * rounded


def _quantize_spec(
    numerator: np.ndarray, exponent: int, scale_exp: int, zero_point: int, dtype: str
) -> np.ndarray:
    rounded = round_div_pow2(numerator, exponent - scale_exp)
    lo, hi = DTYPE_BOUNDS[dtype]
    return np.clip(rounded + zero_point, lo, hi)


def _quantize_alt(
    numerator: np.ndarray, exponent: int, scale_exp: int, zero_point: int, dtype: str
) -> np.ndarray:
    # round(value/scale + zero_point): fold zero_point inside the rounding.
    shift = exponent - scale_exp
    if shift >= 0:
        combined = (numerator << shift) + zero_point
        combined_exp = 0
    else:
        k = -shift
        combined = numerator + (zero_point << k)
        combined_exp = -k
    rounded = round_div_pow2(combined, combined_exp)
    lo, hi = DTYPE_BOUNDS[dtype]
    return np.clip(rounded, lo, hi)


def _op_value(
    op: str, left: np.ndarray, left_exp: int, right: np.ndarray, right_exp: int
) -> tuple[np.ndarray, int]:
    """Return (numerator, exponent) for left*2**left_exp OP right*2**right_exp."""

    if op == "Add":
        common = min(left_exp, right_exp)
        numerator = (left << (left_exp - common)) + (right << (right_exp - common))
        return numerator, common
    if op == "Mul":
        return left * right, left_exp + right_exp
    raise AssertionError(op)


def _single_op_map(op: str, params: Params, dtype: str, alt: bool) -> np.ndarray:
    x, y = pair_grid(dtype)
    dx = x - params.zx
    dy = y - params.zy
    ex = dyadic_exponent(params.sx)
    ey = dyadic_exponent(params.sy)
    eo = dyadic_exponent(params.so)
    numerator, exponent = _op_value(op, dx, ex, dy, ey)
    if alt:
        quantized = _quantize_alt(numerator, exponent, eo, params.zo, dtype)
    else:
        quantized = _quantize_spec(numerator, exponent, eo, params.zo, dtype)
    return quantized.astype(NP_DTYPE[dtype])


def _chain_map(config: Config, params: Params, alt1: bool, alt2: bool) -> np.ndarray:
    assert config.op2 is not None and params.si is not None and params.zi is not None
    dtype = config.dtype
    x, y = pair_grid(dtype)
    dx = x - params.zx
    dy = y - params.zy
    ex = dyadic_exponent(params.sx)
    ey = dyadic_exponent(params.sy)
    ei = dyadic_exponent(params.si)
    eo = dyadic_exponent(params.so)

    num1, exp1 = _op_value(config.op1, dx, ex, dy, ey)
    if alt1:
        q1 = _quantize_alt(num1, exp1, ei, params.zi, dtype)
    else:
        q1 = _quantize_spec(num1, exp1, ei, params.zi, dtype)

    # Second stage consumes DQ(q1) and the same dequantized y operand as the model.
    u = q1 - params.zi
    num2, exp2 = _op_value(config.op2, u, ei, dy, ey)
    if alt2:
        q2 = _quantize_alt(num2, exp2, eo, params.zo, dtype)
    else:
        q2 = _quantize_spec(num2, exp2, eo, params.zo, dtype)
    return q2.astype(NP_DTYPE[dtype])


def exact_reference_map(config: Config, *, alt: bool = False) -> np.ndarray:
    """Return the exact rational reference map for a config.

    ``alt=False`` follows the ONNX QuantizeLinear formula (round then add zero
    point).  ``alt=True`` applies zero-point-inside-rounding at every quantize
    stage, giving the alternative hypothesis map.

    Shapes: non-per-axis configs return a flat array of 65,536 values in
    canonical pair order; per-axis configs return an array of shape
    ``(channels, 65536)``.
    """

    alt_stages = (alt, alt) if config.family == "chain" else (alt,)
    if config.family == "per_axis":
        return np.stack(
            [_exact_one(config, params, alt_stages) for params in config.params]
        )
    return _exact_one(config, config.params[0], alt_stages)


def _exact_one(config: Config, params: Params, alt_stages: tuple[bool, ...]) -> np.ndarray:
    if config.family == "chain":
        return _chain_map(config, params, alt_stages[0], alt_stages[1])
    return _single_op_map(config.op1, params, config.dtype, alt_stages[0])


def hypothesis_maps(config: Config) -> dict[str, np.ndarray]:
    """All candidate formula maps for classification, keyed by hypothesis name."""

    if config.family == "chain":
        maps = {
            "spec": exact_reference_map(config, alt=False),
            "alt": exact_reference_map(config, alt=True),
        }
        params = config.params[0]
        stage1 = _chain_map(config, params, True, False)
        stage2 = _chain_map(config, params, False, True)
        if not np.array_equal(stage1, maps["spec"]) and not np.array_equal(stage1, maps["alt"]):
            maps["alt_stage1_only"] = stage1
        if not np.array_equal(stage2, maps["spec"]) and not np.array_equal(stage2, maps["alt"]):
            maps["alt_stage2_only"] = stage2
        return maps
    return {
        "spec": exact_reference_map(config, alt=False),
        "alt": exact_reference_map(config, alt=True),
    }
