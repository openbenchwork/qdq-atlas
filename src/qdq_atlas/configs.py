"""Configuration definitions for the exhaustive QDQ input-domain maps."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

EXPECTED_CONFIG_COUNT = 160
DOMAIN_SIZE = 256 * 256  # all ordered pairs for u8 (0..255) or i8 (-128..127)
SUPPORTED_OPSETS = (13, 19, 21)


def dyadic_exponent(value: float) -> int:
    """Return e such that value == 2**e exactly, rejecting non-dyadic scales."""

    if value <= 0:
        raise ValueError(f"scale must be positive, got {value!r}")
    mantissa, exponent = math.frexp(float(value))
    if mantissa != 0.5:
        raise ValueError(f"scale must be a power of two, got {value!r}")
    return exponent - 1


@dataclass(frozen=True)
class Params:
    """Quantization parameters shared by one channel (or the whole tensor)."""

    sx: float
    sy: float
    so: float
    zx: int
    zy: int
    zo: int
    si: float | None = None
    zi: int | None = None

    def __post_init__(self) -> None:
        for name in ("sx", "sy", "so"):
            dyadic_exponent(getattr(self, name))
        if (self.si is None) != (self.zi is None):
            raise ValueError("si and zi must be provided together")
        if self.si is not None:
            dyadic_exponent(self.si)

    def scales(self) -> dict[str, float]:
        result = {"sx": self.sx, "sy": self.sy, "so": self.so}
        if self.si is not None:
            result["si"] = self.si
        return result

    def scale_exponents(self) -> dict[str, int]:
        return {name: dyadic_exponent(value) for name, value in self.scales().items()}

    def zero_points(self) -> dict[str, int]:
        result = {"zx": self.zx, "zy": self.zy, "zo": self.zo}
        if self.zi is not None:
            result["zi"] = self.zi
        return result

    def to_dict(self) -> dict[str, Any]:
        return {
            "scales": self.scales(),
            "scale_exponents": self.scale_exponents(),
            "zero_points": self.zero_points(),
        }


@dataclass(frozen=True)
class Config:
    """One graph and quantization-parameter configuration."""

    id: str
    family: str
    op1: str
    op2: str | None
    dtype: str
    opset: int
    shape: tuple[int, ...]
    params: tuple[Params, ...]
    axis: int | None = None
    broadcast: bool = False

    def __post_init__(self) -> None:
        if self.family not in {"single", "broadcast", "int8", "chain", "per_axis"}:
            raise ValueError(f"unknown family {self.family!r}")
        if self.op1 not in {"Add", "Mul"}:
            raise ValueError(f"unknown op1 {self.op1!r}")
        if self.family == "chain":
            if self.op2 not in {"Add", "Mul"}:
                raise ValueError(f"chain requires op2 Add/Mul, got {self.op2!r}")
            if len(self.params) != 1 or self.params[0].si is None:
                raise ValueError("chain requires one Params with si/zi")
            if len(self.shape) != 2:
                raise ValueError("chain shape must be 2-D")
        else:
            if self.op2 is not None:
                raise ValueError("non-chain config must not define op2")
            if any(p.si is not None for p in self.params):
                raise ValueError("non-chain params must not define si/zi")
        if self.dtype == "int8":
            if self.family != "int8":
                raise ValueError("int8 dtype is reserved for the int8 family")
            bounds = (-128, 127)
        elif self.dtype == "uint8":
            if self.family == "int8":
                raise ValueError("int8 family must use int8 dtype")
            bounds = (0, 255)
        else:
            raise ValueError(f"unknown dtype {self.dtype!r}")
        if self.opset not in SUPPORTED_OPSETS:
            raise ValueError(f"unsupported opset {self.opset}")
        for params in self.params:
            for name, value in params.zero_points().items():
                if not bounds[0] <= value <= bounds[1]:
                    raise ValueError(
                        f"zero point {name}={value} out of {bounds} for {self.dtype}"
                    )
        if self.family == "per_axis":
            if self.axis is None or len(self.shape) != 3 or len(self.params) != self.shape[self.axis]:
                raise ValueError("per_axis requires axis and one Params per channel")
            if self.broadcast:
                raise ValueError("per_axis cannot also be broadcast")
        else:
            if self.axis is not None or len(self.params) != 1:
                raise ValueError("non-per-axis config requires exactly one Params and no axis")
            if self.family == "broadcast":
                if not self.broadcast or len(self.shape) != 2 or self.shape[0] != 256:
                    raise ValueError("broadcast config requires broadcast=True and shape (256,256)")
            elif self.broadcast:
                raise ValueError("only broadcast family may set broadcast=True")

    @property
    def pattern(self) -> str:
        if self.op2 is None:
            return self.op1
        return f"{self.op1}+{self.op2}"

    def channels(self) -> int:
        return len(self.params)

    def pair_count(self) -> int:
        return DOMAIN_SIZE * self.channels()

    def description(self) -> str:
        text = f"{self.pattern} {self.dtype} opset {self.opset}"
        if self.family == "chain":
            text += " (two Q/DQ stages)"
        if self.family == "per_axis":
            text += f" (per-axis, {len(self.params)} channels)"
        if self.broadcast:
            text += " (row-broadcast second operand)"
        return text

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "family": self.family,
            "op1": self.op1,
            "op2": self.op2,
            "pattern": self.pattern,
            "dtype": self.dtype,
            "opset": self.opset,
            "shape": list(self.shape),
            "axis": self.axis,
            "broadcast": self.broadcast,
            "description": self.description(),
            "params": [params.to_dict() for params in self.params],
            "pair_count": self.pair_count(),
        }


def _p(
    sx: float,
    sy: float,
    so: float,
    zx: int,
    zy: int,
    zo: int,
    *,
    si: float | None = None,
    zi: int | None = None,
) -> Params:
    return Params(sx=sx, sy=sy, so=so, zx=zx, zy=zy, zo=zo, si=si, zi=zi)


SINGLE_U8_CASES: tuple[tuple[str, Params], ...] = (
    ("clean-even", _p(1, 1, 2, 0, 0, 2)),
    ("tie-odd", _p(1, 1, 2, 0, 0, 1)),
    ("tie-odd-3", _p(1, 1, 2, 1, 2, 3)),
    ("tie-odd-inputzp", _p(0.5, 0.5, 1, 1, 2, 1)),
    ("tie-odd-quarter", _p(1, 1, 4, 1, 1, 3)),
    ("tie-odd-asym", _p(2, 0.5, 2, 3, 4, 1)),
    ("no-tie-odd-same", _p(1, 1, 1, 0, 0, 1)),
    ("no-tie-odd-double", _p(2, 2, 2, 3, 4, 5)),
    ("saturate-odd", _p(1, 1, 2, 0, 0, 255)),
    ("highzp-even", _p(1, 1, 2, 128, 128, 128)),
    ("highzp-odd", _p(1, 1, 2, 128, 129, 129)),
    ("clean-even-boundary", _p(0.5, 0.5, 1, 5, 9, 254)),
)

BROADCAST_U8_CASES: tuple[tuple[str, Params], ...] = (
    ("clean-even", _p(1, 1, 2, 0, 0, 2)),
    ("tie-odd", _p(1, 1, 2, 0, 0, 1)),
    ("tie-odd-inputzp", _p(0.5, 0.5, 1, 1, 2, 1)),
    ("no-tie-odd-same", _p(1, 1, 1, 0, 0, 1)),
)

INT8_CASES: tuple[tuple[str, Params], ...] = (
    ("clean-even", _p(1, 1, 2, 0, 0, 2)),
    ("odd-pos", _p(1, 1, 2, 0, 0, 1)),
    ("odd-neg", _p(1, 1, 2, -1, 1, -1)),
    ("no-tie-odd", _p(1, 1, 1, 0, 0, 3)),
    ("asym-odd", _p(0.5, 0.5, 1, -64, 64, -3)),
    ("saturate-odd", _p(1, 1, 2, 0, 0, -127)),
)

CHAIN_CASES: tuple[tuple[str, Params], ...] = (
    ("both-even", _p(1, 1, 2, 0, 0, 2, si=2, zi=2)),
    ("mid-odd", _p(1, 1, 2, 0, 0, 2, si=2, zi=1)),
    ("final-odd", _p(1, 1, 2, 0, 0, 1, si=1, zi=2)),
    ("both-odd", _p(1, 1, 2, 0, 0, 1, si=2, zi=1)),
)

PER_AXIS_CASES: tuple[tuple[str, tuple[Params, Params]], ...] = (
    ("both-even", (_p(1, 1, 2, 0, 0, 2), _p(1, 1, 2, 1, 2, 0))),
    ("channel0-odd", (_p(1, 1, 2, 0, 0, 1), _p(1, 1, 1, 1, 2, 255))),
    ("both-odd", (_p(0.5, 0.5, 1, 1, 2, 1), _p(1, 1, 2, 128, 129, 3))),
    ("asym-odd", (_p(2, 0.5, 2, 3, 4, 1), _p(1, 1, 0.5, 0, 0, 128))),
)


def generate_configs() -> list[Config]:
    """Return the deterministic 160-configuration atlas, grouped by family."""

    configs: list[Config] = []

    for opset in (13, 19, 21):
        for op in ("Add", "Mul"):
            for case_name, params in SINGLE_U8_CASES:
                configs.append(
                    Config(
                        id=f"single-{op.lower()}-u8-o{opset}-{case_name}",
                        family="single",
                        op1=op,
                        op2=None,
                        dtype="uint8",
                        opset=opset,
                        shape=(256, 256),
                        params=(params,),
                    )
                )

    for opset in (13, 21):
        for op in ("Add", "Mul"):
            for case_name, params in BROADCAST_U8_CASES:
                configs.append(
                    Config(
                        id=f"broadcast-{op.lower()}-u8-o{opset}-{case_name}",
                        family="broadcast",
                        op1=op,
                        op2=None,
                        dtype="uint8",
                        opset=opset,
                        shape=(256, 256),
                        params=(params,),
                        broadcast=True,
                    )
                )

    for opset in (13, 21):
        for op in ("Add", "Mul"):
            for case_name, params in INT8_CASES:
                configs.append(
                    Config(
                        id=f"int8-{op.lower()}-i8-o{opset}-{case_name}",
                        family="int8",
                        op1=op,
                        op2=None,
                        dtype="int8",
                        opset=opset,
                        shape=(256, 256),
                        params=(params,),
                    )
                )

    for opset in (13, 21):
        for op1, op2 in (("Add", "Add"), ("Add", "Mul"), ("Mul", "Add"), ("Mul", "Mul")):
            for case_name, params in CHAIN_CASES:
                configs.append(
                    Config(
                        id=f"chain-{op1.lower()}{op2.lower()}-u8-o{opset}-{case_name}",
                        family="chain",
                        op1=op1,
                        op2=op2,
                        dtype="uint8",
                        opset=opset,
                        shape=(256, 256),
                        params=(params,),
                    )
                )

    for opset in (13, 21):
        for op in ("Add", "Mul"):
            for case_name, per_channel in PER_AXIS_CASES:
                configs.append(
                    Config(
                        id=f"peraxis-{op.lower()}-u8-o{opset}-{case_name}",
                        family="per_axis",
                        op1=op,
                        op2=None,
                        dtype="uint8",
                        opset=opset,
                        shape=(2, 256, 256),
                        params=per_channel,
                        axis=0,
                    )
                )

    ids = [config.id for config in configs]
    if len(ids) != len(set(ids)):
        raise AssertionError("duplicate config ids")
    if len(configs) != EXPECTED_CONFIG_COUNT:
        raise AssertionError(f"expected {EXPECTED_CONFIG_COUNT} configs, got {len(configs)}")
    return configs


def config_manifest() -> list[dict[str, Any]]:
    return [config.to_dict() for config in generate_configs()]
