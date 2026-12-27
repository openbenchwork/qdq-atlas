"""Tiny weight-free ONNX QDQ graph builders."""

from __future__ import annotations

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from .configs import Config, Params

NP_DTYPE = {"uint8": np.uint8, "int8": np.int8}
ONNX_DTYPE = {"uint8": TensorProto.UINT8, "int8": TensorProto.INT8}


def _initializer(name: str, value: np.ndarray) -> onnx.TensorProto:
    return numpy_helper.from_array(value, name)


def _params_initializers(
    prefix: str,
    params: Params,
    dtype: str,
    *,
    vector: bool,
) -> list[onnx.TensorProto]:
    npdt = NP_DTYPE[dtype]
    result: list[onnx.TensorProto] = []

    def add_scale(key: str, value: float) -> None:
        arr = np.array([value] if vector else value, dtype=np.float32)
        result.append(_initializer(f"{prefix}_{key}", arr))

    def add_zp(key: str, value: int) -> None:
        arr = np.array([value] if vector else value, dtype=npdt)
        result.append(_initializer(f"{prefix}_{key}", arr))

    add_scale("sx", params.sx)
    add_zp("zx", params.zx)
    add_scale("sy", params.sy)
    add_zp("zy", params.zy)
    add_scale("so", params.so)
    add_zp("zo", params.zo)
    if params.si is not None and params.zi is not None:
        add_scale("si", params.si)
        add_zp("zi", params.zi)
    return result


def build_onnx_model(config: Config) -> onnx.ModelProto:
    """Build the static-shape ONNX QDQ model for one configuration."""

    tp = ONNX_DTYPE[config.dtype]
    inits: list[onnx.TensorProto] = []
    node_kwargs: dict[str, int] = {}

    if config.family == "per_axis":
        assert config.axis is not None
        node_kwargs["axis"] = config.axis
        # Initializers are one value per channel: group each parameter name.
        arrays: dict[str, list[float]] = {
            "sx": [],
            "sy": [],
            "so": [],
        }
        if config.params[0].si is not None:
            arrays["si"] = []
        zps: dict[str, list[int]] = {"zx": [], "zy": [], "zo": []}
        if config.params[0].zi is not None:
            zps["zi"] = []
        for params in config.params:
            for key in arrays:
                arrays[key].append(getattr(params, key))
            for key in zps:
                zps[key].append(getattr(params, key))
        for key, values in arrays.items():
            inits.append(
                _initializer(f"p_{key}", np.array(values, dtype=np.float32))
            )
        for key, values in zps.items():
            inits.append(
                _initializer(f"p_{key}", np.array(values, dtype=NP_DTYPE[config.dtype]))
            )
        input_x_shape = list(config.shape)
        input_y_shape = list(config.shape)
    else:
        inits.extend(
            _params_initializers(
                "p", config.params[0], config.dtype, vector=False
            )
        )
        input_x_shape = list(config.shape)
        if config.broadcast:
            input_y_shape = [1, config.shape[1]]
        else:
            input_y_shape = list(config.shape)

    x_info = helper.make_tensor_value_info("x", tp, input_x_shape)
    y_info = helper.make_tensor_value_info("y", tp, input_y_shape)
    out_info = helper.make_tensor_value_info("out", tp, list(config.shape))

    def prefix_params(prefix: str) -> str:
        return prefix if config.family != "per_axis" else "p"

    p = prefix_params("p")
    nodes = [
        helper.make_node(
            "DequantizeLinear",
            ["x", f"{p}_sx", f"{p}_zx"],
            ["xf"],
            **node_kwargs,
        ),
        helper.make_node(
            "DequantizeLinear",
            ["y", f"{p}_sy", f"{p}_zy"],
            ["yf"],
            **node_kwargs,
        ),
    ]
    if config.family == "chain":
        nodes.extend(
            [
                helper.make_node(config.op1, ["xf", "yf"], ["t1"]),
                helper.make_node(
                    "QuantizeLinear", ["t1", f"{p}_si", f"{p}_zi"], ["qmid"], **node_kwargs
                ),
                helper.make_node(
                    "DequantizeLinear",
                    ["qmid", f"{p}_si", f"{p}_zi"],
                    ["umid"],
                    **node_kwargs,
                ),
                helper.make_node(config.op2 or "Add", ["umid", "yf"], ["t2"]),
                helper.make_node(
                    "QuantizeLinear", ["t2", f"{p}_so", f"{p}_zo"], ["out"], **node_kwargs
                ),
            ]
        )
    else:
        nodes.extend(
            [
                helper.make_node(config.op1, ["xf", "yf"], ["t"]),
                helper.make_node(
                    "QuantizeLinear", ["t", f"{p}_so", f"{p}_zo"], ["out"], **node_kwargs
                ),
            ]
        )

    graph = helper.make_graph(nodes, config.id, [x_info, y_info], [out_info], inits)
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", config.opset)]
    )
    model.ir_version = min(model.ir_version, 10 if config.opset >= 19 else 8)
    onnx.checker.check_model(model)
    return model
