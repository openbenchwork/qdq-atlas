from __future__ import annotations

import numpy as np
import onnx
from onnx import TensorProto, numpy_helper
from onnx.reference import ReferenceEvaluator

from qdq_atlas.atlas import make_feeds
from qdq_atlas.configs import generate_configs
from qdq_atlas.model import build_onnx_model
from qdq_atlas.reference import exact_reference_map


def test_all_configs_build_valid_onnx_models():
    configs = generate_configs()
    assert len(configs) == 160
    for config in configs:
        model = build_onnx_model(config)
        onnx.checker.check_model(model)
        assert model.graph.name == config.id
        opsets = [op.version for op in model.opset_import]
        assert opsets == [config.opset]


def test_single_model_structure_and_initializers():
    by_id = {cfg.id: cfg for cfg in generate_configs()}
    config = by_id["single-mul-u8-o13-tie-odd"]
    model = build_onnx_model(config)
    ops = [node.op_type for node in model.graph.node]
    assert ops == ["DequantizeLinear", "DequantizeLinear", "Mul", "QuantizeLinear"]
    inputs = {item.name: item for item in model.graph.input}
    assert inputs["x"].type.tensor_type.elem_type == TensorProto.UINT8
    dims = [d.dim_value for d in inputs["x"].type.tensor_type.shape.dim]
    assert dims == [256, 256]
    inits = {item.name: numpy_helper.to_array(item) for item in model.graph.initializer}
    assert float(inits["p_sx"]) == 1.0
    assert float(inits["p_so"]) == 2.0
    assert int(inits["p_zo"]) == 1
    assert inits["p_zo"].dtype == np.uint8


def test_chain_broadcast_int8_and_per_axis_models():
    by_id = {cfg.id: cfg for cfg in generate_configs()}

    chain = by_id["chain-addmul-u8-o13-both-odd"]
    model = build_onnx_model(chain)
    assert [node.op_type for node in model.graph.node] == [
        "DequantizeLinear",
        "DequantizeLinear",
        "Add",
        "QuantizeLinear",
        "DequantizeLinear",
        "Mul",
        "QuantizeLinear",
    ]
    inits = {item.name: numpy_helper.to_array(item) for item in model.graph.initializer}
    assert float(inits["p_si"]) == 2.0
    assert int(inits["p_zi"]) == 1

    broadcast = by_id["broadcast-add-u8-o13-tie-odd"]
    model = build_onnx_model(broadcast)
    inputs = {item.name: item for item in model.graph.input}
    assert [d.dim_value for d in inputs["x"].type.tensor_type.shape.dim] == [256, 256]
    assert [d.dim_value for d in inputs["y"].type.tensor_type.shape.dim] == [1, 256]

    signed = by_id["int8-add-i8-o13-odd-neg"]
    model = build_onnx_model(signed)
    inputs = {item.name: item for item in model.graph.input}
    assert inputs["x"].type.tensor_type.elem_type == TensorProto.INT8
    inits = {item.name: numpy_helper.to_array(item) for item in model.graph.initializer}
    assert int(inits["p_zo"]) == -1
    assert inits["p_zo"].dtype == np.int8

    per_axis = by_id["peraxis-mul-u8-o13-both-odd"]
    model = build_onnx_model(per_axis)
    for node in model.graph.node:
        if node.op_type in ("DequantizeLinear", "QuantizeLinear"):
            assert node.attribute[0].name == "axis"
            assert node.attribute[0].i == 0
    inits = {item.name: numpy_helper.to_array(item) for item in model.graph.initializer}
    assert inits["p_sx"].tolist() == [0.5, 1.0]
    assert inits["p_zo"].tolist() == [1, 3]
    assert inits["p_so"].dtype == np.float32


def test_feeds_cover_exhaustive_pairs_for_each_family():
    by_id = {cfg.id: cfg for cfg in generate_configs()}

    single = make_feeds(by_id["single-add-u8-o13-tie-odd"])
    assert single["x"].shape == single["y"].shape == (256, 256)
    assert single["x"].dtype == single["y"].dtype == np.uint8
    assert np.array_equal(single["x"][:, 0], np.arange(256, dtype=np.uint8))
    assert np.array_equal(single["y"][0, :], np.arange(256, dtype=np.uint8))
    assert int(single["x"].max()) == int(single["y"].max()) == 255

    signed = make_feeds(by_id["int8-add-i8-o13-odd-neg"])
    assert signed["x"].dtype == np.int8
    assert int(signed["x"].min()) == int(signed["y"].min()) == -128
    assert int(signed["x"].max()) == int(signed["y"].max()) == 127

    broadcast = make_feeds(by_id["broadcast-add-u8-o13-tie-odd"])
    assert broadcast["x"].shape == (256, 256)
    assert broadcast["y"].shape == (1, 256)
    assert np.array_equal(broadcast["y"][0], np.arange(256, dtype=np.uint8))

    per_axis = make_feeds(by_id["peraxis-mul-u8-o13-both-odd"])
    assert per_axis["x"].shape == per_axis["y"].shape == (2, 256, 256)
    assert np.array_equal(per_axis["x"][0], per_axis["x"][1])
    assert np.array_equal(per_axis["y"][0], per_axis["y"][1])


def test_onnx_reference_evaluator_agrees_with_exact_spec_on_opset21():
    by_id = {cfg.id: cfg for cfg in generate_configs()}
    for case_id in ("single-mul-u8-o21-tie-odd", "chain-addmul-u8-o21-both-odd"):
        config = by_id[case_id]
        model = build_onnx_model(config)
        feeds = make_feeds(config)
        result = ReferenceEvaluator(model).run(None, feeds)[0].reshape(-1)
        expected = exact_reference_map(config, alt=False).reshape(-1)
        assert np.array_equal(result, expected), case_id
