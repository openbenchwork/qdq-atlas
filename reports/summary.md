# QDQ Atlas CPU quantization disagreement maps

Generated: 2026-12-27T08:18:18.923813+00:00  
Runtimes: ONNX Runtime 1.32.0, OpenVINO 2026.5.1, ONNX 1.24.0, NumPy 2.5.5  
CPU: Intel(R) Core(TM) Ultra 5 235T  
Configurations: 160; pair cells per runtime: 11,534,336; stored map arrays: 1,120

## Success criteria

| Criterion | Result |
|---|---|
| Published configuration maps >= 100 | **160** (True) |
| Exhaustive pair domain (65,536 ordered pairs per channel) | True |
| ONNX Runtime unfused (`ORT_ENABLE_BASIC`) matches exact rational reference on all configs | True |
| Runtime maps not explained by a known/hypothesis formula | 0 |
| Engine / runtime errors | 0 |
| Clean controls (all runtimes equal reference) | 64 |
| Known ONNX Runtime QLinearAdd tie-rounding configs (#34867/#32132) | 48 |
| Known OpenVINO QuantizeLinear tie-rounding configs (#38755) | 96 |
| Candidate undocumented QLinearMul rounding configs | 36 |
| Per-axis runtime disagreement configs (ORT exact, OpenVINO shifted) | 12 |
| **Overall success** | **True** |

## Configuration families

| Family | Configs | Classification counts |
|---|---:|---|
| broadcast | 16 | {"clean": 8, "ort_and_openvino_rounding": 8} |
| chain | 32 | {"clean": 8, "ort_and_openvino_rounding": 24} |
| int8 | 24 | {"clean": 8, "ort_and_openvino_rounding": 16} |
| per_axis | 16 | {"clean": 4, "openvino_only_rounding": 12} |
| single | 72 | {"clean": 36, "ort_and_openvino_rounding": 36} |

## Runtime difference totals

| Runtime | Configs with differences | Total differing cells | Max differing cells in one config |
|---|---:|---:|---:|
| `ort_disable_all` | 0 | 0 | 0 |
| `ort_enable_basic` | 0 | 0 | 0 |
| `ort_enable_extended` | 84 | 1,128,299 | 36,576 |
| `ort_enable_all` | 84 | 1,128,299 | 36,576 |
| `openvino_cpu` | 96 | 1,329,931 | 49,659 |

## Configuration classifications

| Classification | Configs |
|---|---:|
| clean | 64 |
| openvino_only_rounding | 12 |
| ort_and_openvino_rounding | 84 |

## Targeted witnesses

| Config | Classification | Prior art / label | Witness runtime | (x, y) | Reference | ORT basic | ORT all | OpenVINO CPU |
|---|---|---|---|---|---:|---:|---:|---:|
| `single-mul-u8-o13-tie-odd` | ort_and_openvino_rounding | openvino#38755, candidate:qlinear_mul_rounding | ort_enable_all | (1, 1) | 1 | 1 | 2 | 2 |
| `single-add-u8-o13-tie-odd` | ort_and_openvino_rounding | openvino#38755, onnxruntime#34867, onnxruntime#32132 | ort_enable_all | (0, 1) | 1 | 1 | 2 | 2 |
| `single-mul-u8-o13-clean-even` | clean | — | — | (?, ?) | — | — | — | — |
| `peraxis-mul-u8-o13-both-odd` | openvino_only_rounding | openvino#38755 | openvino_cpu | ch0 (0, 0) | 1 | 1 | 1 | 2 |
| `chain-addmul-u8-o13-both-odd` | ort_and_openvino_rounding | openvino#38755, onnxruntime#34867, onnxruntime#32132 | ort_enable_all | (0, 1) | 1 | 1 | 2 | 2 |
| `int8-mul-i8-o13-odd-pos` | ort_and_openvino_rounding | openvino#38755, candidate:qlinear_mul_rounding | ort_enable_all | (-127, -1) | 65 | 65 | 64 | 64 |
| `broadcast-add-u8-o13-tie-odd` | ort_and_openvino_rounding | openvino#38755, onnxruntime#34867, onnxruntime#32132 | ort_enable_all | (0, 1) | 1 | 1 | 2 | 2 |

## Map files

- `config-maps.json`: full per-configuration metadata, reference/hypothesis hashes, per-runtime diff counts, matched hypotheses, witnesses, and criteria (160 configs).
- `maps.npz`: compressed exact output maps. Keys are `reference/<id>`, `alt/<id>`, `ort_disable_all/<id>`, `ort_enable_basic/<id>`, `ort_enable_extended/<id>`, `ort_enable_all/<id>`, and `openvino_cpu/<id>`. Non-per-axis maps are flat arrays of 65,536 values in canonical pair order; per-axis maps have shape `(channels, 65536)`.
- `summary.csv`: one row per configuration with diff counts and witness values.
