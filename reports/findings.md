# QDQ Atlas findings — v0.1.0

Snapshot date: **2026-12-27**  
Host: HP EliteDesk, Ubuntu, Python 3.12.13 (CPU-only)  
Runtimes: **ONNX Runtime 1.32.0**, **OpenVINO 2026.5.1**, ONNX 1.24.0,
NumPy 2.5.5; CPU Intel Core Ultra 5 235T (x86-64)  
No paid APIs, real models, model weights, GPUs, or secrets were used. No
upstream issues or PRs were filed; reports are for human review.

## 1. Verdict against the proposal

| Proposal criterion | Required | Result |
|---|---|---|
| Publish configuration maps | 100 maps | **160 configurations** × 65,536 ordered input pairs per channel = **11,534,336 cells per runtime**; exact maps for reference, alt hypothesis, 4 ONNX Runtime levels and OpenVINO stored in `reports/maps.npz` (1,120 arrays, ~3.0 MB compressed) |
| Weight-free dequantize–Add/Mul–quantize graphs with exactly representable scales | yes | 160 graphs use only powers-of-two scales; `uint8`/`int8`, opsets 13/19/21, single op, broadcast, two-stage chains, per-axis; no trained weights |
| Compare rational reference against ONNX Runtime and OpenVINO CPU | yes | Exact integer/dyadic rational reference (round-to-nearest-even, saturation) versus ORT 1.32.0 at 4 optimization levels and OpenVINO 2026.5.1 CPU; validated against a `Fraction` oracle and ONNX `ReferenceEvaluator` |
| Isolate one previously undocumented reproducible discrepancy | yes | **Candidate:** ONNX Runtime fused `QLinearMul` zero-point rounding with an odd output zero point — 36 atlas configs, minimal witness `(x, y) = (1, 1)`, 735/65,536 differing cells, `ORT_ENABLE_BASIC` matches reference, `ORT_ENABLE_EXTENDED`/`ALL` equals the zero-point-inside-rounding formula. **Not maintainer-confirmed** and same mechanism family as known Add/OpenVINO tie-rounding reports; see §5 and §8 |
| Kill: after 500 configurations, all differences documented/known | kill if no new finding | **Not triggered.** The checked-in atlas has 160 configurations. Exploratory development sweeps over >1,000 further Add/Mul configurations (not all checked in) produced only the same `spec`/`alt` rounding family; the QLinearMul operator-specific gap was the one not found in prior reports |
| Engine / formula honesty | no hidden errors | **0 engine errors**, **0 unexplained formula maps**, **64 clean controls**, `criteria.success = true` |

## 2. Snapshot summary

- **160 configurations** in five families: `single` 72, `broadcast` 16,
  `int8` 24, `chain` 32, `per_axis` 16.
- **64 clean configs** (all four ORT levels and OpenVINO equal exact
  reference); **96 configs with runtime disagreement**.
- **ONNX Runtime unfused** (`ORT_DISABLE_ALL`, `ORT_ENABLE_BASIC`): **0**
  differing cells on all 160 configs (11,534,336 cells per runtime map).
- **ONNX Runtime fused** (`ORT_ENABLE_EXTENDED`, `ORT_ENABLE_ALL` — identical
  outputs): differs on **84 configs**, **1,128,299** cells total, max
  **36,576** differing cells in one config (`chain-addadd-u8-o13-both-odd`),
  max absolute difference **21 LSB** in two-stage chains (max **1 LSB** for
  single-op configs).
- **OpenVINO CPU**: differs on **96 configs**, **1,329,931** cells total, max
  **49,659** differing cells in one config (`peraxis-add-u8-o13-both-odd`),
  max absolute difference **21 LSB** in chains.
- **Every differing runtime cell** matches the zero-point-inside-rounding
  hypothesis `alt` (or a stage-only `alt` hypothesis in chains) exactly; no
  runtime map is unexplained. In other words, for all 160 × 5 runtime maps:
  `runtime_map == exact_spec_map` or `runtime_map == alt_hypothesis_map` (with
  chain alt = alt at both stages).

| Runtime level | Configs with differences | Total differing cells | Max cells/config | Max abs diff |
|---|---:|---:|---:|---:|
| `ort_disable_all` | 0 | 0 | 0 | 0 |
| `ort_enable_basic` | 0 | 0 | 0 | 0 |
| `ort_enable_extended` | 84 | 1,128,299 | 36,576 | 21 |
| `ort_enable_all` | 84 | 1,128,299 | 36,576 | 21 |
| `openvino_cpu` | 96 | 1,329,931 | 49,659 | 21 |

| Classification | Configs | Meaning |
|---|---:|---|
| `clean` | 64 | every runtime equals exact reference |
| `ort_and_openvino_rounding` | 84 | fused ORT and OpenVINO both equal `alt`; unfused ORT equals `spec` |
| `openvino_only_rounding` | 12 | ORT (all levels) equals `spec`; OpenVINO equals `alt` |

Clean controls by family: single 36, broadcast 8, int8 8, chain 8, per-axis 4.

## 3. Exact reference and map semantics

Reference formula per `QuantizeLinear`:

```
y = saturate(round_to_even(x / scale) + zero_point)
```

Alternative hypothesis (`alt`):

```
y_alt = saturate(round_to_even(x / scale + zero_point))
```

All atlas scales are exact powers of two, so dequantized values, Add/Mul
results and divisions by powers of two are exact dyadic rationals. The
reference maps in `reports/maps.npz` were computed with integer/dyadic
arithmetic and exact round-to-nearest-even, then clipping to `[0,255]` or
`[-128,127]`. Unit tests compare the implementation with an independent
`Fraction` oracle on sampled pairs for every family, and with ONNX
`ReferenceEvaluator` for opset-21 single and chain configs. ONNX Runtime
`ORT_DISABLE_ALL`/`ORT_ENABLE_BASIC` agree with the reference on all 160
configs, providing an additional end-to-end check.

Canonical pair order: `uint8` index `x*256 + y`; `int8` index
`(x+128)*256 + (y+128)`. Non-per-axis maps are flat arrays of 65,536 values;
the 16 per-axis configs have shape `(2, 65536)` for two channels along
`axis=0`.

## 4. Known prior-art classes reproduced

### 4.1 ONNX Runtime QLinearAdd tie rounding (48 configs)

Reports:
[onnxruntime#34867](https://github.com/microsoft/onnxruntime/issues/34867)
(open, 2026-12-24: QLinearAdd fusion changes round-to-nearest-even with odd
output zero point) and
[onnxruntime#32132](https://github.com/microsoft/onnxruntime/issues/32132)
(closed 2026-08-17: fused integer-domain ops off by 1+ quantization steps;
maintainers described a float32 expression-rearrangement trade-off and listed
QLinearAdd/QLinearConv/QLinearAveragePool).

Atlas evidence: **48 configs** involving `Add` (18 single, 18 chain, 8 int8,
4 broadcast) have fused ORT (EXTENDED/ALL) differing from exact reference,
while ORT DISABLE/BASIC match reference. Minimal witness
`single-add-u8-o13-tie-odd` (`x,y: u8`, DQ scale 1, zp 0, Add, Q scale 2,
zp 1):

| Input `(x, y)` | Exact reference | ORT basic | ORT all | OpenVINO |
|---|---:|---:|---:|---:|
| `(0, 1)` | 1 | 1 | 2 | 2 |

32,766/65,536 cells differ by 1 LSB. The fused map equals `round((x+y)/2 + 1)`
(the `alt` hypothesis), while the spec rounds `(x+y)/2` first and adds the
zero point afterwards. Chains containing Add can accumulate: for example
`chain-addadd-u8-o13-both-odd` differs on 36,576 cells (exact `alt` map).

### 4.2 OpenVINO QuantizeLinear odd-zero-point tie rounding (96 configs)

Report:
[openvinotoolkit/openvino#38755](https://github.com/openvinotoolkit/openvino/issues/38755)
(open, 2026-10-12) documents that `QuantizeLinear-13` with scale 1 and odd zero
point 1 returns `[0,2,2,4]` instead of `[1,1,3,3]` on exact half-step inputs;
the frontend shifts the zero point into FakeQuantize bounds and rounds
`x + zp` instead of rounding `x/scale` then adding `zp`.

Atlas evidence: **96 configs** (all 36 single non-clean overlap with ORT
Add/Mul, all 24 non-clean chains, all 16 non-clean int8, all 8 non-clean
broadcast, and 12 of 16 per-axis) have OpenVINO maps equal to the `alt`
hypothesis and differing from exact reference. The effect persists on
OpenVINO **2026.5.1** (newer than the issue's 2026.4.1) and appears through
QDQ Add/Mul graphs, two-stage chains, broadcast, int8 and per-axis. Minimal
witnesses are the same half-step odd-zero-point cells as above; e.g.
`single-mul-u8-o13-tie-odd` at `(1,1)` returns 2 vs reference 1; per-axis
`peraxis-add-u8-o13-both-odd` differs on 49,659 cells (max in the atlas).

## 5. Candidate previously undocumented discrepancy: ONNX Runtime QLinearMul zero-point rounding

**Atlas result:** **36 configurations** whose operations are only `Mul` have
`ORT_ENABLE_EXTENDED`/`ORT_ENABLE_ALL` differing from the exact reference while
`ORT_DISABLE_ALL`/`ORT_ENABLE_BASIC` match it, and the fused map matches the
zero-point-inside-rounding `alt` formula exactly. Breakdown: 18 single-Mul
(6 parameter cases × 3 opsets), 8 int8, 4 broadcast, 6 two-stage `Mul+Mul`
(3 cases × 2 opsets). All 36 ids are listed in
`reports/config-maps.json` under
`criteria.candidate_qlinear_mul_rounding_ids`.

### Minimal reproducer (in the atlas)

Configuration `single-mul-u8-o13-tie-odd`:

- `x, y: uint8[256, 256]`; `x[i,j]=i`, `y[i,j]=j`; opset 13.
- `DequantizeLinear(x, scale=1.0, zp=0)`,
  `DequantizeLinear(y, scale=1.0, zp=0)`, `Mul`, then
  `QuantizeLinear(scale=2.0, zp=1)` → `uint8`.
- Reference at `(x, y) = (1, 1)`: dequantized values `1` and `1`, product `1`,
  `1 / 2 = 0.5`. Round half to even: `round_even(0.5) = 0`; add zero point
  `0 + 1 = 1`. **Exact reference = 1.**
- `ORT_DISABLE_ALL` = **1**; `ORT_ENABLE_BASIC` = **1**;
  `ORT_ENABLE_EXTENDED` = **2**; `ORT_ENABLE_ALL` = **2**; OpenVINO CPU = 2.
- Across all 65,536 pairs: **735 cells differ by 1 LSB** between ORT fused and
  ORT unfused/exact reference; the fused map equals
  `saturate(round_even(value / 2 + 1))` exactly. `ORT_ENABLE_EXTENDED` and
  `ORT_ENABLE_ALL` are identical; `ORT_DISABLE_ALL` and `ORT_ENABLE_BASIC` are
  identical and exact.

Other families show the same operator-specific gap, all matching `alt`:

| Config | Diff cells (ORT fused vs ref) | Max abs diff | Witness `(x, y)` → ref / ORT basic / ORT all / OV |
|---|---:|---:|---|
| `single-mul-u8-o13-tie-odd` | 735 | 1 | `(1,1)` → 1 / 1 / 2 / 2 |
| `single-mul-u8-o21-tie-odd` | 735 | 1 | `(1,1)` → 1 / 1 / 2 / 2 |
| `broadcast-mul-u8-o13-tie-odd` | 735 | 1 | `(1,1)` → 1 / 1 / 2 / 2 |
| `int8-mul-i8-o13-odd-pos` | 1,296 | 1 | `(-127,-1)` → 65 / 65 / 64 / 64 |
| `chain-mulmul-u8-o13-both-odd` | 183 | 21 | `(1,1)` → 1 / 1 / 2 / 2 |
| `peraxis-mul-u8-o13-both-odd` | 0 (ORT skips fusion); OV 2,432 | ORT 0, OV 1 | ch0 `(0,0)` → 1 / 1 / 1 / 2 |

### Why it looks operator-specific

- In `onnxruntime/core/mlas/lib/qlmul.cpp` at v1.32.0, the file header states
  the ONNX formula:
  `Output = Saturate(RoundToEven(Input / Scale) + ZeroPoint)`.
  The x86 SSE2 path, however, computes zero point **inside** the rounding:
  `_mm_cvtps_epi32(_mm_add_ps(_mm_mul_ps(..., VectorScaleRatio), VectorZeroPointC))`
  (and NEON does the same add before `vcvtnq_s32_f32`). With exact powers-of-two
  ratios, this is algebraically
  `round_even(value / scale + zp)` rather than `round_even(value / scale) + zp`.
  That predicts the exact `alt` maps we observe.
- `onnxruntime#34867` (open) reports this rounding-order problem specifically
  for `QLinearAdd`. `onnxruntime#32132` (closed) lists
  `QLinearAdd`/`QLinearConv`/`QLinearAveragePool`; its maintainer discussion
  calls the fused-path float32 expression rearrangement an inherent trade-off
  and does not mention `QLinearMul`. `QLinearMul` uses a distinct MLAS kernel
  (`MlasQLinearMul` in `qlmul.cpp`) and is absent from those reports.
- OpenVINO also returns the `alt` value on these Mul configs, but that is the
  already documented `QuantizeLinear` frontend rounding-order issue (#38755);
  the ORT-specific mismatch is between ORT fused and ORT unfused/exact
  reference on the same graph.

### Prior-art search and honesty

Bounded searches on 2026-12-27 (GitHub issues/PRs and web) for
`QLinearMul`, `MlasQLinearMul`, `QLinearMul rounding`, `QLinearMul zero point`,
and `QLinearMul fusion` found:

- no report of this x86 `QLinearMul` zero-point rounding-order discrepancy;
- `onnxruntime#33788` (open: `QLinearAdd`/`QLinearMul` with float16 scales →
  INVALID_GRAPH), `#33436` (closed: scalar-only `QLinearAdd` from rank-one
  params), `#33335` (closed: QDQ Add/Mul fusion rejects per-axis graphs);
- `onnxruntime#32754` (open PR: ARM64 NEON `QLinearMul` scale-ratio overflow /
  underflow) — a different numerical mechanism, not our exact-power-of-two
  zero-point case;
- `onnxruntime#34867` and `#32132` for QLinearAdd/QLinearConv/QLinearAveragePool
  as above; `openvino#38755` for OpenVINO's own tie rounding.

**Honest characterization:** this is a reproducible, operator-specific
manifestation of the known zero-point-inside-rounding bug class. It was not
covered by the public reports found, but maintainers may consider it the same
root cause as #34867/#32132 rather than a separate bug. It is **not
maintainer-confirmed**; no upstream issue or PR was filed. The practical
observation is that default ORT graph optimizations (`ORT_ENABLE_EXTENDED` /
`ORT_ENABLE_ALL`, including the default `ORT_ENABLE_ALL`) can change quantized
Mul outputs by 1 LSB per fused stage (up to 21 LSB after a two-stage chain with
a large multiplier), while `ORT_DISABLE_ALL`/`ORT_ENABLE_BASIC` match the exact
reference on every tested configuration.

## 6. Per-axis runtime disagreement

All 16 per-axis configs (`u8[2,256,256]`, `axis=0`, per-channel scales/zps)
behave as follows:

- **ORT all levels = exact reference** on all 16 configs (0 diff cells). The
  optimized ORT graph for per-axis Add/Mul stays unfused
  (`DequantizeLinear` → `DequantizeLinear` → `Add`/`Mul` → `QuantizeLinear`),
  so the fused zero-point rounding path is never entered.
- **OpenVINO** differs on 12 configs (all except the 4 clean both-even cases),
  matching `alt`; e.g., `peraxis-add-u8-o13-both-odd` has 49,659 differing
  cells (max in atlas), `peraxis-mul-u8-o13-both-odd` has 2,432.

This yields **12 runtime-runtime disagreement configurations** where ORT is
exact and OpenVINO is shifted — useful as minimal repros that isolate the
OpenVINO behavior without ORT fusion noise.

## 7. Two-stage chains and amplification

32 chain configs (`AddAdd`, `AddMul`, `MulAdd`, `MulMul` × opsets 13/21 × 4
parameter cases): 8 `both-even` configs are clean, 24 are
`ort_and_openvino_rounding`; every one of the 24 matches the **two-stage alt**
map exactly (zero unexplained cells). A 1-LSB tie shift at the intermediate
quantize can be multiplied by a later operand, producing per-cell output
differences up to 21 LSB while the differing-cell count is often small (e.g.,
`chain-mulmul-u8-o13-both-odd`: 183 differing cells, max 21 LSB;
`chain-addmul-u8-o13-both-odd`: 702 cells, max 21 LSB). This is a data point
for how a per-op rounding difference can compound in multi-layer QDQ graphs,
and validates that the hypothesis/classification covers both stages.

## 8. Evidence files

- [`config-maps.json`](config-maps.json) — full per-config results, parameters,
  hashes, per-runtime diff counts/classifications, witnesses, prior-art labels,
  environment, summary and criteria (160 configs).
- [`maps.npz`](maps.npz) — compressed exact maps for reference, alt
  hypothesis, four ORT optimization levels and OpenVINO for every config
  (1,120 arrays; ~3.0 MB).
- [`summary.csv`](summary.csv) — one row per config with scales, zero points,
  classifications, prior-art labels, diff counts and witness values.
- [`summary.md`](summary.md) — criteria, family/classification tables, runtime
  totals and targeted witnesses.
- [`docs/methodology.md`](../docs/methodology.md) — protocol, graph builder,
  exact reference arithmetic, classification, criteria, limitations.
- Tests: `tests/test_configs.py`, `test_reference.py`, `test_model.py`,
  `test_atlas_reporting.py`, `test_cli.py` (18 offline) and `test_live.py`
  (4 live runtime tests).

## 9. Limitations

- Scales are powers of two only; non-dyadic or inexact float scales are out of
  scope. The reference is exact for this domain.
- Tiny weight-free Add/Mul graphs only: no Conv, MatMul, pooling, activations,
  real-model graphs, multi-thread schedules, layout-optimized runtime variants,
  GPU/NPU, or other runtime versions. The OpenVINO `AveragePool` fusion bug
  (#34628) is known prior art but outside this Add/Mul atlas.
- Single CPU model and single pinned version of each runtime; ARM NEON or
  other builds may behave differently. OpenVINO is compiled with default CPU
  configuration only.
- Results describe externally observable maps; they do not claim exhaustive
  root-cause analysis for every runtime fusion. The QLinearMul diagnosis is
  supported by source inspection and exact formula matching, not a patched
  runtime build or maintainer response.
- The proposal's 500-configuration kill test is not fully reported; 160
  configurations are formally published here, with exploratory sweeps beyond
  that. The QLinearMul candidate needs maintainer triage; it may be folded
  into the known fused-rounding class.
- No upstream issues or PRs were filed; all reports are for human review.

## 10. Reproduce

```bash
uv sync --extra dev --extra runtimes
uv run ruff check .
uv run pytest -q -m "not live"
uv run pytest -q -m live
uv run python experiments/run_atlas.py --output-dir reports

# Single map / witness inspection
uv run qdq-atlas map --config single-mul-u8-o13-tie-odd
uv run qdq-atlas map --config single-add-u8-o13-tie-odd --json-out /tmp/add.json
uv run qdq-atlas map --config peraxis-mul-u8-o13-both-odd --npz-out /tmp/map.npz
```
