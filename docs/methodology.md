# Methodology

## Question and oracle

QDQ Atlas asks: **for tiny weight-free ONNX dequantize–quantize (QDQ)
operator chains, where do ONNX Runtime CPU and OpenVINO CPU disagree with an
exact rational reference over the complete 8-bit input domain, and how do
those disagreements change with quantization parameters, dtypes, opsets and
graph optimization settings?**

The oracle is:

1. an exact integer/dyadic rational reference implementing the ONNX
   `DequantizeLinear`/`QuantizeLinear` formulas with round-to-nearest,
   ties-to-even;
2. real **ONNX Runtime 1.32.0** CPU sessions at four graph-optimization levels;
3. real **OpenVINO 2026.5.1** CPU plugin compilation.

No trained weights, embedding models, GPUs, paid APIs, or network calls at
run time are involved. Host snapshot: Python 3.12.13, ONNX 1.24.0, NumPy 2.5.5,
CPU Intel Core Ultra 5 235T (x86-64), Ubuntu.

## Input domain and canonical pair order

For each non-per-axis configuration the inputs are two tensors `x`, `y` of
shape `[256, 256]` with:

- `uint8`: values `0..255`; `x[i, j] = i`, `y[i, j] = j`;
- `int8`: values `-128..127`; `x[i, j] = i - 128`, `y[i, j] = j - 128`.

Flattening in C order covers every ordered pair exactly once: 65,536 pairs per
channel. Canonical pair index:

- `uint8`: `idx = x * 256 + y`;
- `int8`: `idx = (x + 128) * 256 + (y + 128)`.

For `broadcast` configs `x` keeps shape `[256, 256]` and `y` has shape
`[1, 256]` holding the column values; the output is still `[256, 256]` and maps
to the same canonical pair index. For `per_axis` configs the tensors have shape
`[2, 256, 256]` (two channels along `axis=0`) and each channel independently
covers all 65,536 pairs; stored maps have shape `(2, 65536)` in channel-major
order (total 131,072 cells for those configs).

## Exact reference arithmetic

All config scales are exact powers of two, stored as float32 values that are
exact (e.g. `0.25`, `0.5`, `1.0`, `2.0`, `4.0`). Let `s = 2**e` for integer
exponent `e`. For inputs `x, y` and zero points `zx, zy`, dequantized values
are exact dyadic rationals:

```
x_f = (x - zx) * 2**ex
y_f = (y - zy) * 2**ey
```

Add and Mul values are represented exactly as `numerator * 2**exponent`:

- `Add`: align to the smaller exponent and add integer numerators;
- `Mul`: multiply integer numerators and add exponents.

QuantizeLinear's specified formula is:

```
y = saturate(round_to_even(x_f / scale) + zx)
```

(ONNX `QuantizeLinear` documentation; `x_f / scale` rounding is nearest-even).
For saturation, `uint8` clamps to `[0, 255]`, `int8` to `[-128, 127]`.

`round_div_pow2(numerator, exponent)` rounds `numerator * 2**exponent` exactly:
if `exponent >= 0` it shifts left (integer); otherwise it divides the
magnitude by `2**(-exponent)` with remainder comparison and increments only
when the remainder exceeds half, or equals half and the quotient is odd —
round-half-to-even for positive and negative values. No floating point is
used in the reference map.

### Alternative hypothesis (`alt`)

The reference implementation also computes a second map with the zero point
**inside** the rounding at every quantize stage:

```
y_alt = saturate(round_to_even(x_f / scale + zero_point))
```

For chains, `alt` applies this at both the intermediate and final quantize
stages. `hypothesis_maps()` additionally constructs stage-1-only and
stage-2-only maps when they are distinct, to identify which stage an engine
matches. Runtime maps in this snapshot always match either `spec` or `alt`
(no unexplained maps).

### Two-stage chains

Chain configs define two quantize/dequantize stages:

```
QF = DQ(qmid, si, zi)
qmid = Q(op1(xf, yf), si, zi)
out  = Q(op2(QF, yf), so, zo)
```

The second operand `yf` is the original dequantized `y` (the QDQ graph feeds
the same `y` DQ output to both ops). The exact reference computes `qmid`
exactly (spec or alt at stage 1), dequantizes `(qmid - zi) * si`, applies
`op2` with `yf`, then quantizes to the output. A 1-LSB difference at `qmid`
can be amplified by `op2` (up to 21 LSB observed in output differences), but
the runtime map matches the two-stage `alt` map cell-for-cell.

## Graph configurations

`generate_configs()` returns 160 deterministic configurations in five families:

| Family | Configs | Ops/opset | Shapes / parameters |
|---|---:|---|---|
| `single` | 72 | Add, Mul × opsets 13, 19, 21 × 12 parameter cases | `u8[256,256]`, per-tensor |
| `broadcast` | 16 | Add, Mul × opsets 13, 21 × 4 cases | `x: u8[256,256]`, `y: u8[1,256]`, per-tensor |
| `int8` | 24 | Add, Mul × opsets 13, 21 × 6 cases | `i8[256,256]`, signed zero points |
| `chain` | 32 | AddAdd, AddMul, MulAdd, MulMul × opsets 13, 21 × 4 cases | `u8[256,256]`, intermediate and final Q/DQ |
| `per_axis` | 16 | Add, Mul × opsets 13, 21 × 4 cases | `u8[2,256,256]`, `axis=0`, 2 channel params |

Scale/zp cases deliberately cover:

- **Clean controls** (64 total): even output zero points where the `alt`
  formula is identical at ties, or odd zero points with scale ratios that
  yield integer values and no rounding ties.
- **Odd output zero points with exact half-step ties**: `zo` in `{1, 3, 5, 7,
  127, 129, 255, -1, -3, -127}` etc., powers-of-two input/output scale ratios
  such as `sx=sy=1, so=2` or `sx=sy=0.5, so=1`, input zero points including
  nonzero/negative values, boundary saturation, broadcast inputs, int8 signed
  rounding, per-channel scales, and two-stage chains.
- Both `Add` and `Mul` over the same parameter sets expose the operator-specific
  behavior of fused `QLinearAdd` versus `QLinearMul`.

The manifest is in `reports/config-maps.json` (`configs[].config`). Each
config has an id, family, op1/op2, dtype, opset, shape, axis, broadcast flag,
and per-channel parameter dictionaries with scales, scale exponents and zero
points. `tests/test_configs.py` validates counts, ids, ranges and constraints.

## ONNX graph construction

`build_onnx_model(config)` uses `onnx.helper` and `numpy_helper` to build a
static-shape model with opset imports `13`, `19`, or `21` and runs
`onnx.checker.check_model`:

- Inputs `x`, `y` with `UINT8` or `INT8` element type.
- Scale initializers are float32 arrays (scalar for per-tensor; shape `[2]`
  with `axis=0` for per-axis); zero point initializers have the quantized dtype.
- Nodes: `DequantizeLinear` on each input → `Add`/`Mul` → `QuantizeLinear` to
  output `out`; chain configs insert `QuantizeLinear` → `DequantizeLinear`
  using `si`/`zi`, then `op2` with the reused `yf`, then final
  `QuantizeLinear`.
- Per-axis nodes carry `axis=0`.
- `make_feeds()` builds the `[256,256]` (or `[1,256]` broadcast / `[2,256,256]`
  per-axis) input arrays.

## Runtime execution

Pinned packages: `onnxruntime==1.32.0`, `openvino==2026.5.1`, `onnx==1.24.0`,
`numpy==2.5.5` (locked in `uv.lock`).

**ONNX Runtime CPU** (`run_ort`) creates a fresh `InferenceSession` for each
config and level with:

- `intra_op_num_threads = 1`, `inter_op_num_threads = 1`,
  `log_severity_level = 3` (errors only);
- `CPUExecutionProvider` only;
- graph optimization level in:
  - `ort_disable_all` = `ORT_DISABLE_ALL`;
  - `ort_enable_basic` = `ORT_ENABLE_BASIC`;
  - `ort_enable_extended` = `ORT_ENABLE_EXTENDED`;
  - `ort_enable_all` = `ORT_ENABLE_ALL`.

Observed optimized graphs: default/ALL fuses single-op Add/Mul into
`QLinearAdd`/`QLinearMul` and chain stages into two fused ops; per-axis configs
remain unfused (`DequantizeLinear`/`Mul`/`QuantizeLinear`) and therefore match
the exact reference. `ORT_DISABLE_ALL` and `ORT_ENABLE_BASIC` are identical in
output on all 160 configs; `ORT_ENABLE_EXTENDED` and `ORT_ENABLE_ALL` are
identical on all 160 configs.

**OpenVINO CPU** (`run_openvino`) reads the serialized ONNX model with
`Core.read_model(model=bytes)`, compiles for device `"CPU"` with default
compile configuration, and runs once per config. No performance hints,
precision hints, or custom configs are set; the first `Core` instance is reused
across configs. A fresh compiled model is made for every config.

All 5 runtime maps per configuration must return the exact output shape and
dtype of the reference; shape/dtype mismatches are recorded as `engine_error`.
Any runtime exception is recorded per runtime and counted in criteria; no
error is ever treated as a match.

## Classification

For each runtime map:

- `clean`: `diff_count == 0` vs exact `spec` reference;
- `zero_point_inside_rounding`: differs from `spec` and equals the `alt` map
  (all stages alt for chains);
- `alt_stage_rounding`: equals a stage-only alt hypothesis that differs from
  both `spec` and `alt`;
- `unexplained`: differs from `spec` and matches no hypothesis;
- `engine_error`: runtime failed.

Per-configuration classification:

- `clean`: every runtime is clean;
- `ort_and_openvino_rounding`: ORT extended/all differs and OpenVINO differs;
- `ort_only_rounding`: only ORT fused levels differ;
- `openvino_only_rounding`: ORT matches reference, OpenVINO differs
  (all 12 non-clean per-axis configs);
- `ort_unfused_difference` / `unexplained` / `engine_error`: fallback classes
  (none observed).

Prior-art labels attached to each config (`prior_art` in results):

- `openvino#38755` when the OpenVINO map differs and matches the `alt` formula;
- `onnxruntime#34867` + `onnxruntime#32132` when fused ORT differs for configs
  involving `Add`;
- `candidate:qlinear_mul_rounding` when fused ORT differs for configs whose
  ops are only `Mul` (single Mul, broadcast Mul, int8 Mul, `Mul+Mul` chain).

Witnesses: for the first config cell where any runtime differs from `spec`,
the result records the first differing runtime in preference order
(`ort_enable_all`, `openvino_cpu`, `ort_enable_extended`, `ort_enable_basic`,
`ort_disable_all`), input `(x, y)`, per-axis channel if any, canonical pair
index, and values from reference, all runtime levels, OpenVINO, and the `alt`
hypothesis map. A clean config has `witness: null`.

## Success criteria

`evaluate_criteria` in `src/qdq_atlas/atlas.py`:

1. `published_config_maps`: at least 100 configurations (160 present).
2. `exhaustive_domain_pairs`: every config covers `65,536 × channels` cells.
3. `engine_errors == 0`: no runtime exception/shape/dtype failure.
4. `ort_unfused_matches_reference_all_configs`: `ORT_ENABLE_BASIC` diff count
   is 0 on every config (also `ORT_DISABLE_ALL` observed 0).
5. `undefined_formula_maps == 0`: no runtime map is `unexplained`.
6. At least one clean control config.
7. At least one candidate `QLinearMul` config where ORT fused differs, matches
   the `alt` map, and ORT basic matches the exact reference.
8. Known Add/OV discrepancy classes are present (sanity checks for the
   reproduction: `known_ort_qlinearadd_tie_configs >= 1`,
   `known_openvino_quantizelinear_tie_configs >= 1`).

`success` requires all of the above. The output-map export is separate from
criteria: `--no-maps` omits `maps.npz` but still evaluates all configs.

The retroactive release gate in `GATE.md` / `experiments/check_gate.py` checks
the local measurable parts of these criteria plus checked-in evidence integrity
(recomputed exact reference/alt maps, model hashes, map hashes/diffs, and
summary/criteria consistency), writing `reports/gate.json`; external adoption
or maintainer clauses are excluded.

## Published map files

`reports/config-maps.json`:

- top-level `generated_at`, `qdq_atlas_version`, `environment` (Python,
  platform, machine, CPU name, package versions), `settings`, `summary`,
  `criteria`, and `configs` list;
- each config result includes full config metadata, `model_sha256`, `reference`
  and `alt_hypothesis` shapes/dtypes/SHA-256 and formulas, per-runtime entries
  (`shape`, `dtype`, `sha256`, `diff_count`, `max_abs_diff`,
  `matched_hypotheses`, `classification`, `error`), `classification`,
  `prior_art`, `witness`, and `error_count`.

`reports/maps.npz` (compressed NumPy archive, 1,120 arrays):

- key format: `reference/<id>`, `alt/<id>`, `ort_disable_all/<id>`,
  `ort_enable_basic/<id>`, `ort_enable_extended/<id>`,
  `ort_enable_all/<id>`, `openvino_cpu/<id>`;
- non-per-axis arrays: flat `uint8`/`int8` shape `(65536,)` in canonical pair
  order; per-axis arrays: shape `(2, 65536)`.

`reports/summary.csv`: one row per configuration with scales, zero points,
classification, prior-art labels, diff counts for all five runtimes,
ORT-all-vs-OV diff count, and witness values. `reports/summary.md` is the
human-readable version with criteria, family/classification counts, runtime
totals, and targeted witnesses. `reports/findings.md` is narrative analysis.

## Reproducibility and validation

- Checked-in reports were regenerated with
  `uv run python experiments/run_atlas.py --output-dir reports` on 2026-12-27
  and take ~4 s on the host.
- Offline tests (`pytest -q -m "not live"`, 24 tests) cover config
  validation, exact vs `Fraction` reference samples across all families,
  round-half-even edge cases, model structure/feeds, ONNX
  `ReferenceEvaluator` agreement on opset-21 configs, synthetic criteria logic,
  report export, CLI input errors, and gate freshness/tamper/missing
  fail-closed checks.
- Live tests (`pytest -q -m live`, 4 tests) verify the QLinearMul and
  QLinearAdd witnesses, per-axis ORT/OV disagreement, and full-atlas criteria
  success (160 configs).
- CI runs an offline `unit` job (with gate freshness) and a `live` job that
  installs the pinned runtimes, runs live tests, regenerates the atlas into a
  temp directory, and runs the gate on that regenerated atlas.

## Limitations

- Only power-of-two scales: reference arithmetic is exact dyadic; non-power-of-two
  float scales would introduce IEEE-754 rounding questions outside this atlas.
- Tiny weight-free Add/Mul graphs only; no Conv/MatMul/pool/activation,
  quantization-aware training patterns, or real-model graphs. Pooling prior
  art (#34628) is intentionally not included in the 160 configs.
- Single-node CPU only, pinned one version of each runtime, one x86-64 CPU;
  ARM NEON, different versions, compilers, OpenVINO precision hints and graph
  layouts may differ.
- Output maps capture externally observable discrepancies, not every internal
  fusion pass; ORT optimized-graph inspection was used only to explain
  per-axis fusion behavior and QLinearMul/QLinearAdd naming.
- `alt` hypothesis maps explain all observed differences in this snapshot;
  other configurations outside the atlas could have other formulas or failures.
- The QLinearMul candidate is based on a bounded prior-art search and source
  inspection, not maintainer confirmation; no upstream issue or PR was filed.
