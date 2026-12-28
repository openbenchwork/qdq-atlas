# qdq-atlas

[![CI](https://github.com/openbenchwork/qdq-atlas/actions/workflows/ci.yml/badge.svg)](https://github.com/openbenchwork/qdq-atlas/actions/workflows/ci.yml)

**Exact CPU quantization disagreement maps for weight-free QDQ Add/Mul graphs.**

QDQ Atlas builds tiny ONNX dequantize–Add/Mul–quantize graphs with
exactly-representable power-of-two scales, runs every ordered input pair
through an exact integer/rational round-to-nearest-even reference and real
CPU runtimes (ONNX Runtime at four optimization levels, OpenVINO CPU), and
publishes the complete input-domain maps and every differing cell.

No model weights, GPUs, paid APIs, or secrets are involved: inputs are
synthetic 8-bit values, each graph has 65,536 ordered input pairs per channel,
and the entire 160-configuration atlas regenerates in about four seconds.

## Snapshot — 2026-12-27

Runtimes: **ONNX Runtime 1.32.0**, **OpenVINO 2026.5.1**, ONNX 1.24.0,
NumPy 2.5.5, Python 3.12.13, CPU Intel Core Ultra 5 235T (x86-64).

| Metric | Result |
|---|---:|
| Configuration maps published | **160** (target ≥ 100) |
| Input pairs per channel | **65,536** (all ordered pairs) |
| Output cells per runtime map | **11,534,336** |
| Stored exact map arrays (reference, alt, 4 ORT levels, OpenVINO) | **1,120** (`maps.npz`, ~3.0 MB compressed) |
| ONNX Runtime unfused (`ORT_DISABLE_ALL`, `ORT_ENABLE_BASIC`) vs exact reference | **0 differences on all 160 configs** |
| ONNX Runtime fused (`ORT_ENABLE_EXTENDED`, `ORT_ENABLE_ALL`) | differs on **84 configs**, 1,128,299 cells, max 36,576 cells/config |
| OpenVINO CPU | differs on **96 configs**, 1,329,931 cells, max 49,659 cells/config |
| Clean configs (all runtimes equal exact reference) | **64** |
| Runtime maps unexplained by exact reference or alternative formula | **0** |
| Engine / runtime errors | **0** |

### Local gate

Retroactive gate under [`GATE.md`](GATE.md) (2026-12-28): external adoption,
maintainer-acceptance, and "already documented in public reports" clauses are
removed; local thresholds are unchanged. `experiments/check_gate.py` recomputes
all observations from checked-in evidence/configs and writes
[`reports/gate.json`](reports/gate.json). Current result: **`gate_passed = true`**
(6/6 success criteria, 2/2 kill criteria not triggered, 0 evidence mismatches,
0 engine errors). The QLinearMul finding remains a **candidate**, explicitly
not maintainer-confirmed. The 500-config kill threshold is evaluated only on
checked-in evidence (160 configurations), so exploratory non-checked-in sweeps
do not count toward it.

Config families: `single` 72, `broadcast` 16, `int8` 24, two-stage `chain` 32,
`per_axis` 16. Dtypes: `uint8` (0..255) and `int8` (−128..127). Opsets: 13,
19, 21. All scales are exact powers of two, so the reference map is computed
with exact integer/dyadic arithmetic (round half to even, then saturate),
never floating-point approximation.

### What the maps show

- **Two formula hypotheses explain every runtime difference.**
  - **Spec (`reference`)**: `saturate(round_to_even(x / scale) + zero_point)`.
  - **Alternative (`alt`)**: `saturate(round_to_even(x / scale + zero_point))`,
    i.e., the zero point folded inside the rounding.
  - `ORT_DISABLE_ALL` and `ORT_ENABLE_BASIC` match `spec` on **160/160**
    configs. `ORT_ENABLE_EXTENDED`/`ORT_ENABLE_ALL` (QDQ fusion) and OpenVINO
    maps that differ from `spec` match `alt` exactly — 0 unexplained maps.
- **Known prior-art classes reproduced:**
  - **ONNX Runtime `QLinearAdd` tie rounding** — 48 configs; reproduces
    [onnxruntime#34867](https://github.com/microsoft/onnxruntime/issues/34867)
    (open) and the fused-op rounding class in
    [onnxruntime#32132](https://github.com/microsoft/onnxruntime/issues/32132)
    (closed). Witness `single-add-u8-o13-tie-odd`: `(x, y) = (0, 1)` →
    reference `1`, ORT basic `1`, ORT all `2`, OpenVINO `2`; 32,766/65,536
    cells differ.
  - **OpenVINO `QuantizeLinear` odd-zero-point tie rounding** — 96 configs;
    reproduces
    [openvino#38755](https://github.com/openvinotoolkit/openvino/issues/38755)
    (open) on the newer 2026.5.1 build, and extends the observed effect to
    QDQ Add/Mul, chains, broadcast, int8, and per-axis maps.
- **Candidate previously undocumented discrepancy in bounded search:
  ONNX Runtime fused `QLinearMul` zero-point rounding** — **36 configs**:
  - Minimal repro: `single-mul-u8-o13-tie-odd` (`x, y: uint8[256, 256]`,
    DQ scale `1`, zp `0`, `Mul`, Q scale `2`, zp `1`).
  - At `(x, y) = (1, 1)`: value `1`, `/2 = 0.5`; spec `round_even(0.5) + 1 = 1`;
    `ORT_ENABLE_BASIC` returns **1**; `ORT_ENABLE_EXTENDED`/`ORT_ENABLE_ALL`
    return **2**; **735/65,536** cells differ by 1 LSB. The fused map matches
    the `alt` formula exactly, and `ORT_ENABLE_BASIC`/`ORT_DISABLE_ALL` match
    the exact reference.
  - The same missing-fusion-boundary behavior appears in 18 single-Mul, 8 int8,
    4 broadcast, and 6 two-stage `Mul+Mul` configs across opsets 13, 19 and 21.
  - The `qlmul.cpp` header in ONNX Runtime states the spec formula
    `Saturate(RoundToEven(Input / Scale) + ZeroPoint)` but its x86 SSE2 path
    adds `VectorZeroPointC` before `_mm_cvtps_epi32` rounding.
  - A bounded GitHub/web search on 2026-12-27 found `QLinearAdd` tie-rounding
    reports (#34867, #32132) and an ARM64 `QLinearMul` scale-ratio overflow PR
    (#32754), but no report of this x86 QLinearMul zero-point rounding case.
    It is the same root-cause family as the known fused-op tie reports and is
    **not maintainer-confirmed**; no upstream issue or PR was filed.
- **Per-axis runtime disagreement** — 12 configs: ORT's optimized per-axis
  graph stays unfused and matches the exact reference (0 differences on all
  16 per-axis configs), while OpenVINO matches `alt` on 12 of them. Example
  `peraxis-mul-u8-o13-both-odd`: ORT all `0` diffs, OpenVINO `2,432` diffs;
  witness channel 0 `(0, 0)` → reference `1`, ORT `1`, OpenVINO `2`.
- **Two-stage chains amplify an intermediate tie shift** — all 24
  non-clean chain configs exactly match the two-stage `alt` hypothesis, with
  per-cell differences up to 21 LSB when a 1-LSB intermediate shift is
  multiplied by a large operand. No unexplained chain behavior occurred.
- **64 clean controls** (even output zero point or no rounding ties) are
  identical across the reference, all four ORT levels and OpenVINO.

## Quick start

Requires Python 3.12+, [`uv`](https://docs.astral.sh/uv/), CPU only.

```bash
uv sync --extra dev --extra runtimes
uv run ruff check .
uv run pytest -q -m "not live"       # 24 offline tests (no runtimes needed)
uv run pytest -q -m live             # 4 live runtime tests

# Recompute/freshness-check the local gate from checked-in evidence
uv run python experiments/check_gate.py --output reports/gate.json
uv run python experiments/check_gate.py --check

# Regenerate the checked-in 160-configuration atlas (~4 seconds)
uv run python experiments/run_atlas.py --output-dir reports

# Inspect configurations and run one map
uv run qdq-atlas list
uv run qdq-atlas map --config single-mul-u8-o13-tie-odd
uv run qdq-atlas map --config single-mul-u8-o13-tie-odd --npz-out /tmp/map.npz
uv run qdq-atlas run --output-dir /tmp/qdq-reports
```

`qdq-atlas run` and `experiments/run_atlas.py` exit 0 only when all success
criteria hold (including ≥100 maps, 0 engine errors, 0 unexplained formula
maps, and at least one candidate QLinearMul map). `--no-maps` skips the
compressed `.npz` export; `--family`/`--config` restrict a run.

### Python API

```python
from qdq_atlas.atlas import run_config
from qdq_atlas.configs import generate_configs
from qdq_atlas.reference import exact_reference_map

cfg = next(c for c in generate_configs() if c.id == "single-mul-u8-o13-tie-odd")
result, maps = run_config(cfg)
print(result["classification"])     # ort_and_openvino_rounding
print(result["witness"])            # x=1, y=1, reference=1, ORT all=2, OV=2
print(exact_reference_map(cfg)[257])  # 1 at pair index (1,1)
```

## How the atlas works

1. **Graphs** (`src/qdq_atlas/configs.py`, `model.py`): weight-free ONNX graphs
   with static shapes — `x, y → DQ → Add/Mul → Q`, broadcast (`y` shape
   `[1, 256]`), two-stage chains (`DQ → op1 → Q → DQ → op2 → Q`), signed int8,
   and per-axis quantization (`axis=0`, two channels). Scales are powers of
   two only; zero points exercise even/odd values and boundaries.
2. **Exact reference** (`reference.py`): integer/dyadic arithmetic for every
   dequantize, Add/Mul, quantize, and saturation, using round-to-nearest,
   ties-to-even. No floating-point approximation is used in the reference.
   The `alt` hypothesis applies zero-point-inside-rounding at every quantize
   stage. Cross-checked against a `Fraction` oracle in unit tests and ONNX's
   `ReferenceEvaluator` for opset 21.
3. **Runtimes** (`engines.py`): ONNX Runtime CPU at `ORT_DISABLE_ALL`,
   `ORT_ENABLE_BASIC`, `ORT_ENABLE_EXTENDED`, `ORT_ENABLE_ALL` (single-threaded
   sessions), and OpenVINO CPU default `compile_model` — pinned versions.
4. **Exhaustive evaluation** (`atlas.py`): each configuration receives
   `x[i, j] = i`, `y[i, j] = j` (all 65,536 ordered pairs per channel), and is
   run through both inputs at once. Maps are flattened in canonical pair order:
   `uint8` index `x * 256 + y`; `int8` index `(x + 128) * 256 + (y + 128)`.
   Per-axis maps have shape `(channels, 65536)`. Every runtime map is compared
   against the exact reference and the alternative hypotheses; the first
   differing cell becomes a witness.
5. **Evidence** (`reports/`):
   - `maps.npz` — exact output maps keyed
     `reference/<id>`, `alt/<id>`, `ort_disable_all/<id>`,
     `ort_enable_basic/<id>`, `ort_enable_extended/<id>`,
     `ort_enable_all/<id>`, `openvino_cpu/<id>` (1,120 arrays, ~3 MB compressed).
   - `config-maps.json` — per-config metadata, scales/zero points, model and
     map SHA-256 hashes, diff counts, matched hypotheses, witnesses, prior-art
     labels, environment, summary and criteria.
   - `summary.csv` — one row per configuration with diff counts and witnesses.
   - `summary.md` — criteria, family/classification tables, targeted witnesses.
   - `findings.md` — narrative report, prior art, honesty and limitations.
   - `gate.json` — local retroactive gate recomputed from the checked-in
     evidence rows/configs with file/map evidence hashes.

Methodology details: [`docs/methodology.md`](docs/methodology.md).

## Proposal criteria and honesty

| Proposal criterion | Result |
|---|---|
| Publish 100 configuration maps | **160** built-in configurations × 65,536 pairs/channel, exact maps checked in |
| Isolate one previously undocumented reproducible discrepancy | **Candidate:** ORT fused `QLinearMul` zero-point rounding (36 configs, minimal witness above). Same root-cause class as known tie-rounding reports, but `QLinearMul` was not covered by the reports found in the bounded search; **not maintainer-confirmed** |
| Kill criterion: after 500 configurations all differences documented/known | **Not triggered as written.** 160 configurations are formally reported; exploratory development sweeps over >1,000 additional Add/Mul configurations produced only the same zero-point-inside-rounding family, leaving the QLinearMul op-specific gap as the one undocumented candidate |
| Weight-free tiny graphs + exact rational reference + ORT/OpenVINO CPU | yes: powers-of-two scales, exact integer/dyadic reference, pinned CPU runtimes, no weights/models/GPU/paid APIs |

No upstream issues or PRs were filed. Reports are for human review.
The `QLinearMul` finding should be triaged as an operator-specific instance of
the known fused-rounding class unless maintainers confirm it separately.
Local gate criteria and recomputed results are in [`GATE.md`](GATE.md) and
[`reports/gate.json`](reports/gate.json).

## Prior art

- [DiTOX](https://github.com/luludak/DiTOX) differentially tests optimizer
  passes with real models; QDQ Atlas instead exhausts tiny weight-free input
  domains and publishes exact maps/reference arithmetic.
- [OpenVINO #38755](https://github.com/openvinotoolkit/openvino/issues/38755)
  (open, 2026-10-12) already reports `QuantizeLinear-13` shifting tie rounding
  with odd zero points. Our OpenVINO differences reproduce that class on
  2026.5.1 and show it across QDQ chains, broadcast, int8 and per-axis configs.
- [ONNX Runtime #34867](https://github.com/microsoft/onnxruntime/issues/34867)
  (open, 2026-12-24) reports `QLinearAdd` fusion changing round-to-nearest-even
  with an odd output zero point. Our 48 Add-involving configurations reproduce
  this class.
- [ONNX Runtime #32132](https://github.com/microsoft/onnxruntime/issues/32132)
  (closed, 2026-08-17) covers fused integer-domain rounding differences for
  `QLinearAdd`/`QLinearConv`/`QLinearAveragePool` and was closed as an inherent
  float32 precision trade-off; `QLinearMul` is not listed there.
- [ONNX Runtime #34628](https://github.com/microsoft/onnxruntime/issues/34628)
  (open, 2026-12-16) is a different QDQ `AveragePool` fusion bug; AveragePool
  is outside this atlas's Add/Mul scope.
- [ONNX Runtime #32754](https://github.com/microsoft/onnxruntime/pull/32754)
  is an ARM64 NEON `QLinearMul` scale-ratio overflow/underflow PR — a different
  mechanism from the exact-power-of-two zero-point rounding case here.
- [ONNX QuantizeLinear](https://onnx.ai/onnx/operators/onnx__QuantizeLinear.html)
  and the ONNX reference evaluator define/verify the rounding formula; ONNX
  Runtime `qlmul.cpp` states the same formula in its header comment.

## Scope and limitations

- Scales are restricted to exact powers of two so every dequantized value,
  sum and product is exact in binary arithmetic; other float scales (including
  non-dyadic or inexact float32 scales) are intentionally out of scope and
  could introduce IEEE-754 rounding differences that are not formula errors.
- Graphs are weight-free Add/Mul only (single, broadcast, two-stage, int8,
  per-axis) with small static shapes; no Conv, MatMul, pooling, activations,
  multi-thread execution modes, graph-level layout transformations, or
  non-CPU execution providers.
- One snapshot of pinned CPU runtimes and one CPU model; other runtime builds,
  architectures (e.g., ARM NEON), versions, or OpenVINO compile hints may
  behave differently.
- "OpenVINO" differences here are the QDQ/QuantizeLinear rounding behavior on
  CPU default compilation; no other OpenVINO optimizations or plugins were
  tested.
- The candidate `QLinearMul` gap is based on a bounded prior-art search and
  source-level inspection, not maintainer confirmation; it shares a mechanism
  with documented `QLinearAdd`/OpenVINO tie-rounding reports and is reported
  for human review only.

## Repository layout

```text
GATE.md           retroactive local gate criteria (external clauses removed)
src/qdq_atlas/
  configs.py      160 configurations, params validation, manifest
  reference.py    exact dyadic/rational reference + alt/spec hypotheses
  model.py        weight-free ONNX QDQ Add/Mul model builders
  engines.py      ONNX Runtime 1.32.0 and OpenVINO 2026.5.1 CPU adapters
  atlas.py        exhaustive evaluation, classification, witnesses, criteria
  reporting.py    config-maps.json, summary.csv/md, maps.npz
  cli.py          qdq-atlas list|map|run
experiments/
  run_atlas.py    regenerate checked-in reports/maps
  check_gate.py   recompute local gate from checked-in evidence -> gate.json
reports/
  config-maps.json|summary.csv|summary.md|maps.npz|findings.md|gate.json
docs/methodology.md
tests/            24 offline (incl. 6 gate) + 4 live tests
```

## License

Apache-2.0. See [LICENSE](LICENSE).
