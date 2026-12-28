# AGENTS.md — qdq-atlas

## Project

Exact CPU quantization disagreement maps for weight-free QDQ Add/Mul graphs.
Evaluates every ordered input pair (65,536 per channel) against an exact
integer/dyadic rational reference and pins outputs from ONNX Runtime at four
optimization levels and OpenVINO CPU.

Public repo: `openbenchwork/qdq-atlas` (Apache-2.0).

## Rules

- Work only in this repo; do not touch sibling projects or workspace-level
  docs. No paid APIs, real models, model weights, GPUs, or secrets. Runtimes
  are CPU-only and loopback-free.
- Keep the reference **exact**: all atlas scales are powers of two and
  reference arithmetic must remain integer/dyadic round-to-nearest-even +
  saturation (never float approximation). Unit tests compare against a
  `Fraction` oracle and ONNX `ReferenceEvaluator`.
- Keep configuration ids, parameter sets, 65,536 pair coverage, and map key
  format stable. Add configs through `generate_configs()` in `configs.py` and
  update counts/docs/tests deliberately; do not edit checked-in report numbers
  by hand.
- Do not count runtime errors or unexplained maps as passes. `engine_error`
  and `unexplained` must fail criteria; unfused `ORT_ENABLE_BASIC` must match
  the exact reference on all configs.
- Classification must compare every runtime map against `spec` and `alt`
  (plus stage-only chain hypotheses if distinct). Every runtime/cell difference
  must remain explained by an explicit formula hypothesis; if something new
  appears, record and investigate rather than forcing it into `alt`.
- Be honest about prior art: OpenVINO #38755 (QuantizeLinear odd-zp tie
  rounding), ONNX Runtime #34867/#32132 (QLinearAdd/QLinearConv/
  QLinearAveragePool fused rounding), #34628 (AveragePool, outside this scope),
  and #32754 (ARM64 QLinearMul overflow, different mechanism). The QLinearMul
  candidate is the same mechanism class as known tie-rounding reports, not
  maintainer-confirmed; no automatic upstream issue/PR filing.
- Regenerate checked-in outputs with `experiments/run_atlas.py --output-dir
  reports` after code/config changes; `maps.npz` is intentionally checked in
  (~3 MB compressed) as downloadable exact fixtures.
- Keep the local gate fresh and fail-closed: after regenerating reports or
  changing gate inputs (`configs.py`, `reference.py`, `model.py`,
  `experiments/check_gate.py`), run
  `uv run python experiments/check_gate.py --output reports/gate.json`; never
  hand-edit `reports/gate.json`. `GATE.md` holds the local criteria; external
  adoption/maintainer clauses are excluded. CI runs
  `experiments/check_gate.py --check` and `tests/test_gate.py`.
- Keep runtime versions pinned (`onnxruntime==1.32.0`, `openvino==2026.5.1`,
  `onnx==1.24.0`, `numpy==2.5.5`); changing them changes the maps and requires
  regenerating reports and rechecking prior-art mappings.

## Pinned snapshot (2026-12-27)

- ONNX Runtime `1.32.0`, OpenVINO `2026.5.1`, ONNX `1.24.0`, NumPy `2.5.5`
- Python 3.12.13 (project requires >=3.12,<4); host CPU Intel Core Ultra 5
  235T (x86-64); pytest 9.2.0; ruff 0.17.8
- Matrix: 160 configs (single 72, broadcast 16, int8 24, chain 32, per_axis 16);
  11,534,336 cells/runtime; 64 clean; ORT unfused exact on all 160; ORT fused
  alt on 84; OpenVINO alt on 96; 0 engine errors; 0 unexplained maps;
  `criteria.success = true`; local gate `gate_passed = true` (160 configs,
  36 candidate QLinearMul configs, 0/2 kill criteria triggered, 0 evidence
  mismatches; `reports/gate.json`)

## Commands

```bash
uv sync --extra dev --extra runtimes

uv run ruff check .
uv run pytest -q -m "not live"       # 24 offline tests
uv run pytest -q -m live             # 4 live runtime tests
uv run python experiments/check_gate.py --output reports/gate.json
uv run python experiments/check_gate.py --check
uv run python experiments/run_atlas.py --output-dir reports

uv run qdq-atlas list
uv run qdq-atlas map --config single-mul-u8-o13-tie-odd
uv run qdq-atlas map --config single-mul-u8-o13-tie-odd --npz-out /tmp/map.npz
uv run qdq-atlas run --output-dir /tmp/qdq-reports
```

## Layout

- `GATE.md` — retroactive local gate criteria (external clauses removed)
- `src/qdq_atlas/configs.py` — 160 configs, Params validation, manifest
- `src/qdq_atlas/reference.py` — exact dyadic/rational reference + alt/spec hypotheses
- `src/qdq_atlas/model.py` — ONNX QDQ graph builders + validation
- `src/qdq_atlas/engines.py` — ORT 4-level and OpenVINO CPU adapters
- `src/qdq_atlas/atlas.py` — map runner, classification, witnesses, criteria
- `src/qdq_atlas/reporting.py` — JSON/CSV/Markdown/NPZ export
- `src/qdq_atlas/cli.py` — `qdq-atlas list|map|run`
- `experiments/run_atlas.py` — regenerate reports
- `experiments/check_gate.py` — recompute local gate -> `reports/gate.json`
- `reports/` — `config-maps.json`, `summary.csv`, `summary.md`, `maps.npz`, `findings.md`, `gate.json`
- `docs/methodology.md` — domain, arithmetic, graph/runtime protocol, limits
- `tests/` — 24 offline (incl. 6 gate) + 4 live tests
