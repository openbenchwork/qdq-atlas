# Changelog

## [0.1.0] - 2026-12-27

Initial public release.

### Retroactive gate (2026-12-28)

- Added `GATE.md`, `experiments/check_gate.py`, checked-in `reports/gate.json`,
  and `tests/test_gate.py` (6 offline freshness/tamper/missing tests).
- Gate result: `gate_passed = true`, all 6 local success criteria passed, 0/2
  kill criteria triggered, 0 evidence mismatches (160 configs; 36 candidate
  QLinearMul configs; 48 known ORT Add configs; 96 known OpenVINO configs;
  64 clean controls; 0 engine errors; 0 unexplained maps; 0 unfused ORT diffs).
- External adoption/maintainer/"already public" clauses removed; local
  thresholds unchanged. The 500-configuration kill threshold is evaluated only
  on checked-in evidence (160 configs), not non-checked-in exploratory sweeps.

### Added

- **Exact QDQ reference engine** (`src/qdq_atlas/reference.py`): integer/dyadic
  rational arithmetic for powers-of-two scales, round-to-nearest ties-to-even,
  saturation, `uint8`/`int8`, per-tensor/per-axis, and two-stage chains; plus
  the `alt` zero-point-inside-rounding hypothesis maps.
- **160-configuration atlas** (`configs.py`, `model.py`):
  - 72 single-op Add/Mul configs (opsets 13/19/21, 12 parameter cases each);
  - 16 broadcast `y[1,256]` configs;
  - 24 `int8` configs;
  - 32 two-stage chain configs (`AddAdd`, `AddMul`, `MulAdd`, `MulMul`);
  - 16 per-axis configs (2 channels, `axis=0`);
  - static-shape weight-free ONNX graph builders with validation.
- **Runtime adapters** (`engines.py`): ONNX Runtime 1.32.0 CPU at four graph
  optimization levels (`ORT_DISABLE_ALL`, `ORT_ENABLE_BASIC`,
  `ORT_ENABLE_EXTENDED`, `ORT_ENABLE_ALL`) and OpenVINO 2026.5.1 CPU default
  compilation.
- **Atlas runner and classification** (`atlas.py`): exhaustive 65,536-pair
  evaluation per channel, runtime map comparison against exact/alt hypotheses,
  witness extraction, prior-art labels, summaries, and success criteria.
- **Report export** (`reporting.py`): `config-maps.json`, `summary.csv`,
  `summary.md`, and compressed `maps.npz` (1,120 exact maps).
- **CLI**: `qdq-atlas list`, `qdq-atlas map --config ID [--npz-out]`,
  `qdq-atlas run` with family/config selection, `--no-maps`, and
  `--output-dir`.
- **Checked-in evidence** (`reports/`):
  - 160 configurations × 65,536 pairs/channel = 11,534,336 cells per runtime;
  - ONNX Runtime unfused (`DISABLE_ALL`, `ENABLE_BASIC`): 0 differences on all
    160 configs; `ENABLE_EXTENDED`/`ENABLE_ALL`: 84 configs differ
    (1,128,299 cells), all matching the `alt` zero-point-inside-rounding map;
  - OpenVINO: 96 configs differ (1,329,931 cells), all matching `alt`;
  - 64 clean control configs; 0 engine errors; 0 unexplained maps;
  - 48 configs reproduce the known QLinearAdd tie-rounding class
    (onnxruntime#34867/#32132);
  - 36 configs isolate a candidate undocumented ONNX Runtime fused
    `QLinearMul` zero-point rounding discrepancy (minimal witness
    `single-mul-u8-o13-tie-odd` at `(x,y)=(1,1)`: reference/unfused `1`,
    fused `2`; 735 differing cells; up to 21 LSB in two-stage chains);
  - 12 per-axis configs show ORT exact but OpenVINO shifted (`alt`).
- **Documentation**: `README.md`, `docs/methodology.md`, `AGENTS.md`,
  `reports/findings.md`.
- **Tests**: 28 tests (24 offline unit/model/reference/reporting/CLI/gate
  tests + 4 live runtime tests including full-atlas success).
- **CI**: `unit` job (ruff + offline tests + gate freshness check) and `live`
  job (pinned runtimes, live tests, full atlas generation to a temp directory,
  fresh-atlas gate check).

### Notes

- No paid APIs, real models, model weights, GPUs, or secrets were used.
- OpenVINO differences reproduce the class reported in
  openvinotoolkit/openvino#38755; ONNX Runtime Add differences reproduce
  microsoft/onnxruntime#34867 and #32132.
- The QLinearMul candidate shares the zero-point-inside-rounding mechanism
  with those reports and is **not maintainer-confirmed**; it was absent from
  the bounded prior-art search for `QLinearMul` on 2026-12-27. No upstream
  issues or PRs were filed.
- The proposal's 500-configuration kill test was not fully checked in; 160
  configurations are published here, with exploratory sweeps beyond 500.
