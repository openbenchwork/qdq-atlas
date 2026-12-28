# Gate — qdq-atlas v0.1.0

Retroactive gate under `proposals/GATE_PROTOCOL.md` ("Note on earlier batches"),
applied on 2026-12-28 to the earlier public release `openbenchwork/qdq-atlas`.

The criteria below are the local measurable parts of the original proposal
criteria in `README.md` ("Proposal criteria and honesty"), `reports/findings.md`
section 1, and `docs/methodology.md` ("Success criteria"). External adoption,
maintainer-acceptance, "previously undocumented in public reports", and
upstream issue/PR clauses are removed; no local threshold is weakened.

The QLinearMul discrepancy is a locally reproducible **candidate** (labeled
`candidate:qlinear_mul_rounding`), not a maintainer-confirmed novelty claim.
Exploratory sweeps that are not checked in are not counted as evidence.

## Success criteria (all required)

| ID | Criterion | Threshold / local check |
|---|---|---|
| `published_config_maps` | Publish configuration maps | `>= 100` configurations in checked-in `reports/config-maps.json` |
| `exhaustive_domain_and_evidence_integrity` | Exhaustive input domain and reproducible checked-in evidence | Every config covers all `65,536` ordered pairs per channel; all 7 required maps per config (`reference`, `alt`, 4 ORT levels, OpenVINO) are present with expected shape/dtype; recomputed exact spec/alt maps, ONNX model hash, map hashes/diffs/classifications, summary, and criteria match the checked-in evidence; `0` evidence mismatches |
| `zero_engine_errors` | No hidden runtime failures | Engine/runtime error count `== 0` |
| `maps_explained_and_unfused_ort_exact` | Every difference is formula-explained; unfused ORT is exact | Unexplained runtime maps `== 0`; differing cells against exact reference for `ORT_DISABLE_ALL` and `ORT_ENABLE_BASIC` `== 0` on all configs |
| `candidate_qlinear_mul_discrepancy` | Isolate at least one reproducible candidate discrepancy | `>= 1` config whose ops are only `Mul`, where fused ORT (`EXTENDED`/`ALL`) differs from exact reference, matches the `alt` hypothesis exactly, and unfused ORT matches exact reference |
| `known_prior_art_and_clean_controls` | Reproduce known prior-art classes and keep clean controls | `>= 1` known ORT Add tie-rounding config; `>= 1` known OpenVINO `QuantizeLinear` `alt` config; `>= 1` clean control config where all runtimes equal exact reference |

## Kill criteria (any triggered → gate fails)

| ID | Kill condition | Local check |
|---|---|---|
| `kill_all_differences_known_after_500` | After 500 configurations, all observed differences are already documented/known (no new candidate). | Triggered iff `>= 500` checked-in configurations are evaluated and candidate QLinearMul discrepancy count `== 0`. The checked-in atlas has 160 configurations, so exploratory non-checked-in sweeps do not satisfy this threshold. |
| `kill_no_candidate_discrepancy` | No candidate discrepancy remains in valid checked-in evidence (all nonzero differences are known prior art only). | Triggered iff checked-in evidence is valid and candidate QLinearMul discrepancy count `== 0`. |

## Decision rule

`reports/gate.json` is produced by `experiments/check_gate.py` from checked-in
evidence rows/configs and the exact reference implementation (no hardcoded
observed results). Fail-closed: missing files/keys, tampered maps or metadata,
stale evidence, or any mismatch makes `gate_passed = false`.

`gate_passed = true` iff all success criteria pass, no kill criterion is
triggered, and there are zero evidence/integrity errors. v0.1.0 is counted only
when the gate passes on a clean tree and both `main` and the `v0.1.0` tag CI are
green.

## Reproduce

```bash
uv run python experiments/check_gate.py --output reports/gate.json
uv run python experiments/check_gate.py --check
uv run pytest -q -m "not live"
```
