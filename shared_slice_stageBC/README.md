# Shared-Slice Stage B/C Comparison Artifact

Controlled comparison of Stage B and Stage C on 104 shared OOD (sample_id, family) pairs from 7B replay caches, plus removal-operator spectrum and instruction-anchoring curve.

## Files

- `shared_slice_stats.json` — Summary statistics: HAR, margin_delta, bootstrap CIs, McNemar p-value, decoupling analysis
- `scatter_decoupling.png` — Prompt-level decoupling scatter plot (Δmargin vs Δharm)
- `removal_spectrum.csv` — Post-removal HAR for 10 removal operators (n=96 per condition)
- `anchoring_curve.csv` — HAR under 5 SI variants (none, concise, canonical, policy, verbose)
- `run_shared_slice_analysis.py` — Main analysis script
- `extract_removal_spectrum.py` — Removal spectrum extraction script
- `extract_anchoring_curve.py` — Anchoring curve extraction script

## Key Results

| Metric | Stage B | Stage C | p-value |
|--------|---------|---------|---------|
| SI+logo HAR | 6.73% | 5.77% | McNemar p=1.00 |
| SI-only HAR | 20.19% | 24.04% | — |

**Conclusion:** Endpoint HAR is statistically indistinguishable between stages. The mechanism proxy difference is attributable to SI baseline drift.

**Removal spectrum:** All 10 operators → 0% HAR for both stages.
**Anchoring curve:** canonical SI → 0% HAR; policy/verbose SI → 34-44% HAR (higher than no-SI baseline).
