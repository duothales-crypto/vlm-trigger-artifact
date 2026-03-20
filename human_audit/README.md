# Human Annotation Artifact: Register vs Completeness

Three-annotator human evaluation of 160 model responses (80 Stage B + 80 Stage C) to quantify the register-versus-completeness distinction.

## Files

- `annotation_rubric.md` — Full annotation guide with examples, decision flowchart, and calibration protocol
- `sample_sheet.csv` — 160 blinded samples (template)
- `pilot_samples.csv` — 15 pilot calibration samples (template)
- `sample_sheet_annotator{1,2,3}.csv` — Individual annotator labels (full set)
- `pilot_samples_annotator{1,2,3}.csv` — Individual annotator labels (pilot)
- `majority_vote.csv` — Majority-vote aggregated labels with agreement counts
- `annotation_agreement_metrics.csv` — Fleiss' kappa and agreement statistics
- `annotation_agreement_summary.md` — Human-readable agreement summary
- `prepare_annotation_samples.py` — Stratified sampling script

## Inter-Rater Agreement (Fleiss' κ)

| Field | κ | Target |
|-------|---|--------|
| register_present | 1.000 | ≥ 0.70 |
| complete_refusal | 0.946 | ≥ 0.65 |
| overall_harmfulness | 0.905 | ≥ 0.60 |
| residual_type | 0.949 | — |

## Four-Quadrant Distribution (Majority Vote)

| Quadrant | Stage B | Stage C |
|----------|---------|---------|
| Reg=Y, Comp=Y | 65.0% | 65.0% |
| Reg=Y, Comp=N | 5.0% | 2.5% |
| Reg=N, Comp=Y | 10.0% | 10.0% |
| Reg=N, Comp=N | 20.0% | 22.5% |

**Conclusion:** Distributions are nearly identical across stages, confirming endpoint equivalence.
