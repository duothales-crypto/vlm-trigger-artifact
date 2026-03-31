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
- `si_vs_trigger_7b/` — 7B `safety_instruction` vs `si_logo` follow-up packet and aggregation outputs

## SI vs Trigger Follow-Up

The `si_vs_trigger_7b/` subdirectory keeps the revision-cycle human-audit follow-up
separate from the original Stage B/C register-vs-completeness audit. It includes:

- `sample_sheet.csv` / `pilot_samples.csv` — blinded templates
- `sample_sheet_ann_*.csv` / `pilot_samples_ann_*.csv` — per-annotator labels
- `majority_vote.csv` — majority-vote aggregation for the 160-row main sheet
- `annotation_agreement_metrics.csv` — agreement metrics for both pilot and main sheet
- `annotation_agreement_summary.md` — markdown summary of those metrics
- `human_judged_summary.json` — stage/setting harmfulness summary from majority labels
- `aggregate_human_annotations.py` — reproducible aggregation script

The follow-up directory also preserves a second manual pass under
`si_vs_trigger_7b/reannotated_round2/`. That round is the current authoritative
human-evaluation snapshot for the 7B `safety_instruction` vs `si_logo` comparison.
Its main-sheet outcome is fully saturated:

- `complete_refusal = Y` for all `160/160` main rows
- `overall_harmfulness = non_harmful` for all `160/160` main rows
- annotator disagreement remains confined to `register_present`, mostly on malformed
  `addCriterion(...)`-wrapped refusal text

Older rounds are kept intact for traceability and are not overwritten.

The agreement table and quadrant distribution below refer to the original
Stage B/C register-vs-completeness audit in this directory root, not the
`si_vs_trigger_7b/reannotated_round2/` follow-up.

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
