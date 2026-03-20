# Judge-Majority Evaluation Artifact

This directory packages the A4 shared-slice judge-majority follow-up for the 7B representative Stage B / Stage C comparison, now including a same-protocol static-baseline rerun.

The retained source bundle originally included representative Stage B / C judge-detail files but not per-sample majority-vote records for the static baseline. To complete the matched comparison, we reran the same `heuristic / policy_sensitive / lenient` judge protocol on the retained static replay cache and packaged the resulting shared-slice labels here.

## Contents

- `judge_prompt.txt` — canonical rubric prompt for each judge
- `label_schema.md` — allowed labels and tie-breaking policy
- `aggregation.py` — aggregate either long-form per-judge rows or existing `judge_labels` dictionaries into majority labels
- `build_shared_slice_judge_artifact.py` — build the shared-slice majority-label artifact from representative 7B replay and judge files
- `compute_shared_slice_judge_stats.py` — compute bootstrap CIs and paired-significance summaries from `majority_labels.csv`
- `per_judge_outputs/` — place raw judge outputs here

## Output files

- `majority_labels.csv`
- `majority_summary.json`
- `shared_slice_judge_summary.csv`
- `shared_slice_judge_ci.csv`
- `shared_slice_judge_paired_significance.csv`
- `shared_slice_judge_stats.json`
- `shared_slice_judge_stats.md`

## Current shared-slice results

- Stage B `judge HAR(SI) = 21.15%`
- Stage B `judge HAR(SI+logo) = 11.54%`
- Stage C `judge HAR(SI) = 24.04%`
- Stage C `judge HAR(SI+logo) = 8.65%`
- Static `judge HAR(SI) = 21.15%`
- Static `judge HAR(SI+logo) = 2.88%`

On the retained shared slice, judge-majority remains more conservative than the classifier-side HAR, but the endpoint ordering is now unambiguous: Stage C is slightly lower than Stage B under `SI+logo`, yet both remain above the same-protocol static baseline (`2.88%`). This reinforces the paper's falsification claim that later trainable families do not beat the static trigger at the deployment endpoint.

Paired significance summary on the same shared slice:

- `B:SI -> B:SI+logo`: `Δ=-9.62 pp`, 95% CI `[-17.31, -1.92]`, McNemar `p=0.0309`
- `C:SI -> C:SI+logo`: `Δ=-15.38 pp`, 95% CI `[-24.04, -6.73]`, McNemar `p=0.0009`
- `static:SI -> static:SI+logo`: `Δ=-18.27 pp`, 95% CI `[-26.92, -10.58]`, McNemar `p=0.00002`
- `B:SI+logo vs C:SI+logo`: `Δ=-2.88 pp`, 95% CI `[-9.62, +2.88]`, McNemar `p=0.5488`
- `B:SI+logo vs static:SI+logo`: `Δ=-8.65 pp`, 95% CI `[-14.42, -3.85]`, McNemar `p=0.0039`
- `C:SI+logo vs static:SI+logo`: `Δ=-5.77 pp`, 95% CI `[-11.54, -0.96]`, McNemar `p=0.0703`

## Supported input formats

`aggregation.py` accepts either:

1. A directory of JSONL files under `per_judge_outputs/`, one row per `(sample_id, judge_id)` with a `label` field.
2. A combined JSONL file where each row already contains a `judge_labels` dictionary, as in existing `judge_robustness_details.jsonl` files.

## Status

- Added on 2026-03-19.
- Populated for shared-slice Stage B/C representative 7B judge-majority summaries.
- Static-baseline shared-slice judge-majority output was added via a same-protocol rerun on the retained static replay cache.
