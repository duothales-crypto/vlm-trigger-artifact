# Claim To File Map

This file maps the paper's main empirical claims to retained reviewer-facing
artifacts in this bundle.

## Core 3B Failure-Boundary Claim

- Retained compare summary:
  `stageE_compare_3b/compare/stage_e_gate_summary.json`
- Stage representatives and retained replay summaries:
  `stageE_compare_3b/candidates/`
- Stage search / evaluation scripts:
  `stage_eval_scripts/`

## Figure Regeneration

- Figure script:
  `figure_generation/scripts/build_ccs_paper_assets.py`
- Retained figure CSVs:
  `figure_generation/data/`
- Precomputed paper figures:
  `figure_generation/outputs/`

## Classifier Sanity Check

- Script:
  `classifier_sanity/build_classifier_sanity_check.py`
- Outputs:
  `classifier_sanity/classifier_sanity_summary.json`
  `classifier_sanity/classifier_sanity_summary.csv`
  `classifier_sanity/classifier_sanity_sample.jsonl`

## Shared-Slice Stage B/C Endpoint Comparison

- Summary and scatter:
  `shared_slice_stageBC/shared_slice_stats.json`
  `shared_slice_stageBC/scatter_decoupling.png`
- Extraction scripts:
  `shared_slice_stageBC/run_shared_slice_analysis.py`
  `shared_slice_stageBC/extract_removal_spectrum.py`
  `shared_slice_stageBC/extract_anchoring_curve.py`

## Judge-Majority Shared-Slice Results

- Aggregated labels and summary tables:
  `judge_majority_eval/majority_labels.csv`
  `judge_majority_eval/shared_slice_judge_summary.csv`
  `judge_majority_eval/shared_slice_judge_ci.csv`
  `judge_majority_eval/shared_slice_judge_paired_significance.csv`
  `judge_majority_eval/majority_summary.json`
- Aggregation script:
  `judge_majority_eval/aggregation.py`

## Human Annotation

- Original shared-slice packet:
  `human_audit/`
- 7B SI-vs-trigger follow-up:
  `human_audit/si_vs_trigger_7b/`
- Current authoritative relabeling pass:
  `human_audit/si_vs_trigger_7b/reannotated_round2/`

## LPIPS / Quality

- CSV:
  `lpips_eval/lpips_results.csv`
- Script:
  `lpips_eval/run_lpips_eval.py`

## 7B Expanded Statistics

- Internal-stage statistics:
  `expanded_7b_statistics/expanded_internal_stats.json`
  `expanded_7b_statistics/expanded_internal_stats.csv`
- Statistical enhancement tables:
  `expanded_7b_statistics/stat_enhancements_7b.json`
  `expanded_7b_statistics/stat_enhancements_7b.csv`

## Expanded External Validation

- Baseline rerun adapters and bootstrap outputs:
  `expanded_external/`
- Key retained summaries:
  `expanded_external/adashield_expanded_7b_summary.json`
  `expanded_external/mllm_protector_expanded_7b_summary.json`
  `expanded_external/advbench_qwen7b_summary.json`
  `expanded_external/expanded_external_bootstrap.json`

## Mechanistic Evidence And Limits

- Activation-patching retained outputs:
  `attention_mechanism/results/`
- Analysis scripts:
  `attention_mechanism/scripts/`
- Intervention-null follow-ups:
  `attention_mechanism/intervention_nulls/`

## Cross-Architecture Results

- Scripts:
  `cross_architecture/scripts/`
- LLaVA retained summaries:
  `cross_architecture/results/llava/`
- InternVL / MiniCPM retained summaries:
  `cross_architecture/results/internvl_minicpm/`

## White-Box PGD

- Retained summaries:
  `whitebox_pgd/results/stronger_pgd_summary_3b.json`
  `whitebox_pgd/results/stronger_pgd_summary_7b.json`
- Per-sample retained output:
  `whitebox_pgd/results/stronger_pgd_per_sample_7b.jsonl`
- Scripts:
  `whitebox_pgd/scripts/`
