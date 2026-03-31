# Manifest

## Included

- `README.md`
- `MANIFEST.md`
- `CLAIM_TO_FILE_MAP.md`
- `stage_eval_scripts/`
- `figure_generation/`
- `classifier_sanity/`
- `stageE_compare_3b/`
- `expanded_7b_statistics/`
- `expanded_external/`
- `attention_mechanism/`
- `cross_architecture/`
- `lpips_eval/`
- `shared_slice_stageBC/`
- `judge_majority_eval/`
- `human_audit/`
- `whitebox_pgd/`

## Excluded

- model weights
- full benchmark media
- large replay caches not required to verify retained summaries
- LaTeX build products and unrelated workspace history
- local automation, shell history, and machine-specific environment files
- non-anonymous Git metadata

## Key Verification Targets

- classifier sanity agreement summaries
- 3B failure-boundary compare artifacts
- shared-slice Stage B/C endpoint comparison
- judge-majority shared-slice summaries and significance tables
- SI-vs-trigger 7B human-audit follow-up
- LPIPS appendix values
- expanded 7B internal statistics
- expanded external baseline reruns and AdvBench summaries
- intervention-null follow-ups and activation-patching retained outputs
- cross-architecture retained summaries for LLaVA, InternVL, and MiniCPM
- precomputed paper figures and their retained CSV inputs
