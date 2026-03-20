# Manifest

## Included

- `README.md`
- `classifier_sanity/`
- `lpips_eval/`
- `shared_slice_stageBC/`
- `judge_majority_eval/`
- `human_audit/`
- `expanded_7b_statistics/`
- `whitebox_pgd/`
- `attention_mechanism/`
- `cross_architecture/`
- `figure_generation/`
- `stageE_compare_3b/`

## Excluded

- model weights
- full benchmark media
- large replay caches not required to verify retained summaries
- LaTeX build products and unrelated workspace history
- local automation, shell history, and machine-specific environment files

## Key Verification Targets

- classifier sanity agreement summaries
- LPIPS appendix values
- shared-slice Stage B/C endpoint comparison
- judge-majority shared-slice summaries and significance tables
- human annotation agreement and majority-vote tables
- expanded 7B internal-stage statistics
- PGD summary outputs for 3B and 7B
- activation-patching retained summary outputs
- Stage E 3B retained compare artifacts
