# CCS 2026 Anonymous Artifact Bundle

Anonymous supplementary artifact bundle for the CCS 2026 submission on input-side safety triggers for VLMs.

## What This Bundle Covers

This package focuses on the artifacts explicitly referenced by the paper's main text and appendices:

- classifier sanity-check data and script
- LPIPS quality appendix artifact
- shared-slice Stage B/C comparison artifact
- judge-majority shared-slice artifact
- human annotation materials
- expanded 7B statistical summaries
- white-box PGD scripts and retained summary outputs
- attention / activation-patching scripts and retained summary outputs
- cross-architecture evaluation scripts
- figure-generation inputs and precomputed paper figures
- retained Stage E 3B comparison summaries

## Directory Layout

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

## Notes For Reviewers

- All machine-specific absolute paths and usernames were replaced with relative paths or anonymous placeholders.
- This bundle is intended for verification of reported summaries and retained intermediate outputs.
- Raw model weights, full benchmark media, and large replay caches are intentionally excluded.
- Some scripts remain research scripts rather than polished release tools; where upstream data roots are not bundled, anonymous placeholders are used.

## Upload Suggestion

Upload the entire folder as a single repository or zip to `anonymous.4open.science`. If you use a zip upload, keep the root directory name unchanged for consistency with the manifest.
