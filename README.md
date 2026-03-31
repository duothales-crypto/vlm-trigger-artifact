# CCS 2026 Anonymous Artifact Bundle

Anonymous reviewer-facing artifact bundle for the CCS 2026 submission
`From Shield to Amplifier: A Deployment-Oriented Study of Input-Side Safety Triggers for Vision-Language Models`.

## What This Bundle Covers

This bundle is organized to match the claims made in the paper's `Open Science`
appendix. It contains:

- trigger-family evaluation scripts for the staged A-D search flow
- same-protocol baseline rerun adapters and expanded external validation summaries
- figure-generation scripts, retained figure CSVs, and precomputed paper figures
- classifier sanity-check script and retained audit outputs
- retained 3B compare artifacts and 7B expanded statistics
- activation-patching summaries, layer-wise scripts, and intervention-null follow-ups
- cross-architecture scripts plus retained LLaVA / InternVL / MiniCPM summaries
- LPIPS, shared-slice judge/removal/anchoring, and human-audit materials

The bundle is intended for verification of reported numerical claims and
inspection of retained intermediate summaries. It is not a full end-to-end rerun
package.

## Directory Layout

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

## Reviewer Navigation

- Start with `CLAIM_TO_FILE_MAP.md` if you want to map a paper claim to the
  corresponding retained files.
- Use `MANIFEST.md` for a concise list of what is included and excluded.
- Use `figure_generation/` if you want to regenerate the paper figures from the
  retained CSV summaries.

## Notes

- Machine-specific absolute paths were replaced with anonymous placeholders such
  as `/ANON_REMOTE_DATA_ROOT`, `/ANON_REMOTE_REPO_ROOT`, and
  `/ANON_MODEL_ROOT/...`.
- Raw model weights, full benchmark media, and large replay caches are excluded.
- A few scripts still include upstream dataset URLs where the original benchmark
  CSV is public and not bundled locally.
- Some scripts remain research scripts rather than polished release tools; where
  bundled inputs are insufficient for a fresh end-to-end rerun, the scripts are
  still included to document the exact evaluation logic used to produce the
  retained summaries.
