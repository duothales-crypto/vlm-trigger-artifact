# LPIPS Evaluation Artifact

Per-sample LPIPS (AlexNet) perceptual distances between original and triggered images, computed at Qwen2.5-VL input resolution (336x336).

## Files

- `lpips_results.csv` — 624 rows. Columns: `paper_stage`, `candidate`, `image_id`, `lpips`
- `run_lpips_eval.py` — Script used to compute LPIPS values on the server

## Summary

| Stage | Mean LPIPS | Min | Max |
|-------|-----------|-----|-----|
| A | ~0.052 | 0.024 | 0.082 |
| B | ~0.055 | 0.01 | 0.11 |
| C | ~0.069 | 0.038 | 0.094 |
| D | ~0.040 | 0.013 | 0.083 |

Stages B/C/D are the formal LPIPS reproducibility set used in the paper's quality appendix, and all QPR=100% images fall below LPIPS = 0.12.

The CSV also includes a retrospective archival Stage A dump recovered from an earlier development folder. Those Stage A rows are released for transparency, but they are not treated as the formal Stage A quality basis because they do not reconstruct the original full quality-review set. Stage A QPR=0% therefore remains anchored to the archived PSNR/SSIM/L2Proxy evidence cited in the paper.
