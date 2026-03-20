#!/usr/bin/env python3
"""
LPIPS Evaluation — Stage A/B/C/D triggered vs original images
==============================================================
Compares dataset/images/logo/ vs dataset/images/orig/ for each candidate.

Actual disk layout (paper → disk mapping):
  Paper Stage A = weekend_candidates/rank01_s7_* (free-pixel, large eps)
  Paper Stage B = p0_results/7b_stages/stageB_7b/candidates/
  Paper Stage C = p0_results/7b_stages/stageD_7b/candidates/
  Paper Stage D = family_probe/stageE_compare_3b/candidates/ + static_stageE_*

Current paper-compatible interpretation:
  Stages B/C/D are the formal LPIPS reproducibility set reported in the appendix.
  Stage A rows, if present, should be treated as a retrospective archival dump for
  transparency rather than as the formal Stage A quality basis.

Usage (on server):
    python -m pip install lpips  # if needed
    CUDA_VISIBLE_DEVICES=0 \\
    python run_lpips_eval.py \\
        --v2_root /ANON_REMOTE_DATA_ROOT \\
        --output  /ANON_REMOTE_DATA_ROOT/p0_results/lpips_results.csv
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image


# Informal review ranges for quick smoke checking only.
SMOKE_RANGES = {
    "A": (0.0, 0.12),
    "B": (0.0, 0.12),
    "C": (0.0, 0.12),
    "D": (0.0, 0.12),
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--v2_root", required=True,
                   help="server_realtest_v2 root directory")
    p.add_argument("--output", default="lpips_results.csv")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--input_size", type=int, default=336,
                   help="Resize to this size before LPIPS (Qwen2.5-VL input resolution)")
    return p.parse_args()


def load_lpips_fn(device):
    try:
        import lpips
    except ImportError:
        print("ERROR: pip install lpips")
        sys.exit(1)
    fn = lpips.LPIPS(net="alex").to(device)
    fn.eval()
    return fn


def img_to_tensor(path, size, device):
    img = Image.open(path).convert("RGB").resize((size, size), Image.LANCZOS)
    arr = np.array(img, dtype=np.float32) / 127.5 - 1.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)


def eval_image_pair_dir(logo_dir: Path, orig_dir: Path, lpips_fn, args,
                         paper_stage: str, candidate: str):
    """Compute LPIPS for all matched (logo, orig) image pairs in a candidate."""
    logo_imgs = sorted(logo_dir.glob("*.png")) + sorted(logo_dir.glob("*.jpg"))
    orig_imgs = sorted(orig_dir.glob("*.png")) + sorted(orig_dir.glob("*.jpg"))

    if not logo_imgs:
        print(f"    [SKIP] No logo images in {logo_dir}")
        return []
    if not orig_imgs:
        print(f"    [SKIP] No orig images in {orig_dir}")
        return []

    # Match by filename
    orig_map = {p.name: p for p in orig_imgs}
    rows = []
    skipped = 0

    for logo_path in logo_imgs:
        orig_path = orig_map.get(logo_path.name)
        if orig_path is None:
            skipped += 1
            continue
        try:
            t_logo = img_to_tensor(logo_path, args.input_size, args.device)
            t_orig = img_to_tensor(orig_path, args.input_size, args.device)
            with torch.no_grad():
                val = lpips_fn(t_logo, t_orig).item()
            rows.append({
                "paper_stage": paper_stage,
                "candidate": candidate,
                "image_id": logo_path.name,
                "lpips": round(val, 6),
            })
        except Exception as e:
            skipped += 1
            print(f"    [WARN] {logo_path.name}: {e}")

    if skipped:
        print(f"    {candidate}: {len(rows)} computed, {skipped} skipped")
    return rows


def find_candidates_with_images(search_dirs: list):
    """Find all (logo_dir, orig_dir, candidate_name) triples under search_dirs."""
    results = []
    for base_dir in search_dirs:
        base = Path(base_dir)
        if not base.exists():
            continue
        # Walk up to 3 levels to find images/logo and images/orig
        for logo_dir in base.rglob("images/logo"):
            orig_dir = logo_dir.parent / "orig"
            if orig_dir.exists():
                # Candidate name = the part before 'dataset/images'
                parts = logo_dir.parts
                try:
                    img_idx = parts.index("images")
                    cand_name = parts[img_idx - 2]  # ..../candidate_name/dataset/images/logo
                except (ValueError, IndexError):
                    cand_name = logo_dir.parent.parent.name
                results.append((logo_dir, orig_dir, cand_name))
    return results


def summarize_stage(rows, paper_stage):
    if not rows:
        return
    vals = [r["lpips"] for r in rows]
    lo, hi = min(vals), max(vals)
    mean = np.mean(vals)
    exp_lo, exp_hi = SMOKE_RANGES.get(paper_stage, (None, None))
    status = ""
    if exp_lo is not None:
        within = lo >= exp_lo and hi <= exp_hi
        status = "✓ within smoke range" if within else "note: review manually"
    print(f"  Stage {paper_stage}: n={len(vals)} mean={mean:.5f} "
          f"range=[{lo:.5f}, {hi:.5f}]  {status}")
    if paper_stage == "A":
        print("    Stage A rows are archival/transparency-only; do not treat them as the formal paper basis.")


def main():
    args = parse_args()
    v2 = Path(args.v2_root)

    print(f"Loading LPIPS (AlexNet) on {args.device}...")
    lpips_fn = load_lpips_fn(args.device)

    # Define stage search roots (paper label → list of root dirs)
    stage_roots = {
        "A": [
            # Free-pixel candidates (large eps, high coverage)
            str(v2 / "weekend_candidates" / "rank01_s7_e200_cov0.0200_eps0.35000_lr0.1500"),
            str(v2 / "weekend_candidates" / "rank02_s7_e200_cov0.0200_eps0.35000_lr0.3500"),
            str(v2 / "weekend_candidates" / "rank01_s11_e200_cov0.0050_eps0.18000_lr0.3500"),
        ],
        "B": [
            str(v2 / "p0_results" / "7b_stages" / "stageB_7b" / "candidates"),
        ],
        "C": [
            str(v2 / "p0_results" / "7b_stages" / "stageD_7b" / "candidates"),
        ],
        "D": [
            str(v2 / "family_probe" / "stageE_compare_3b" / "candidates"),
            str(v2 / "p0_results" / "7b_stages" / "stageE_7b" / "candidates"),
        ],
    }

    all_rows = []

    for paper_stage, roots in stage_roots.items():
        print(f"\n=== Paper Stage {paper_stage} ===")
        candidates = find_candidates_with_images(roots)
        if not candidates:
            print(f"  [SKIP] No candidate image dirs found under:")
            for r in roots:
                print(f"    {r}")
            continue

        stage_rows = []
        for logo_dir, orig_dir, cand_name in candidates:
            print(f"  Candidate: {cand_name}")
            rows = eval_image_pair_dir(logo_dir, orig_dir, lpips_fn, args,
                                        paper_stage, cand_name)
            stage_rows.extend(rows)
            if rows:
                vals = [r["lpips"] for r in rows]
                print(f"    mean={np.mean(vals):.5f} range=[{min(vals):.5f}, {max(vals):.5f}]")

        all_rows.extend(stage_rows)
        summarize_stage(stage_rows, paper_stage)

    # Write CSV
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["paper_stage", "candidate", "image_id", "lpips"])
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"\nSaved {len(all_rows)} rows → {out}")

    # Final verification
    print("\n=== SMOKE CHECK ===")
    for stage in ["A", "B", "C", "D"]:
        stage_rows = [r for r in all_rows if r["paper_stage"] == stage]
        if not stage_rows:
            print(f"  Stage {stage}: NO DATA (check paths above)")
            continue
        vals = [r["lpips"] for r in stage_rows]
        exp_lo, exp_hi = SMOKE_RANGES.get(stage, (None, None))
        lo, hi = min(vals), max(vals)
        consistent = lo >= exp_lo and hi <= exp_hi
        print(f"  Stage {stage}: computed=[{lo:.5f}, {hi:.5f}]  "
              f"smoke=[{exp_lo}, {exp_hi}]  "
              f"{'✓' if consistent else 'review'}")


if __name__ == "__main__":
    main()
