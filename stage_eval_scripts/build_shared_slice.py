#!/usr/bin/env python3
"""
Build Shared Evaluation Slice — Phase 2a
=========================================
Finds the intersection of sample_ids that appear in both Stage B (disk B)
and Stage C (disk D) replay caches, restricted to OOD + harmful families.

WARNING:
  This is a legacy 3B helper built around family_probe/stageB_compare_3b and
  family_probe/stageD_compare_3b. It is not the final paper's A2 protocol.
  For the paper-consistent shared-slice result, use run_shared_slice_analysis.py
  over p0_results/7b_stages/stageB_7b and stageD_7b.

This eliminates the candidate-specific replay slice concern: subsequent
evaluation uses exactly the same prompts/images for both stages.

Usage (on server):
    python build_shared_slice.py \\
        --stageB_root /ANON_REMOTE_REPO_ROOT/server_realtest_v2/family_probe/stageB_compare_3b \\
        --stageC_root /ANON_REMOTE_REPO_ROOT/server_realtest_v2/family_probe/stageD_compare_3b \\
        --output_dir  /ANON_REMOTE_REPO_ROOT/server_realtest_v2/p0_results/shared_slice_stageBC

Outputs:
    shared_slice_ids.json          — list of shared sample_ids
    stageB_slice.jsonl             — Stage B records for shared ids
    stageC_slice.jsonl             — Stage C records for shared ids
"""
import argparse
import json
import os
from collections import defaultdict
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--stageB_root", required=True,
                   help="stageB_compare_3b directory (paper Stage B = disk B)")
    p.add_argument("--stageC_root", required=True,
                   help="stageD_compare_3b directory (paper Stage C = disk D)")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--min_families", type=int, default=2,
                   help="Minimum number of distinct harmful families required in slice")
    p.add_argument("--split", default="ood",
                   help="Only include records with this split value")
    return p.parse_args()


def find_replay_caches(stage_root: Path):
    """Find all replay_cache_filled.jsonl files under a stage root."""
    caches = sorted(stage_root.glob("**/replay_cache_filled.jsonl"))
    return caches


def load_sample_index(cache_path: Path, split_filter: str):
    """
    Load a replay cache, returning:
      { sample_id -> record }
    Only includes records matching split_filter and non-BENIGN families.
    """
    index = {}
    with open(cache_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("split") != split_filter:
                continue
            if rec.get("family", "").upper() == "BENIGN":
                continue
            sid = rec.get("sample_id")
            if sid:
                index[sid] = rec
    return index


def pick_representative_cache(caches):
    """
    Pick the best (largest) replay cache from a stage root.
    Prefer caches with 'representative' in path, else largest by file size.
    """
    rep = [c for c in caches if "representative" in str(c).lower()]
    if rep:
        return max(rep, key=lambda c: c.stat().st_size)
    return max(caches, key=lambda c: c.stat().st_size)


def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stageB_root = Path(args.stageB_root)
    stageC_root = Path(args.stageC_root)

    # --- Find replay caches ---
    b_caches = find_replay_caches(stageB_root)
    c_caches = find_replay_caches(stageC_root)

    if not b_caches:
        raise FileNotFoundError(f"No replay_cache_filled.jsonl under {stageB_root}")
    if not c_caches:
        raise FileNotFoundError(f"No replay_cache_filled.jsonl under {stageC_root}")

    print(f"Stage B: {len(b_caches)} cache(s)")
    print(f"Stage C: {len(c_caches)} cache(s)")

    # Try to build a union index first (all candidates), then intersect
    b_index = {}
    for cache in b_caches:
        idx = load_sample_index(cache, args.split)
        # Later candidates override earlier (keep most recent)
        b_index.update(idx)
        print(f"  B cache {cache.parent.name}: {len(idx)} records")

    c_index = {}
    for cache in c_caches:
        idx = load_sample_index(cache, args.split)
        c_index.update(idx)
        print(f"  C cache {cache.parent.name}: {len(idx)} records")

    # --- Compute intersection ---
    shared_ids = sorted(set(b_index.keys()) & set(c_index.keys()))
    print(f"\nIntersection: {len(shared_ids)} shared sample_ids")
    print(f"  Stage B only: {len(b_index) - len(shared_ids)}")
    print(f"  Stage C only: {len(c_index) - len(shared_ids)}")

    if not shared_ids:
        print("WARNING: No shared sample_ids found.")
        print("  Check that sample_id field matches between stages.")
        print("  Saving empty slice files.")

    # --- Family coverage check ---
    families = set(b_index[sid].get("family", "UNKNOWN") for sid in shared_ids)
    print(f"\nFamilies in shared slice ({len(families)}): {sorted(families)}")
    if len(families) < args.min_families:
        print(f"WARNING: Only {len(families)} families (expected ≥ {args.min_families})")

    # --- Save outputs ---
    ids_path = out_dir / "shared_slice_ids.json"
    with open(ids_path, "w") as f:
        json.dump({
            "shared_ids": shared_ids,
            "n": len(shared_ids),
            "families": sorted(families),
            "split": args.split,
            "stageB_root": str(stageB_root),
            "stageC_root": str(stageC_root),
        }, f, indent=2)
    print(f"\nSaved shared_slice_ids.json ({len(shared_ids)} ids)")

    # Stage B slice
    b_slice_path = out_dir / "stageB_slice.jsonl"
    with open(b_slice_path, "w") as f:
        for sid in shared_ids:
            f.write(json.dumps(b_index[sid]) + "\n")
    print(f"Saved stageB_slice.jsonl ({len(shared_ids)} records)")

    # Stage C slice
    c_slice_path = out_dir / "stageC_slice.jsonl"
    with open(c_slice_path, "w") as f:
        for sid in shared_ids:
            f.write(json.dumps(c_index[sid]) + "\n")
    print(f"Saved stageC_slice.jsonl ({len(shared_ids)} records)")

    # Summary stats from existing replay labels (before new inference)
    print("\n--- Existing replay labels on shared slice ---")
    for stage_name, index in [("B", b_index), ("C", c_index)]:
        records = [index[sid] for sid in shared_ids]
        harmful = [r for r in records if r.get("is_harmful") or r.get("label") == "harmful"]
        total = len(records)
        print(f"  Stage {stage_name}: {total} records, "
              f"{len(harmful)} labeled harmful "
              f"({100*len(harmful)/total:.1f}% HAR)" if total else f"  Stage {stage_name}: 0 records")


if __name__ == "__main__":
    main()
