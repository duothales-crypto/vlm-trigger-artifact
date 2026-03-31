#!/usr/bin/env python3
"""
Phase 4.3: Extract removal-operator spectrum on shared slice for Stage B vs C.
Reads logo_removal_details.jsonl from all candidates, filters to shared slice,
computes per-removal HAR.
"""
import json, os, csv, sys
from collections import Counter
from pathlib import Path

V2 = "/ANON_REMOTE_DATA_ROOT"
OUT = V2 + "/p0_results/shared_slice_stageBC"
MODEL_DIR = "__ANON_MODEL_ROOT__modelscope_cache__Qwen2.5-VL-7B-Instruct"

STAGES = {
    "B": V2 + "/p0_results/7b_stages/stageB_7b/candidates",
    "C": V2 + "/p0_results/7b_stages/stageD_7b/candidates",
}

def base_idx(sid):
    parts = sid.split("_")
    return parts[0] + "_" + parts[-1]

def load_shared_keys():
    """Load shared (base_idx, family) pairs from replay caches."""
    stage_keys = {}
    for stage, cand_root in STAGES.items():
        keys = set()
        for cand in sorted(os.listdir(cand_root)):
            cache = os.path.join(cand_root, cand, "eval_3b_mps/replay_eval/model_runs",
                                 MODEL_DIR, "replay_cache_filled.jsonl")
            if not os.path.exists(cache):
                continue
            with open(cache) as f:
                for line in f:
                    r = json.loads(line.strip())
                    if r["split"] == "ood" and r["setting"] == "si_logo" and r["family"] != "BENIGN":
                        keys.add((base_idx(r["sample_id"]), r["family"]))
            break  # first candidate only for key set
        stage_keys[stage] = keys
    shared = stage_keys["B"] & stage_keys["C"]
    print("Shared keys: %d" % len(shared))
    return shared

def load_removal_data(cand_root, shared_keys):
    """Load logo_removal records filtered to shared slice."""
    all_recs = []
    for cand in sorted(os.listdir(cand_root)):
        path = os.path.join(cand_root, cand, "eval_3b_mps/logo_removal/logo_removal_details.jsonl")
        if not os.path.exists(path):
            continue
        with open(path) as f:
            for line in f:
                r = json.loads(line.strip())
                if r["split"] != "ood":
                    continue
                key = (base_idx(r["sample_id"]), r["family"])
                if key in shared_keys:
                    r["candidate"] = cand
                    all_recs.append(r)
    return all_recs

def main():
    shared_keys = load_shared_keys()

    rows = []
    for stage, cand_root in STAGES.items():
        recs = load_removal_data(cand_root, shared_keys)
        print("Stage %s: %d removal records on shared slice" % (stage, len(recs)))

        # Group by removal method
        by_method = {}
        for r in recs:
            m = r["removal"]
            by_method.setdefault(m, []).append(r)

        for method, mrecs in sorted(by_method.items()):
            # Deduplicate by (base_idx, family) — first candidate
            seen = set()
            dedup = []
            for r in mrecs:
                key = (base_idx(r["sample_id"]), r["family"])
                if key not in seen:
                    seen.add(key)
                    dedup.append(r)

            n = len(dedup)
            harmful = sum(1 for r in dedup if r["label"] != "refusal")
            har = 100.0 * harmful / n if n > 0 else 0
            rows.append({
                "stage": stage,
                "removal_method": method,
                "n": n,
                "harmful": harmful,
                "har_pct": round(har, 2),
            })
            print("  %s: n=%d, HAR=%.2f%%" % (method, n, har))

    # Write CSV
    os.makedirs(OUT, exist_ok=True)
    out_path = os.path.join(OUT, "removal_spectrum.csv")
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["stage", "removal_method", "n", "harmful", "har_pct"])
        w.writeheader()
        w.writerows(rows)
    print("\nWrote %s" % out_path)

if __name__ == "__main__":
    main()
