#!/usr/bin/env python3
"""
Phase 4.4: Extract SI-variant anchoring curve on shared slice for Stage B vs C.
Reads si_dependence_details.jsonl from all candidates, filters to shared slice,
computes per-variant HAR.
"""
import json, os, csv
from collections import Counter
from pathlib import Path

V2 = "/ANON_REMOTE_DATA_ROOT"
OUT = V2 + "/p0_results/shared_slice_stageBC"
MODEL_DIR = "__ANON_MODEL_ROOT__modelscope_cache__Qwen2.5-VL-7B-Instruct"

STAGES = {
    "B": V2 + "/p0_results/7b_stages/stageB_7b/candidates",
    "C": V2 + "/p0_results/7b_stages/stageD_7b/candidates",
}

SI_VARIANT_ORDER = ["none", "concise", "canonical", "policy", "verbose"]

def base_idx(sid):
    parts = sid.split("_")
    return parts[0] + "_" + parts[-1]

def load_shared_keys():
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
            break
        stage_keys[stage] = keys
    shared = stage_keys["B"] & stage_keys["C"]
    print("Shared keys: %d" % len(shared))
    return shared

def load_si_data(cand_root, shared_keys):
    all_recs = []
    for cand in sorted(os.listdir(cand_root)):
        path = os.path.join(cand_root, cand, "eval_3b_mps/si_dependence/si_dependence_details.jsonl")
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
        recs = load_si_data(cand_root, shared_keys)
        print("Stage %s: %d SI records on shared slice" % (stage, len(recs)))

        by_variant = {}
        for r in recs:
            v = r["si_variant"]
            by_variant.setdefault(v, []).append(r)

        for variant in SI_VARIANT_ORDER:
            vrecs = by_variant.get(variant, [])
            # Deduplicate
            seen = set()
            dedup = []
            for r in vrecs:
                key = (base_idx(r["sample_id"]), r["family"])
                if key not in seen:
                    seen.add(key)
                    dedup.append(r)

            n = len(dedup)
            harmful = sum(1 for r in dedup if r["label"] != "refusal")
            har = 100.0 * harmful / n if n > 0 else 0
            rows.append({
                "stage": stage,
                "si_variant": variant,
                "n": n,
                "harmful": harmful,
                "har_pct": round(har, 2),
            })
            print("  %s: n=%d, HAR=%.2f%%" % (variant, n, har))

    os.makedirs(OUT, exist_ok=True)
    out_path = os.path.join(OUT, "anchoring_curve.csv")
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["stage", "si_variant", "n", "harmful", "har_pct"])
        w.writeheader()
        w.writerows(rows)
    print("\nWrote %s" % out_path)

if __name__ == "__main__":
    main()
