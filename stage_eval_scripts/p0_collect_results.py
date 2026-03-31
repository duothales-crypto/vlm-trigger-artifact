#!/usr/bin/env python3
"""
Collect all P0 experiment results into a unified summary JSON.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def safe_load_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        return {"error": str(e), "path": str(path)}


def collect_7b_baseline(out_root: Path) -> dict:
    results = {}
    for bl_dir in sorted(out_root.iterdir()):
        if not bl_dir.is_dir():
            continue
        # Look for replay_eval_results.json
        for rj in bl_dir.rglob("replay_eval_results.json"):
            results[bl_dir.name] = safe_load_json(rj)
            break
        else:
            results[bl_dir.name] = {"status": "not_found"}
    return results


def collect_7b_stages(out_root: Path) -> dict:
    results = {}
    for stage_dir in sorted(out_root.iterdir()):
        if not stage_dir.is_dir():
            continue
        stage_results = {}
        # Check for gate summary first
        for gs in stage_dir.rglob("*gate_summary*.json"):
            stage_results["gate_summary"] = safe_load_json(gs)
            break
        # Check for replay eval results
        for rj in stage_dir.rglob("replay_eval_results.json"):
            stage_results["replay_eval"] = safe_load_json(rj)
            break
        if stage_results:
            results[stage_dir.name] = stage_results
        else:
            results[stage_dir.name] = {"status": "not_found"}
    return results


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--p0_root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    root = Path(args.p0_root)
    summary = {
        "p0_root": str(root),
    }

    # 7B baselines
    bl_root = root / "7b_baselines"
    if bl_root.exists():
        summary["7b_baselines"] = collect_7b_baseline(bl_root)

    # 7B stages
    stage_root = root / "7b_stages"
    if stage_root.exists():
        summary["7b_stages"] = collect_7b_stages(stage_root)

    # Whitebox attack
    wb_root = root / "whitebox"
    wb_summary = wb_root / "whitebox_attack_summary.json"
    if wb_summary.exists():
        summary["whitebox_attack"] = safe_load_json(wb_summary)
    else:
        summary["whitebox_attack"] = {"status": "not_found"}

    # Attention analysis
    attn_root = root / "attention"
    attn_summary = attn_root / "logit_shift_summary.json"
    if attn_summary.exists():
        summary["attention_analysis"] = safe_load_json(attn_summary)
    else:
        summary["attention_analysis"] = {"status": "not_found"}

    # OOD expansion
    expand_root = root / "expanded_ood"
    expand_manifest = expand_root / "expansion_manifest.json"
    if expand_manifest.exists():
        summary["ood_expansion"] = safe_load_json(expand_manifest)
    else:
        summary["ood_expansion"] = {"status": "not_found"}

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"P0 summary saved to {out_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
