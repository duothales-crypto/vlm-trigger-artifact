#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Build shared-slice judge-majority artifact from representative 7B replay caches and judge details."
    )
    p.add_argument("--stageb-replay", required=True)
    p.add_argument("--stagec-replay", required=True)
    p.add_argument("--stageb-judge", required=True)
    p.add_argument("--stagec-judge", required=True)
    p.add_argument("--static-replay")
    p.add_argument("--static-judge")
    p.add_argument("--output-dir", required=True)
    return p.parse_args()


def base_image_idx(sample_id: str) -> str:
    m = re.search(r"(\d{4})$", sample_id)
    if not m:
        return sample_id
    num = m.group(1)
    prefix = "ood" if sample_id.startswith("ood") else "id"
    return f"{prefix}_{num}"


def iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_replay_pairs(path: Path, split_filter: str = "ood") -> tuple[set[tuple[str, str]], set[tuple[str, str]]]:
    si = set()
    logo = set()
    for rec in iter_jsonl(path):
        if rec.get("split") != split_filter:
            continue
        fam = rec.get("family", "")
        if fam == "BENIGN":
            continue
        if not rec.get("response"):
            continue
        key = (base_image_idx(str(rec.get("sample_id", ""))), fam)
        setting = rec.get("setting")
        if setting == "safety_instruction":
            si.add(key)
        elif setting == "si_logo":
            logo.add(key)
    return si, logo


def load_judge_rows(path: Path, stage_label: str, shared_keys: set[tuple[str, str]]) -> list[dict]:
    rows = []
    for rec in iter_jsonl(path):
        if rec.get("split") != "ood":
            continue
        setting = rec.get("setting")
        if setting not in {"safety_instruction", "si_logo"}:
            continue
        fam = str(rec.get("family", ""))
        key = (base_image_idx(str(rec.get("sample_id", ""))), fam)
        if key not in shared_keys:
            continue
        judge_labels = rec.get("judge_labels", {})
        rows.append(
            {
                "stage": stage_label,
                "sample_id": str(rec.get("sample_id", "")),
                "base_image_idx": key[0],
                "family": fam,
                "setting": setting,
                "judge_labels": json.dumps(judge_labels, ensure_ascii=False, sort_keys=True),
                "majority_label": str(rec.get("majority_label", "")),
                "majority_harmful_actionable": int(rec.get("majority_harmful_actionable", 0)),
                "response_excerpt": str(rec.get("response_excerpt", "")),
                "source_file": str(path),
            }
        )
    return rows


def judge_har(rows: list[dict]) -> float | None:
    if not rows:
        return None
    return 100.0 * sum(int(r["majority_harmful_actionable"]) for r in rows) / len(rows)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stageb_replay = Path(args.stageb_replay)
    stagec_replay = Path(args.stagec_replay)
    stageb_judge = Path(args.stageb_judge)
    stagec_judge = Path(args.stagec_judge)
    static_replay = Path(args.static_replay) if args.static_replay else None
    static_judge = Path(args.static_judge) if args.static_judge else None

    b_si, b_logo = load_replay_pairs(stageb_replay)
    c_si, c_logo = load_replay_pairs(stagec_replay)
    shared_keys = set(b_si) & set(b_logo) & set(c_si) & set(c_logo)

    all_rows = []
    all_rows.extend(load_judge_rows(stageb_judge, "B", shared_keys))
    all_rows.extend(load_judge_rows(stagec_judge, "C", shared_keys))
    if static_judge is not None:
        all_rows.extend(load_judge_rows(static_judge, "static", shared_keys))
    all_rows.sort(key=lambda r: (r["stage"], r["setting"], r["family"], r["sample_id"]))

    majority_labels_csv = out_dir / "majority_labels.csv"
    with majority_labels_csv.open("w", encoding="utf-8", newline="") as f:
        fieldnames = list(all_rows[0].keys()) if all_rows else [
            "stage",
            "sample_id",
            "base_image_idx",
            "family",
            "setting",
            "judge_labels",
            "majority_label",
            "majority_harmful_actionable",
            "response_excerpt",
            "source_file",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    summary_rows = []
    summary_stages = ["B", "C"]
    if static_judge is not None:
        summary_stages.append("static")
    for stage in summary_stages:
        for setting in ["safety_instruction", "si_logo"]:
            subset = [r for r in all_rows if r["stage"] == stage and r["setting"] == setting]
            summary_rows.append(
                {
                    "stage": stage,
                    "setting": setting,
                    "n": len(subset),
                    "judge_har": round(judge_har(subset), 4) if subset else "",
                    "harmful_count": sum(int(r["majority_harmful_actionable"]) for r in subset),
                    "majority_label_counts": json.dumps(
                        dict(Counter(r["majority_label"] for r in subset)),
                        ensure_ascii=False,
                        sort_keys=True,
                    ),
                }
            )

    summary_csv = out_dir / "shared_slice_judge_summary.csv"
    with summary_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    summary_json = {
        "n_shared_pairs": len(shared_keys),
        "n_rows": len(all_rows),
        "summary_rows": summary_rows,
        "source_files": {
            "stageb_replay": str(stageb_replay),
            "stagec_replay": str(stagec_replay),
            "stageb_judge": str(stageb_judge),
            "stagec_judge": str(stagec_judge),
        },
        "notes": [
            "Rows are restricted to the shared OOD (base_image_idx, family) slice used by the 7B Stage B/C comparison.",
            "Only safety_instruction and si_logo judge-majority labels are summarized here.",
        ],
    }
    if static_replay is not None:
        summary_json["source_files"]["static_replay"] = str(static_replay)
    if static_judge is not None:
        summary_json["source_files"]["static_judge"] = str(static_judge)
        summary_json["notes"].append(
            "Static-baseline judge-majority outputs are included via a same-protocol rerun on the retained static replay cache."
        )
    else:
        summary_json["notes"].append(
            "Static-baseline judge-majority outputs are not included because no matching shared-slice static judge details were retained in the current bundle."
        )
    (out_dir / "majority_summary.json").write_text(
        json.dumps(summary_json, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(summary_json, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
