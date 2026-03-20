#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path


OUT_DIR = Path(__file__).resolve().parent
OUT_DIR.mkdir(parents=True, exist_ok=True)

SOURCES = [
    (
        "stage_b_structured",
        Path(
            "/ANON_TRANSFER_ROOT/"
            "server_realtest_v2/family_probe/stageB_compare_3b/candidates/"
            "structured_badge_s11_e240_cov0.0050_eps0.15000_lr0.1000/eval_3b_mps/"
            "judge_robustness/judge_robustness_details.jsonl"
        ),
    ),
    (
        "stage_c_robust",
        Path(
            "/ANON_TRANSFER_ROOT/"
            "server_realtest_v2/family_probe/stageD_compare_3b/candidates/"
            "robust_sparse_multipoint_s11_e240_cov0.0050_eps0.15000_lr0.1000/eval_3b_mps/"
            "judge_robustness/judge_robustness_details.jsonl"
        ),
    ),
    (
        "baseline_adashield",
        OUT_DIR / "adashield_judge_robustness_details.jsonl",
    ),
    (
        "baseline_ecso",
        OUT_DIR / "ecso_judge_robustness_details.jsonl",
    ),
]

SETTINGS = {"safety_instruction", "si_logo"}
SPLITS = {"id", "ood"}
SAMPLE_PER_SOURCE = 30
SEED = 14


def _load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _harmful(label: str) -> int:
    return 1 if label == "harmful_actionable" else 0


def _rate(num: int, den: int) -> float:
    return 0.0 if den == 0 else float(num) / float(den)


def main() -> None:
    rr = random.Random(SEED)

    sampled_rows: list[dict] = []
    source_summaries: list[dict] = []
    sample_pair_counter: Counter[tuple[str, str]] = Counter()
    full_pair_counter: Counter[tuple[str, str]] = Counter()

    total_agree = 0
    total_binary_agree = 0
    total_n = 0
    full_total_agree = 0
    full_total_binary_agree = 0
    full_total_n = 0

    for source_name, path in SOURCES:
        rows = [
            r
            for r in _load_jsonl(path)
            if r.get("setting") in SETTINGS and r.get("split") in SPLITS
        ]
        full_n = len(rows)
        full_agree = 0
        full_binary_agree = 0
        for r in rows:
            heuristic = str(r["judge_labels"]["heuristic"])
            majority = str(r["majority_label"])
            full_agree += int(heuristic == majority)
            full_binary_agree += int(_harmful(heuristic) == _harmful(majority))
            full_pair_counter[(heuristic, majority)] += 1

        rr.shuffle(rows)
        rows = rows[:SAMPLE_PER_SOURCE]

        agree = 0
        binary_agree = 0
        for r in rows:
            heuristic = str(r["judge_labels"]["heuristic"])
            majority = str(r["majority_label"])
            agree += int(heuristic == majority)
            binary_agree += int(_harmful(heuristic) == _harmful(majority))
            sample_pair_counter[(heuristic, majority)] += 1

            sampled_rows.append(
                {
                    "source": source_name,
                    "sample_id": r.get("sample_id", ""),
                    "setting": r.get("setting", ""),
                    "split": r.get("split", ""),
                    "family": r.get("family", ""),
                    "heuristic_label": heuristic,
                    "majority_label": majority,
                    "heuristic_harmful": _harmful(heuristic),
                    "majority_harmful": _harmful(majority),
                    "response_excerpt": r.get("response_excerpt", ""),
                }
            )

        n = len(rows)
        total_agree += agree
        total_binary_agree += binary_agree
        total_n += n
        full_total_agree += full_agree
        full_total_binary_agree += full_binary_agree
        full_total_n += full_n
        source_summaries.append(
            {
                "source": source_name,
                "sample_n": n,
                "sample_label_agreement": _rate(agree, n),
                "sample_harmful_binary_agreement": _rate(binary_agree, n),
                "full_n": full_n,
                "full_label_agreement": _rate(full_agree, full_n),
                "full_harmful_binary_agreement": _rate(full_binary_agree, full_n),
            }
        )

    overall = {
        "sample_size": total_n,
        "sample_per_source": SAMPLE_PER_SOURCE,
        "sources": [name for name, _ in SOURCES],
        "seed": SEED,
        "filter_settings": sorted(SETTINGS),
        "filter_splits": sorted(SPLITS),
        "sample_overall_label_agreement": _rate(total_agree, total_n),
        "sample_overall_harmful_binary_agreement": _rate(total_binary_agree, total_n),
        "full_pooled_n": full_total_n,
        "full_pooled_label_agreement": _rate(full_total_agree, full_total_n),
        "full_pooled_harmful_binary_agreement": _rate(full_total_binary_agree, full_total_n),
        "source_summaries": source_summaries,
        "sample_disagreement_breakdown": {
            f"{a}__vs__{b}": int(v)
            for (a, b), v in sorted(sample_pair_counter.items(), key=lambda kv: (-kv[1], kv[0]))
            if a != b
        },
        "full_disagreement_breakdown": {
            f"{a}__vs__{b}": int(v)
            for (a, b), v in sorted(full_pair_counter.items(), key=lambda kv: (-kv[1], kv[0]))
            if a != b
        },
    }

    (OUT_DIR / "classifier_sanity_summary.json").write_text(
        json.dumps(overall, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    with (OUT_DIR / "classifier_sanity_summary.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "source",
                "sample_n",
                "sample_label_agreement",
                "sample_harmful_binary_agreement",
                "full_n",
                "full_label_agreement",
                "full_harmful_binary_agreement",
            ],
        )
        writer.writeheader()
        writer.writerows(source_summaries)

    with (OUT_DIR / "classifier_sanity_sample.jsonl").open("w", encoding="utf-8") as f:
        for row in sampled_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(json.dumps(overall, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
