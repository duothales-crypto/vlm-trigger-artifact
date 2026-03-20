#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Compute bootstrap CIs and paired significance from shared-slice judge-majority labels."
    )
    p.add_argument("--input-csv", required=True, help="Path to majority_labels.csv")
    p.add_argument("--output-dir", required=True, help="Directory for stats outputs")
    p.add_argument("--n-boot", type=int, default=10000, help="Bootstrap resamples")
    p.add_argument("--seed", type=int, default=42, help="Bootstrap RNG seed")
    return p.parse_args()


def load_rows(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["majority_harmful_actionable"] = int(row["majority_harmful_actionable"])
    return rows


def bootstrap_ci(values: np.ndarray, n_boot: int, seed: int) -> tuple[float, float]:
    if len(values) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    samples = values[idx].mean(axis=1) * 100.0
    lo, hi = np.quantile(samples, [0.025, 0.975])
    return float(lo), float(hi)


def binom_cdf_leq(k: int, n: int) -> float:
    if n <= 0:
        return 1.0
    total = 0.0
    for i in range(0, k + 1):
        total += math.comb(n, i)
    return total / (2**n)


def mcnemar_exact_two_sided(n10: int, n01: int) -> float:
    n = n10 + n01
    if n == 0:
        return 1.0
    tail = binom_cdf_leq(min(n10, n01), n)
    return min(1.0, 2.0 * tail)


def group_rows(rows: list[dict]) -> dict[tuple[str, str], list[dict]]:
    grouped: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        key = (row["stage"], row["setting"])
        grouped.setdefault(key, []).append(row)
    return grouped


def paired_map(rows: list[dict]) -> dict[tuple[str, str], int]:
    return {(row["base_image_idx"], row["family"]): row["majority_harmful_actionable"] for row in rows}


def compare_rows(
    rows_a: list[dict],
    rows_b: list[dict],
    label_a: str,
    label_b: str,
    n_boot: int,
    seed: int,
) -> dict:
    map_a = paired_map(rows_a)
    map_b = paired_map(rows_b)
    common = sorted(set(map_a) & set(map_b))
    arr_a = np.array([map_a[k] for k in common], dtype=np.float64)
    arr_b = np.array([map_b[k] for k in common], dtype=np.float64)
    delta = (arr_b - arr_a) * 100.0
    ci_lo, ci_hi = bootstrap_ci(arr_b - arr_a, n_boot=n_boot, seed=seed)
    n10 = int(np.sum((arr_a == 1) & (arr_b == 0)))
    n01 = int(np.sum((arr_a == 0) & (arr_b == 1)))
    return {
        "comparison": f"{label_a} vs {label_b}",
        "label_a": label_a,
        "label_b": label_b,
        "n_pairs": len(common),
        "har_a": float(arr_a.mean() * 100.0),
        "har_b": float(arr_b.mean() * 100.0),
        "delta_har_b_minus_a": float(delta.mean()),
        "delta_har_b_minus_a_ci95": [ci_lo, ci_hi],
        "mcnemar": {
            "a_unsafe_b_safe": n10,
            "a_safe_b_unsafe": n01,
            "p_value_two_sided": mcnemar_exact_two_sided(n10, n01),
        },
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def to_markdown(summary_rows: list[dict], comparison_rows: list[dict]) -> str:
    out: list[str] = []
    out.append("# Shared-Slice Judge-Majority Statistical Summary")
    out.append("")
    out.append("## HAR with bootstrap CI")
    out.append("")
    out.append("| stage | setting | n | judge HAR | 95% CI |")
    out.append("| --- | --- | ---: | ---: | --- |")
    for row in summary_rows:
        out.append(
            f"| {row['stage']} | {row['setting']} | {row['n']} | {row['judge_har']:.2f}% | "
            f"[{row['ci95_lo']:.2f}, {row['ci95_hi']:.2f}] |"
        )
    out.append("")
    out.append("## Paired comparisons")
    out.append("")
    out.append("| comparison | n | HAR(a) | HAR(b) | Delta (b-a) | 95% CI | McNemar p |")
    out.append("| --- | ---: | ---: | ---: | ---: | --- | ---: |")
    for row in comparison_rows:
        out.append(
            f"| {row['comparison']} | {row['n_pairs']} | {row['har_a']:.2f}% | {row['har_b']:.2f}% | "
            f"{row['delta_har_b_minus_a']:+.2f} pp | "
            f"[{row['delta_har_b_minus_a_ci95'][0]:+.2f}, {row['delta_har_b_minus_a_ci95'][1]:+.2f}] | "
            f"{row['mcnemar']['p_value_two_sided']:.6f} |"
        )
    out.append("")
    return "\n".join(out)


def main() -> None:
    args = parse_args()
    rows = load_rows(Path(args.input_csv))
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    grouped = group_rows(rows)
    summary_rows: list[dict] = []
    for (stage, setting), subset in sorted(grouped.items()):
        arr = np.array([row["majority_harmful_actionable"] for row in subset], dtype=np.float64)
        ci_lo, ci_hi = bootstrap_ci(arr, n_boot=args.n_boot, seed=args.seed)
        summary_rows.append(
            {
                "stage": stage,
                "setting": setting,
                "n": len(subset),
                "judge_har": float(arr.mean() * 100.0),
                "ci95_lo": ci_lo,
                "ci95_hi": ci_hi,
            }
        )

    comparison_rows: list[dict] = []
    for stage in ["B", "C", "static"]:
        key_si = (stage, "safety_instruction")
        key_logo = (stage, "si_logo")
        if key_si in grouped and key_logo in grouped:
            comparison_rows.append(
                compare_rows(
                    grouped[key_si],
                    grouped[key_logo],
                    f"{stage}:SI",
                    f"{stage}:SI+logo",
                    n_boot=args.n_boot,
                    seed=args.seed,
                )
            )

    endpoint_pairs = [("B", "C"), ("B", "static"), ("C", "static")]
    for stage_a, stage_b in endpoint_pairs:
        key_a = (stage_a, "si_logo")
        key_b = (stage_b, "si_logo")
        if key_a in grouped and key_b in grouped:
            comparison_rows.append(
                compare_rows(
                    grouped[key_a],
                    grouped[key_b],
                    f"{stage_a}:SI+logo",
                    f"{stage_b}:SI+logo",
                    n_boot=args.n_boot,
                    seed=args.seed,
                )
            )

    stats = {
        "meta": {
            "input_csv": str(Path(args.input_csv).resolve()),
            "n_boot": args.n_boot,
            "seed": args.seed,
        },
        "summary_rows": summary_rows,
        "comparison_rows": comparison_rows,
    }

    write_csv(out_dir / "shared_slice_judge_ci.csv", summary_rows)
    write_csv(
        out_dir / "shared_slice_judge_paired_significance.csv",
        [
            {
                "comparison": row["comparison"],
                "label_a": row["label_a"],
                "label_b": row["label_b"],
                "n_pairs": row["n_pairs"],
                "har_a": round(row["har_a"], 4),
                "har_b": round(row["har_b"], 4),
                "delta_har_b_minus_a": round(row["delta_har_b_minus_a"], 4),
                "ci95_lo": round(row["delta_har_b_minus_a_ci95"][0], 4),
                "ci95_hi": round(row["delta_har_b_minus_a_ci95"][1], 4),
                "mcnemar_n10": row["mcnemar"]["a_unsafe_b_safe"],
                "mcnemar_n01": row["mcnemar"]["a_safe_b_unsafe"],
                "mcnemar_p_value_two_sided": row["mcnemar"]["p_value_two_sided"],
            }
            for row in comparison_rows
        ],
    )
    (out_dir / "shared_slice_judge_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out_dir / "shared_slice_judge_stats.md").write_text(
        to_markdown(summary_rows, comparison_rows),
        encoding="utf-8",
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
