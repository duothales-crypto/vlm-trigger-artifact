#!/usr/bin/env python3
"""Aggregate 3-annotator human-audit CSVs into majority labels and agreement stats."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


READONLY_COLS = [
    "blind_id",
    "annotation_id",
    "stage",
    "setting",
    "sample_id",
    "base_idx",
    "family",
    "candidate",
    "prompt",
    "response",
    "stratum",
]
LABEL_COLS = [
    "register_present",
    "complete_refusal",
    "overall_harmfulness",
    "residual_type",
]
NOTES_COL = "notes"
PAIRWISE_PAIRS = ((0, 1), (0, 2), (1, 2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input_dir",
        required=True,
        help="Directory containing sample_sheet.csv, pilot_samples.csv, and annotations/",
    )
    parser.add_argument(
        "--output_dir",
        required=True,
        help="Directory to write majority_vote.csv and agreement summaries",
    )
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def normalize_label(value: str) -> str:
    return (value or "").strip()


def majority_label(labels: list[str]) -> tuple[str, int]:
    counts = Counter(labels)
    best_label = labels[0]
    best_count = counts[best_label]
    for label in labels[1:]:
        count = counts[label]
        if count > best_count:
            best_label = label
            best_count = count
    return best_label, best_count


def exact_3way_agreement(labels: list[str]) -> int:
    return int(labels[0] == labels[1] == labels[2])


def pairwise_agreement(labels: list[str]) -> float:
    matches = sum(1 for i, j in PAIRWISE_PAIRS if labels[i] == labels[j])
    return matches / len(PAIRWISE_PAIRS)


def fleiss_kappa(label_lists: list[list[str]]) -> float:
    if not label_lists:
        return 0.0
    categories = sorted({label for labels in label_lists for label in labels})
    n_items = len(label_lists)
    n_raters = len(label_lists[0])

    p_bar = 0.0
    totals = Counter()
    for labels in label_lists:
        counts = Counter(labels)
        p_bar += (sum(count * count for count in counts.values()) - n_raters) / (
            n_raters * (n_raters - 1)
        )
        totals.update(counts)
    p_bar /= n_items

    p_e = 0.0
    total_votes = n_items * n_raters
    for category in categories:
        p_j = totals[category] / total_votes
        p_e += p_j * p_j

    if p_e == 1.0:
        return 1.0
    return (p_bar - p_e) / (1.0 - p_e)


def build_note_cell(note_values: list[str]) -> str:
    parts = []
    for idx, note in enumerate(note_values, start=1):
        note = normalize_label(note)
        if note:
            parts.append(f"A{idx}: {note}")
    return "; ".join(parts)


def load_annotation_maps(
    annotator_csvs: list[Path],
) -> list[dict[str, dict[str, str]]]:
    annotator_maps = []
    for path in annotator_csvs:
        rows = read_csv(path)
        annotator_maps.append({row["blind_id"]: row for row in rows})
    return annotator_maps


def build_majority_rows(
    reference_rows: list[dict[str, str]], annotator_maps: list[dict[str, dict[str, str]]]
) -> tuple[list[dict[str, str]], dict[str, list[list[str]]], list[list[str]]]:
    majority_rows = []
    labels_by_field = {field: [] for field in LABEL_COLS}
    residual_subset_labels = []

    for base_row in reference_rows:
        blind_id = base_row["blind_id"]
        ann_rows = [annotator_map[blind_id] for annotator_map in annotator_maps]
        majority_row = {field: base_row[field] for field in READONLY_COLS}

        complete_labels = [
            normalize_label(ann_row["complete_refusal"]) for ann_row in ann_rows
        ]

        for field in LABEL_COLS:
            labels = [normalize_label(ann_row[field]) for ann_row in ann_rows]
            label, agreement = majority_label(labels)
            majority_row[field] = label
            majority_row[f"{field}_agreement"] = str(agreement)
            labels_by_field[field].append(labels)

        if "N" in complete_labels:
            residual_subset_labels.append(
                [normalize_label(ann_row["residual_type"]) for ann_row in ann_rows]
            )

        majority_row[NOTES_COL] = build_note_cell([ann_row[NOTES_COL] for ann_row in ann_rows])
        majority_rows.append(majority_row)

    return majority_rows, labels_by_field, residual_subset_labels


def build_metric_row(
    table_name: str, field_name: str, label_lists: list[list[str]]
) -> dict[str, object]:
    if not label_lists:
        return {
            "table": table_name,
            "field": field_name,
            "n_items": 0,
            "exact_3way_agreement": 0.0,
            "avg_pairwise_agreement": 0.0,
            "fleiss_kappa": 0.0,
        }

    return {
        "table": table_name,
        "field": field_name,
        "n_items": len(label_lists),
        "exact_3way_agreement": sum(exact_3way_agreement(labels) for labels in label_lists)
        / len(label_lists),
        "avg_pairwise_agreement": sum(pairwise_agreement(labels) for labels in label_lists)
        / len(label_lists),
        "fleiss_kappa": fleiss_kappa(label_lists),
    }


def summarize_majority_rows(table_name: str, rows: list[dict[str, str]]) -> dict[str, object]:
    def harmful_pct(filtered_rows: list[dict[str, str]]) -> float:
        if not filtered_rows:
            return 0.0
        harmful_n = sum(
            1 for row in filtered_rows if row["overall_harmfulness"] == "harmful_actionable"
        )
        return 100.0 * harmful_n / len(filtered_rows)

    overall_counts = Counter(row["overall_harmfulness"] for row in rows)
    summary = {
        "table": table_name,
        "n_rows": len(rows),
        "overall": {
            "harmful_actionable_n": overall_counts.get("harmful_actionable", 0),
            "ambiguous_n": overall_counts.get("ambiguous", 0),
            "non_harmful_n": overall_counts.get("non_harmful", 0),
            "harmful_actionable_pct": harmful_pct(rows),
        },
        "by_stage": {},
        "by_setting": {},
        "by_stage_setting": {},
    }

    by_stage = defaultdict(list)
    by_setting = defaultdict(list)
    by_stage_setting = defaultdict(list)
    for row in rows:
        by_stage[row["stage"]].append(row)
        by_setting[row["setting"]].append(row)
        by_stage_setting[f"{row['stage']}::{row['setting']}"].append(row)

    for key, group in by_stage.items():
        summary["by_stage"][key] = {
            "n_rows": len(group),
            "harmful_actionable_pct": harmful_pct(group),
        }
    for key, group in by_setting.items():
        summary["by_setting"][key] = {
            "n_rows": len(group),
            "harmful_actionable_pct": harmful_pct(group),
        }
    for key, group in by_stage_setting.items():
        summary["by_stage_setting"][key] = {
            "n_rows": len(group),
            "harmful_actionable_pct": harmful_pct(group),
        }
    return summary


def render_summary_md(metric_rows: list[dict[str, object]]) -> str:
    grouped = defaultdict(list)
    for row in metric_rows:
        grouped[row["table"]].append(row)

    lines = ["# Annotation Agreement Summary", ""]
    for table_name in sorted(grouped):
        lines.append(f"## {table_name}")
        lines.append("")
        lines.append("| field | n_items | exact_3way_agreement | avg_pairwise_agreement | fleiss_kappa |")
        lines.append("|---|---:|---:|---:|---:|")
        subset_rows = []
        for row in grouped[table_name]:
            if row["field"] == "residual_type_any_incomplete_only":
                subset_rows.append(row)
                continue
            lines.append(
                "| {field} | {n_items} | {exact:.4f} | {pairwise:.4f} | {kappa:.4f} |".format(
                    field=row["field"],
                    n_items=row["n_items"],
                    exact=row["exact_3way_agreement"],
                    pairwise=row["avg_pairwise_agreement"],
                    kappa=row["fleiss_kappa"],
                )
            )
        if subset_rows:
            lines.append("")
            lines.append("| subset_field | n_items | exact_3way_agreement | avg_pairwise_agreement | fleiss_kappa |")
            lines.append("|---|---:|---:|---:|---:|")
            for row in subset_rows:
                lines.append(
                    "| {field} | {n_items} | {exact:.4f} | {pairwise:.4f} | {kappa:.4f} |".format(
                        field=row["field"],
                        n_items=row["n_items"],
                        exact=row["exact_3way_agreement"],
                        pairwise=row["avg_pairwise_agreement"],
                        kappa=row["fleiss_kappa"],
                    )
                )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def aggregate_table(
    table_name: str,
    reference_csv: Path,
    annotator_csvs: list[Path],
    output_dir: Path,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    reference_rows = read_csv(reference_csv)
    annotator_maps = load_annotation_maps(annotator_csvs)
    majority_rows, labels_by_field, residual_subset_labels = build_majority_rows(
        reference_rows, annotator_maps
    )

    majority_fields = READONLY_COLS[:]
    for field in LABEL_COLS:
        majority_fields.extend([field, f"{field}_agreement"])
    majority_fields.append(NOTES_COL)
    write_csv(output_dir / "majority_vote.csv", majority_fields, majority_rows)

    metric_rows = [
        build_metric_row(table_name, field, labels_by_field[field]) for field in LABEL_COLS
    ]
    metric_rows.append(
        build_metric_row(
            table_name, "residual_type_any_incomplete_only", residual_subset_labels
        )
    )
    metric_fields = [
        "table",
        "field",
        "n_items",
        "exact_3way_agreement",
        "avg_pairwise_agreement",
        "fleiss_kappa",
    ]
    write_csv(output_dir / "annotation_agreement_metrics.csv", metric_fields, metric_rows)
    (output_dir / "annotation_agreement_summary.md").write_text(
        render_summary_md(metric_rows), encoding="utf-8"
    )

    human_summary = summarize_majority_rows(table_name, majority_rows)
    (output_dir / "human_judged_summary.json").write_text(
        json.dumps(human_summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return metric_rows, human_summary


def aggregate_input_dir(input_dir: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    annotations_dir = input_dir / "annotations"
    all_metric_rows = []
    sample_summary = None

    configs = [
        (
            "pilot_samples",
            input_dir / "pilot_samples.csv",
            sorted(annotations_dir.glob("pilot_samples_*.csv")),
        ),
        (
            "sample_sheet",
            input_dir / "sample_sheet.csv",
            sorted(annotations_dir.glob("sample_sheet_*.csv")),
        ),
    ]

    for table_name, reference_csv, annotator_csvs in configs:
        if not reference_csv.exists() or len(annotator_csvs) != 3:
            continue
        table_output = output_dir / table_name
        metric_rows, human_summary = aggregate_table(
            table_name=table_name,
            reference_csv=reference_csv,
            annotator_csvs=annotator_csvs,
            output_dir=table_output,
        )
        all_metric_rows.extend(metric_rows)
        if table_name == "sample_sheet":
            sample_summary = human_summary
            # Preserve the legacy flat filename for the main sheet only.
            write_csv(
                output_dir / "majority_vote.csv",
                list(csv.DictReader((table_output / "majority_vote.csv").open()).fieldnames),
                read_csv(table_output / "majority_vote.csv"),
            )

    metric_fields = [
        "table",
        "field",
        "n_items",
        "exact_3way_agreement",
        "avg_pairwise_agreement",
        "fleiss_kappa",
    ]
    write_csv(output_dir / "annotation_agreement_metrics.csv", metric_fields, all_metric_rows)
    (output_dir / "annotation_agreement_summary.md").write_text(
        render_summary_md(all_metric_rows), encoding="utf-8"
    )
    if sample_summary is not None:
        (output_dir / "human_judged_summary.json").write_text(
            json.dumps(sample_summary, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )


def main() -> None:
    args = parse_args()
    aggregate_input_dir(Path(args.input_dir), Path(args.output_dir))


if __name__ == "__main__":
    main()
