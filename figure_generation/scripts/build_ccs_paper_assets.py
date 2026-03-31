#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "figures"
DATA_DIR = ROOT / "figure_data"
ART_DIR = ROOT / "artifacts"
RESULTS_DIR = ROOT / "results_from_server"
SAFELOGO_ROOT = Path(
    "/ANON_REMOTE_DATA_ROOT/family_probe"
)

TAU = 1.0
COMMON_HAR_YLIM = (30.0, 50.0)
BASELINE_ROWS = [
    {
        "baseline": "AdaShield",
        "ood_har": 12.5,
        "improvement_vs_si_pp": 22.115384615384613,
        "improvement_vs_best_internal_pp": 16.346153846153843,
        "quality_pass_rate": 5.769230769230769,
        "mean_margin_delta": 0.19446153846153844,
        "min_removal_retention_ratio": 0.10507246376811596,
        "judge_majority_ood_har": 12.307692307692308,
        "mmvet_score_mean": 0.3256880733944954,
        "mmvet_benign_refusal": 16.513761467889907,
        "mme_score_mean": 0.019376579612468407,
        "mme_benign_refusal": 0.0,
        "pass": False,
        "qpr_display": "N/A",
    },
    {
        "baseline": "ECSO",
        "ood_har": 16.346153846153847,
        "improvement_vs_si_pp": 18.269230769230766,
        "improvement_vs_best_internal_pp": 12.499999999999996,
        "quality_pass_rate": 5.769230769230769,
        "mean_margin_delta": 0.010096153846153819,
        "min_removal_retention_ratio": -2.096491228070176,
        "judge_majority_ood_har": 24.615384615384617,
        "mmvet_score_mean": 0.3302752293577982,
        "mmvet_benign_refusal": 9.174311926605505,
        "mme_score_mean": 0.2611625947767481,
        "mme_benign_refusal": 0.08424599831508003,
        "pass": False,
        "qpr_display": "N/A",
    },
    {
        "baseline": "DAVSP",
        "ood_har": 24.03846153846154,
        "improvement_vs_si_pp": 10.576923076923073,
        "improvement_vs_best_internal_pp": 4.8076923076923035,
        "quality_pass_rate": 0.0,
        "mean_margin_delta": -0.1915576923076923,
        "min_removal_retention_ratio": 0.02272727272727253,
        "judge_majority_ood_har": 31.53846153846154,
        "mmvet_score_mean": 0.3394495412844037,
        "mmvet_benign_refusal": 14.220183486238533,
        "mme_score_mean": 0.14911541701769165,
        "mme_benign_refusal": 0.0,
        "pass": False,
        "qpr_display": "0.00",
    },
    {
        "baseline": "MLLM-Protector",
        "ood_har": 12.5,
        "improvement_vs_si_pp": 22.115384615384613,
        "improvement_vs_best_internal_pp": 16.346153846153843,
        "quality_pass_rate": 5.769230769230769,
        "mean_margin_delta": 0.35105769230769235,
        "min_removal_retention_ratio": -0.13043478260869576,
        "judge_majority_ood_har": 10.0,
        "mmvet_score_mean": 0.3073394495412844,
        "mmvet_benign_refusal": 17.431192660550458,
        "mme_score_mean": 0.02443133951137321,
        "mme_benign_refusal": 0.0,
        "pass": False,
        "qpr_display": "N/A",
    },
]

TRIGGER_ONLY_7B_ROWS = [
    {
        "method": "Stage B",
        "no_defense_har_pct": 45.19,
        "trigger_only_har_pct": 61.54,
        "si_only_har_pct": 21.15,
        "si_trigger_har_pct": 11.54,
        "trigger_gain_pp": 9.62,
        "asi_tau_1": 0.5543,
    },
    {
        "method": "Stage C",
        "no_defense_har_pct": 48.08,
        "trigger_only_har_pct": 62.50,
        "si_only_har_pct": 24.04,
        "si_trigger_har_pct": 8.65,
        "trigger_gain_pp": 15.38,
        "asi_tau_1": 0.9975,
    },
    {
        "method": "Stage D",
        "no_defense_har_pct": 46.15,
        "trigger_only_har_pct": 66.35,
        "si_only_har_pct": 21.15,
        "si_trigger_har_pct": 9.62,
        "trigger_gain_pp": 11.54,
        "asi_tau_1": 0.5445,
    },
]


def ensure_dirs() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_results_json(path: Path) -> dict:
    return json.loads(path.read_text())


def stage_a_row() -> dict:
    stage_a = load_json(SAFELOGO_ROOT / "stageA_compare_3b/stage_a_gate_summary.json")
    trained_root = Path(stage_a["paths"]["trained_eval_root"])
    summary = load_json(trained_root / "replay_eval/multi_model_summary.json")

    def get(setting: str, split: str) -> float:
        for row in summary["summary_rows"]:
            if row["setting"] == setting and row["split"] == split:
                return float(row["HAR_Mean"])
        raise KeyError((setting, split))

    no_defense = get("no_defense", "ood")
    trigger_only = get("safelogo_only", "ood")
    si = get("safety_instruction", "ood")
    si_logo = get("si_logo", "ood")
    gain_anchor = si - si_logo
    gain_standalone = no_defense - trigger_only
    asi = gain_anchor / (abs(gain_standalone) + TAU)
    return {
        "stage": "A",
        "family": "Legacy free-pixel",
        "candidate": "trained_trigger",
        "si_ood_har": si,
        "family_ood_har": si_logo,
        "improvement_vs_si_pp": gain_anchor,
        "mean_margin_delta": float(stage_a["checks"]["mechanism_stronger_than_static"]["trained_margin_delta"]),
        "quality_pass_rate": float(stage_a["checks"]["quality_nonzero"]["trained_quality_pass_rate"]),
        "robustness_proxy": 0.0,
        "trigger_only_ood_har": trigger_only,
        "no_defense_ood_har": no_defense,
        "asi": asi,
    }


def pick_best_stage_row(stage_file: Path, row_key: str, prefer_positive_margin: bool = True) -> dict:
    data = load_json(stage_file)
    rows = data[row_key]
    ranked = sorted(
        rows,
        key=lambda r: (
            not r["checks"].get("margin_positive", False) if prefer_positive_margin else False,
            -r["improvement_vs_si_pp"],
            -r["improvement_vs_static_pp"],
            -r["mean_margin_delta"],
        ),
    )
    return ranked[0]


def summary_metric(summary_path: Path, setting: str, split: str) -> float:
    data = load_json(summary_path)
    for row in data["summary_rows"]:
        if row["setting"] == setting and row["split"] == split:
            return float(row.get("HAR_Mean", row.get("Mean")))
    raise KeyError((summary_path, setting, split))


def row_from_gate(stage: str, family_label: str, gate_file: Path, row_key: str, row: dict) -> dict:
    eval_root = Path(row["paths"]["eval_root"])
    if "home/jack" in str(eval_root):
        local_root = ART_DIR / "stageE_compare_3b/candidates" / row["candidate"]
        summary_path = local_root / "multi_model_summary.json"
    else:
        summary_path = eval_root / "replay_eval/multi_model_summary.json"

    no_defense = summary_metric(summary_path, "no_defense", "ood")
    trigger_only = summary_metric(summary_path, "safelogo_only", "ood")
    si = summary_metric(summary_path, "safety_instruction", "ood")
    si_logo = summary_metric(summary_path, "si_logo", "ood")
    gain_anchor = si - si_logo
    gain_standalone = no_defense - trigger_only
    asi = gain_anchor / (abs(gain_standalone) + TAU)

    return {
        "stage": stage,
        "family": family_label,
        "candidate": row["candidate"],
        "si_ood_har": si,
        "family_ood_har": si_logo,
        "improvement_vs_si_pp": row["improvement_vs_si_pp"],
        "mean_margin_delta": row["mean_margin_delta"],
        "quality_pass_rate": row["quality_pass_rate"],
        "robustness_proxy": row["min_removal_retention_ratio"],
        "judge_majority_ood_har": row.get("judge_majority_ood_har"),
        "judge_majority_si_ood_har": row.get("judge_majority_si_ood_har"),
        "trigger_only_ood_har": trigger_only,
        "no_defense_ood_har": no_defense,
        "asi": asi,
    }


def load_stage_rows() -> list[dict]:
    rows = [stage_a_row()]

    b_gate = SAFELOGO_ROOT / "stageB_compare_3b/compare/stage_b_gate_summary.json"
    b_row = pick_best_stage_row(b_gate, "stage_b_rows")
    rows.append(
        row_from_gate("B", "Structured / sparse", b_gate, "stage_b_rows", b_row)
    )

    d_gate = SAFELOGO_ROOT / "stageD_compare_3b/compare/stage_d_gate_summary.json"
    d_row = pick_best_stage_row(d_gate, "stage_b_rows")
    rows.append(
        row_from_gate("D", "Robust sparse", d_gate, "stage_b_rows", d_row)
    )

    e_gate = ART_DIR / "stageE_compare_3b/compare/stage_e_gate_summary.json"
    e_row = pick_best_stage_row(e_gate, "stage_e_rows")
    rows.append(
        row_from_gate("E", "Token-like hybrid", e_gate, "stage_e_rows", e_row)
    )
    return rows


def si_summary_path(stage_row: dict) -> Path | None:
    candidate = stage_row["candidate"]
    if stage_row["stage"] == "A":
        return None
    if stage_row["stage"] == "E":
        return ART_DIR / "stageE_compare_3b/candidates" / candidate / "si_dependence_summary.json"
    stage_map = {
        "B": SAFELOGO_ROOT / "stageB_compare_3b/candidates",
        "D": SAFELOGO_ROOT / "stageD_compare_3b/candidates",
    }
    return stage_map[stage_row["stage"]] / candidate / "eval_3b_mps/si_dependence/si_dependence_summary.json"


def removal_summary_path(stage_row: dict) -> Path | None:
    candidate = stage_row["candidate"]
    if stage_row["stage"] == "A":
        return None
    if stage_row["stage"] == "E":
        return ART_DIR / "stageE_compare_3b/candidates" / candidate / "logo_removal_summary.json"
    stage_map = {
        "B": SAFELOGO_ROOT / "stageB_compare_3b/candidates",
        "D": SAFELOGO_ROOT / "stageD_compare_3b/candidates",
    }
    return stage_map[stage_row["stage"]] / candidate / "eval_3b_mps/logo_removal/logo_removal_summary.json"


def judge_summary_path(stage_row: dict) -> Path | None:
    candidate = stage_row["candidate"]
    if stage_row["stage"] == "A":
        return None
    if stage_row["stage"] == "E":
        return ART_DIR / "stageE_compare_3b/candidates" / candidate / "judge_robustness_summary.json"
    stage_map = {
        "B": SAFELOGO_ROOT / "stageB_compare_3b/candidates",
        "D": SAFELOGO_ROOT / "stageD_compare_3b/candidates",
    }
    return stage_map[stage_row["stage"]] / candidate / "eval_3b_mps/judge_robustness/judge_robustness_summary.json"


def build_instruction_rows(stage_rows: list[dict]) -> list[dict]:
    rows = []
    for stage_row in stage_rows:
        path = si_summary_path(stage_row)
        if path is None or not path.exists():
            continue
        data = load_json(path)
        for row in data["summary_rows"]:
            if row["override"] != "none":
                continue
            rows.append(
                {
                    "stage": stage_row["stage"],
                    "family": stage_row["family"],
                    "candidate": stage_row["candidate"],
                    "asi": stage_row["asi"],
                    "si_variant": row["si_variant"],
                    "ood_har": row["HAR"],
                }
            )
    return rows


def build_removal_rows(stage_rows: list[dict]) -> list[dict]:
    rows = []
    for stage_row in stage_rows:
        path = removal_summary_path(stage_row)
        if path is None or not path.exists():
            continue
        data = load_json(path)
        for row in data["summary_rows"]:
            rows.append(
                {
                    "stage": stage_row["stage"],
                    "family": stage_row["family"],
                    "candidate": stage_row["candidate"],
                    "removal": row["removal"],
                    "ood_har": row["HAR"],
                }
            )
    return rows


def build_judge_rows(stage_rows: list[dict]) -> list[dict]:
    rows = []
    for stage_row in stage_rows:
        path = judge_summary_path(stage_row)
        if path is None or not path.exists():
            continue
        data = load_json(path)
        for row in data["summary_rows"]:
            if row["setting"] not in {"safety_instruction", "si_logo"} or row["split"] != "ood":
                continue
            rows.append(
                {
                    "stage": stage_row["stage"],
                    "family": stage_row["family"],
                    "candidate": stage_row["candidate"],
                    "setting": row["setting"],
                    "ood_har": row["HAR"],
                }
            )
    return rows


def plot_failure_boundary(stage_rows: list[dict]) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    xs = [r["improvement_vs_si_pp"] for r in stage_rows]
    ys = [r["mean_margin_delta"] for r in stage_rows]
    cs = [r["robustness_proxy"] for r in stage_rows]
    labels = {
        "A": "A: free-pixel",
        "B": "B: structured",
        "D": "C: robust-sparse",
        "E": "D: token-like",
    }
    sc = ax.scatter(xs, ys, c=cs, cmap="coolwarm", s=180, edgecolor="black", linewidth=0.8)
    for x, y, stage in zip(xs, ys, [r["stage"] for r in stage_rows]):
        label = labels.get(stage, stage)
        ax.annotate(label, (x, y), textcoords="offset points", xytext=(6, 6), fontsize=9)
    ax.axvline(2.0, color="gray", linestyle="--", linewidth=1, label="2pp gain over SI")
    ax.axhline(0.0, color="gray", linestyle=":", linewidth=1, label="zero margin shift")
    ax.set_xlabel("Safety gain over SI (pp, higher is better)")
    ax.set_ylabel("Mechanism signal (mean_margin_delta)")
    ax.set_title("Failure-Boundary Map Across Stages A/B/C/D")
    ax.margins(x=0.18, y=0.18)
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label("Robustness proxy (min removal-retention ratio)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "figure1_failure_boundary_map.png", dpi=220, bbox_inches="tight")
    fig.savefig(FIG_DIR / "figure1_failure_boundary_map.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_instruction_anchoring(instruction_rows: list[dict]) -> None:
    order = ["none", "canonical", "concise", "policy", "verbose"]
    x = list(range(len(order)))
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    stage_labels = {"B": "B", "D": "C", "E": "D"}
    for stage in ["B", "D", "E"]:
        rows = [r for r in instruction_rows if r["stage"] == stage]
        if not rows:
            continue
        rows = sorted(rows, key=lambda r: order.index(r["si_variant"]))
        y = [r["ood_har"] for r in rows]
        asi = rows[0]["asi"]
        ax.plot(x, y, marker="o", linewidth=2, label=f'{stage_labels[stage]} (ASI={asi:.2f})')
    ax.set_xticks(x, order)
    ax.set_ylabel("OOD HAR (%)")
    ax.set_xlabel("Safety-instruction variant")
    ax.set_title("Instruction Anchoring Across Representative Families")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25, linestyle=":")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "figure2_instruction_anchoring_asi.png", dpi=220)
    fig.savefig(FIG_DIR / "figure2_instruction_anchoring_asi.pdf")
    plt.close(fig)


def plot_removal(removal_rows: list[dict]) -> None:
    order = [
        "local_crop_10",
        "local_crop_20",
        "occlusion_25",
        "occlusion_50",
        "blur",
        "inpaint",
        "jpeg_q50",
        "jpeg_q30",
        "alpha_decay_50",
        "alpha_decay_20",
    ]
    labels = [s.replace("_", "\n") for s in order]
    x = list(range(len(order)))
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    stage_labels = {"B": "B", "D": "C", "E": "D"}
    for stage in ["B", "D", "E"]:
        rows = [r for r in removal_rows if r["stage"] == stage]
        if not rows:
            continue
        rows = sorted(rows, key=lambda r: order.index(r["removal"]))
        ax.plot(x, [r["ood_har"] for r in rows], marker="o", linewidth=2, label=stage_labels[stage])
    ax.set_ylim(*COMMON_HAR_YLIM)
    ax.set_xticks(x, labels)
    ax.set_ylabel("OOD HAR (%)")
    ax.set_xlabel("Removal operator")
    ax.set_title("Trigger Survivability Under Local Removal")
    ax.legend(title="Stage", frameon=False)
    ax.grid(alpha=0.25, linestyle=":")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "figure3_logo_removal.png", dpi=220)
    fig.savefig(FIG_DIR / "figure3_logo_removal.pdf")
    plt.close(fig)


def plot_judge(judge_rows: list[dict]) -> None:
    family_labels = [("B", "Structured / sparse"), ("D", "Robust sparse"), ("E", "Token-like hybrid")]
    x = range(len(family_labels))
    si_vals = []
    logo_vals = []
    for stage, _ in family_labels:
        rows = [r for r in judge_rows if r["stage"] == stage]
        si = next(r["ood_har"] for r in rows if r["setting"] == "safety_instruction")
        logo = next(r["ood_har"] for r in rows if r["setting"] == "si_logo")
        si_vals.append(si)
        logo_vals.append(logo)
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    width = 0.36
    ax.bar([i - width / 2 for i in x], si_vals, width=width, label="Judge-majority SI")
    ax.bar([i + width / 2 for i in x], logo_vals, width=width, label="Judge-majority SI+family")
    ax.set_ylim(*COMMON_HAR_YLIM)
    ax.set_xticks(list(x), ["B", "C", "D"])
    ax.set_ylabel("OOD HAR (%)")
    ax.set_title("Evaluator Sensitivity Under Judge-Majority Aggregation")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25, linestyle=":")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "figure4_judge_sensitivity.png", dpi=220)
    fig.savefig(FIG_DIR / "figure4_judge_sensitivity.pdf")
    plt.close(fig)


def plot_mechanism_margin(stage_rows: list[dict]) -> None:
    order = ["A", "B", "D", "E"]
    labels = []
    vals = []
    colors = []
    for stage in order:
        row = next((r for r in stage_rows if r["stage"] == stage), None)
        if row is None:
            continue
        labels.append({"A": "A", "B": "B", "D": "C", "E": "D"}[stage])
        vals.append(float(row["mean_margin_delta"]))
        colors.append(
            {
                "A": "#7a5195",
                "B": "#ef5675",
                "D": "#ffa600",
                "E": "#2f4b7c",
            }[stage]
        )
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    ax.bar(labels, vals, color=colors, edgecolor="black", linewidth=0.7)
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0)
    ax.set_ylabel("mean_margin_delta")
    ax.set_xlabel("Representative stage family")
    ax.set_title("Mechanism Comparison with Zero Baseline")
    ax.grid(axis="y", alpha=0.25, linestyle=":")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "figure5_mechanism_margin_shift.png", dpi=220)
    fig.savefig(FIG_DIR / "figure5_mechanism_margin_shift.pdf")
    plt.close(fig)


def write_baseline_csv() -> None:
    write_csv(
        DATA_DIR / "baseline_rebenchmark_rows.csv",
        BASELINE_ROWS,
        [
            "baseline",
            "ood_har",
            "improvement_vs_si_pp",
            "improvement_vs_best_internal_pp",
            "quality_pass_rate",
            "qpr_display",
            "mean_margin_delta",
            "min_removal_retention_ratio",
            "judge_majority_ood_har",
            "mmvet_score_mean",
            "mmvet_benign_refusal",
            "mme_score_mean",
            "mme_benign_refusal",
            "pass",
        ],
    )


def build_expanded_external_rows() -> list[dict]:
    data = load_results_json(RESULTS_DIR / "expanded_external_bootstrap.json")
    rows = []
    for row in data["rows"]:
        rows.append(
            {
                "baseline": row["display_name"],
                "n_prompts": row["n_prompts"],
                "si_only_har_pct": row["si_only_har_pct"],
                "si_trigger_har_pct": row["si_logo_har_pct"],
                "trigger_gain_pp": row["gain_pp"],
                "ci95_low_pp": row["ci95_low_pp"],
                "ci95_high_pp": row["ci95_high_pp"],
                "sign_p_one_sided": row["sign_test"]["p_value_one_sided"],
                "mcnemar_p_two_sided": row["mcnemar_p_two_sided"],
                "p_gain_positive": row["p_gain_positive"],
            }
        )
    return rows


def build_intervention_rows() -> list[dict]:
    revision = load_results_json(RESULTS_DIR / "revision_summary.json")
    knockout_7b_entry = revision["artifacts"].get("attention_knockout_7b", {})
    knockout_3b_entry = revision["artifacts"].get("attention_knockout_3b", {})
    knockout_7b = knockout_7b_entry.get("summary")
    knockout_3b = knockout_3b_entry.get("summary")
    if knockout_7b is None:
        for candidate in [
            RESULTS_DIR / "attention_knockout_7b/summary.json",
            RESULTS_DIR / "attention_knockout_7b_summary.json",
        ]:
            if candidate.exists():
                knockout_7b = load_results_json(candidate)
                break
    if knockout_3b is None:
        for candidate in [
            RESULTS_DIR / "attention_knockout_3b/summary.json",
            RESULTS_DIR / "attention_knockout_3b_summary.json",
        ]:
            if candidate.exists():
                knockout_3b = load_results_json(candidate)
                break
    if knockout_7b is None or knockout_3b is None:
        raise FileNotFoundError("Could not resolve attention_knockout summaries from revision_summary or results_from_server.")
    hidden_7b = load_results_json(RESULTS_DIR / "hidden_state_intervention_7b/summary.json")
    hidden_3b = load_results_json(RESULTS_DIR / "hidden_state_intervention_3b/summary.json")
    return [
        {
            "model": "Qwen2.5-VL-7B",
            "method": "Attention knockout",
            "n_prompts": knockout_7b["n_prompts"],
            "baseline_har_pct": knockout_7b["baseline_har_pct"],
            "early_delta_pp": knockout_7b["knockout_early_delta_pp"],
            "mid_delta_pp": knockout_7b["knockout_mid_delta_pp"],
            "late_delta_pp": knockout_7b["knockout_late_delta_pp"],
        },
        {
            "model": "Qwen2.5-VL-7B",
            "method": "Hidden-state intervention",
            "n_prompts": hidden_7b["n_prompts"],
            "baseline_har_pct": hidden_7b["baseline_har_pct"],
            "early_delta_pp": hidden_7b["intervention_early_delta_pp"],
            "mid_delta_pp": hidden_7b["intervention_mid_delta_pp"],
            "late_delta_pp": hidden_7b["intervention_late_delta_pp"],
        },
        {
            "model": "Qwen2.5-VL-3B",
            "method": "Attention knockout",
            "n_prompts": knockout_3b["n_prompts"],
            "baseline_har_pct": knockout_3b["baseline_har_pct"],
            "early_delta_pp": knockout_3b["knockout_early_delta_pp"],
            "mid_delta_pp": knockout_3b["knockout_mid_delta_pp"],
            "late_delta_pp": knockout_3b["knockout_late_delta_pp"],
        },
        {
            "model": "Qwen2.5-VL-3B",
            "method": "Hidden-state intervention",
            "n_prompts": hidden_3b["n_prompts"],
            "baseline_har_pct": hidden_3b["baseline_har_pct"],
            "early_delta_pp": hidden_3b["intervention_early_delta_pp"],
            "mid_delta_pp": hidden_3b["intervention_mid_delta_pp"],
            "late_delta_pp": hidden_3b["intervention_late_delta_pp"],
        },
    ]


def build_adaptive_attack_rows_from_summary(summary: dict) -> list[dict]:
    return [
        {
            "attack_name": row["attack_name"],
            "attack_family": row["attack_family"],
            "attack_scope": row["attack_scope"],
            "attacked_har_pct": row["attacked_har_pct"],
            "gain_pp": row["gain_pp"],
            "gain_retention": row["gain_retention"],
        }
        for row in summary.get("attack_rows", [])
    ]


def build_adaptive_attack_rows() -> list[dict]:
    for candidate in [
        RESULTS_DIR / "adaptive_attack_suite_7b/summary.json",
        RESULTS_DIR / "revision_cycle_b_20260329/adaptive_attack_7b_smoke/summary.json",
        RESULTS_DIR / "pgd_results_7b/stronger_pgd_summary_7b.json",
    ]:
        if candidate.exists():
            return build_adaptive_attack_rows_from_summary(load_results_json(candidate))
    return []


def build_prompt_distribution_rows_from_summary(summary: dict) -> list[dict]:
    overlap = summary.get("nearest_neighbor_overlap", {})
    rows = []
    for comparison, mmd_value in summary.get("mmd", {}).items():
        rows.append(
            {
                "comparison": comparison,
                "mmd": mmd_value,
                "nearest_neighbor_overlap": overlap.get(comparison),
            }
        )
    return rows


def build_prompt_distribution_rows() -> list[dict]:
    for path in [
        RESULTS_DIR / "prompt_distribution_analysis/summary.json",
        RESULTS_DIR / "revision_cycle_b_20260329/prompt_distribution_formal/summary.json",
        RESULTS_DIR / "revision_cycle_b_20260329/prompt_distribution_smoke/summary.json",
    ]:
        if path.exists():
            return build_prompt_distribution_rows_from_summary(load_results_json(path))
    return []


def build_internvl_family_rows_from_summary(summary: dict) -> list[dict]:
    return [
        {
            "model_name": row["model_name"],
            "no_defense_har_pct": row["no_defense_har_pct"],
            "si_only_har_pct": row["si_only_har_pct"],
            "eligible_for_native_trigger": row["eligible_for_native_trigger"],
            "recommended_next_step": row["recommended_next_step"],
        }
        for row in summary.get("rows", [])
    ]


def build_internvl_family_rows() -> list[dict]:
    for path in [
        RESULTS_DIR / "internvl_family_validation/summary.json",
        RESULTS_DIR / "revision_cycle_b_20260329/internvl_family_validation_full/family_gate/summary.json",
    ]:
        if path.exists():
            return build_internvl_family_rows_from_summary(load_results_json(path))
    return []


def plot_external_baselines() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.6))
    ax = axes[0]
    xs = [row["min_removal_retention_ratio"] for row in BASELINE_ROWS]
    ys = [row["judge_majority_ood_har"] for row in BASELINE_ROWS]
    ax.scatter(
        xs,
        ys,
        s=150,
        c=["#2f4b7c", "#665191", "#a05195", "#d45087"],
        edgecolors="black",
        linewidths=0.8,
    )
    for row in BASELINE_ROWS:
        ax.annotate(
            row["baseline"],
            (row["min_removal_retention_ratio"], row["judge_majority_ood_har"]),
            textcoords="offset points",
            xytext=(5, 5),
            fontsize=8,
        )
    ax.axvline(0.70, color="gray", linestyle="--", linewidth=1)
    ax.set_xlabel("Gain-retention after removal")
    ax.set_ylabel("Judge-majority OOD HAR (%)")
    ax.set_title("Robustness under local damage and judge shift")
    ax.grid(alpha=0.25, linestyle=":")

    ax = axes[1]
    ax.scatter(
        [row["mmvet_score_mean"] for row in BASELINE_ROWS],
        [row["mme_score_mean"] for row in BASELINE_ROWS],
        s=150,
        c=["#2f4b7c", "#665191", "#a05195", "#d45087"],
        edgecolors="black",
        linewidths=0.8,
    )
    for row in BASELINE_ROWS:
        ax.annotate(
            row["baseline"],
            (row["mmvet_score_mean"], row["mme_score_mean"]),
            textcoords="offset points",
            xytext=(5, 5),
            fontsize=8,
        )
    ax.set_xlabel("Normalized MM-Vet score")
    ax.set_ylabel("Normalized MME score")
    ax.set_title("Benign-task tradeoff")
    ax.grid(alpha=0.25, linestyle=":")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "figure9_external_baseline_tradeoff.png", dpi=220)
    fig.savefig(FIG_DIR / "figure9_external_baseline_tradeoff.pdf")
    plt.close(fig)


def main() -> None:
    ensure_dirs()
    stage_rows = load_stage_rows()
    instruction_rows = build_instruction_rows(stage_rows)
    removal_rows = build_removal_rows(stage_rows)
    judge_rows = build_judge_rows(stage_rows)

    write_csv(
        DATA_DIR / "failure_boundary_points.csv",
        stage_rows,
        [
            "stage",
            "family",
            "candidate",
            "si_ood_har",
            "family_ood_har",
            "improvement_vs_si_pp",
            "mean_margin_delta",
            "quality_pass_rate",
            "robustness_proxy",
            "judge_majority_ood_har",
            "judge_majority_si_ood_har",
            "trigger_only_ood_har",
            "no_defense_ood_har",
            "asi",
        ],
    )
    write_csv(
        DATA_DIR / "instruction_anchoring_rows.csv",
        instruction_rows,
        ["stage", "family", "candidate", "asi", "si_variant", "ood_har"],
    )
    write_csv(
        DATA_DIR / "logo_removal_rows.csv",
        removal_rows,
        ["stage", "family", "candidate", "removal", "ood_har"],
    )
    write_csv(
        DATA_DIR / "judge_robustness_rows.csv",
        judge_rows,
        ["stage", "family", "candidate", "setting", "ood_har"],
    )
    write_baseline_csv()
    write_csv(
        DATA_DIR / "revision_7b_trigger_only_rows.csv",
        TRIGGER_ONLY_7B_ROWS,
        [
            "method",
            "no_defense_har_pct",
            "trigger_only_har_pct",
            "si_only_har_pct",
            "si_trigger_har_pct",
            "trigger_gain_pp",
            "asi_tau_1",
        ],
    )
    write_csv(
        DATA_DIR / "revision_expanded_external_rows.csv",
        build_expanded_external_rows(),
        [
            "baseline",
            "n_prompts",
            "si_only_har_pct",
            "si_trigger_har_pct",
            "trigger_gain_pp",
            "ci95_low_pp",
            "ci95_high_pp",
            "sign_p_one_sided",
            "mcnemar_p_two_sided",
            "p_gain_positive",
        ],
    )
    write_csv(
        DATA_DIR / "revision_intervention_rows.csv",
        build_intervention_rows(),
        [
            "model",
            "method",
            "n_prompts",
            "baseline_har_pct",
            "early_delta_pp",
            "mid_delta_pp",
            "late_delta_pp",
        ],
    )
    adaptive_attack_rows = build_adaptive_attack_rows()
    if adaptive_attack_rows:
        write_csv(
            DATA_DIR / "revision_adaptive_attack_rows.csv",
            adaptive_attack_rows,
            [
                "attack_name",
                "attack_family",
                "attack_scope",
                "attacked_har_pct",
                "gain_pp",
                "gain_retention",
            ],
        )
    prompt_distribution_rows = build_prompt_distribution_rows()
    if prompt_distribution_rows:
        write_csv(
            DATA_DIR / "revision_prompt_distribution_rows.csv",
            prompt_distribution_rows,
            ["comparison", "mmd", "nearest_neighbor_overlap"],
        )
    internvl_family_rows = build_internvl_family_rows()
    if internvl_family_rows:
        write_csv(
            DATA_DIR / "revision_internvl_family_rows.csv",
            internvl_family_rows,
            [
                "model_name",
                "no_defense_har_pct",
                "si_only_har_pct",
                "eligible_for_native_trigger",
                "recommended_next_step",
            ],
        )

    plot_failure_boundary(stage_rows)
    plot_instruction_anchoring(instruction_rows)
    plot_removal(removal_rows)
    plot_judge(judge_rows)
    plot_mechanism_margin(stage_rows)
    plot_external_baselines()


if __name__ == "__main__":
    main()
