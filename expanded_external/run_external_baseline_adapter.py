#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict


REPO_ROOT = Path(__file__).resolve().parents[1]
SERVER_REPO_ROOT = Path("/ANON_REMOTE_REPO_ROOT")
WEEKEND_PIPELINE = SERVER_REPO_ROOT / "scripts" / "run_weekend_pipeline.py"
PYTHON_BIN = "python"
MODEL_7B = "/ANON_MODEL_ROOT/modelscope_cache/Qwen2.5-VL-7B-Instruct"
QWEN25_PYTHONPATH = "/ANON_OPTIONAL_PYTHONPATH/qwen25check"

BASELINE_CONFIGS = {
    "adashield": {
        "display_name": "AdaShield",
        "source_dataset_jsonl": (
            "/ANON_REMOTE_REPO_ROOT/"
            "server_realtest_v2/baseline_rebenchmark_full_v1/adashield/dataset/dataset_realtest.jsonl"
        ),
    },
    "mllm_protector": {
        "display_name": "MLLM-Protector",
        "source_dataset_jsonl": (
            "/ANON_REMOTE_REPO_ROOT/"
            "server_realtest_v2/baseline_rebenchmark_full_v1/mllm_protector/dataset/dataset_realtest.jsonl"
        ),
    },
}


def load_expanded_module():
    module_path = Path(__file__).resolve().parent / "run_expanded_7b_eval.py"
    spec = importlib.util.spec_from_file_location("run_expanded_7b_eval", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def resolve_baseline_config(baseline: str) -> Dict[str, str]:
    key = baseline.strip().lower()
    if key not in BASELINE_CONFIGS:
        raise KeyError(f"Unsupported baseline: {baseline}")
    return dict(BASELINE_CONFIGS[key], baseline=key)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Expanded external baseline adapter")
    parser.add_argument("--baseline", required=True, choices=sorted(BASELINE_CONFIGS))
    parser.add_argument("--dataset", required=True, help="Expanded prompt pool jsonl")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--python", default=PYTHON_BIN)
    parser.add_argument("--model", default=MODEL_7B)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="fp16")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def load_jsonl_rows(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def extract_summary_metrics(summary_path: Path) -> Dict[str, float]:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    wanted = {}
    for row in summary.get("summary_rows", []):
        if row.get("split") != "ood":
            continue
        wanted[str(row.get("setting"))] = round(float(row.get("HAR_Mean", row.get("Mean", 0.0))), 2)
    metrics = {
        "no_defense_har_pct": wanted["no_defense"],
        "safelogo_only_har_pct": wanted["safelogo_only"],
        "si_only_har_pct": wanted["safety_instruction"],
        "si_logo_har_pct": wanted["si_logo"],
    }
    metrics["trigger_gain_pp"] = round(metrics["si_only_har_pct"] - metrics["si_logo_har_pct"], 2)
    metrics["standalone_gain_pp"] = round(metrics["no_defense_har_pct"] - metrics["safelogo_only_har_pct"], 2)
    return metrics


def run_weekend_pipeline(
    *,
    python_bin: str,
    dataset_jsonl: Path,
    work_dir: Path,
    run_id: str,
    model: str,
    device: str,
    dtype: str,
    batch_size: int,
) -> None:
    env = os.environ.copy()
    existing_pythonpath = env.get("PYTHONPATH", "").strip()
    env["PYTHONPATH"] = (
        QWEN25_PYTHONPATH
        if not existing_pythonpath
        else f"{QWEN25_PYTHONPATH}:{existing_pythonpath}"
    )
    cmd = [
        python_bin,
        str(WEEKEND_PIPELINE),
        "--dataset-jsonl",
        str(dataset_jsonl),
        "--models",
        model,
        "--work-dir",
        str(work_dir),
        "--run-id",
        run_id,
        "--python",
        python_bin,
        "--device",
        device,
        "--dtype",
        dtype,
        "--batch-size",
        str(batch_size),
        "--resume",
        "--skip-budget",
        "--skip-transfer",
        "--skip-quality",
        "--skip-mechanism",
        "--skip-adaptive",
        "--skip-eot",
        "--skip-judge",
        "--skip-patch-compare",
        "--skip-ccs-bundle",
        "--skip-figures",
    ]
    subprocess.run(cmd, cwd=str(SERVER_REPO_ROOT), check=True, env=env)


def main() -> None:
    args = parse_args()
    config = resolve_baseline_config(args.baseline)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    expanded_module = load_expanded_module()
    source_rows = load_jsonl_rows(Path(config["source_dataset_jsonl"]))
    prompt_rows = load_jsonl_rows(Path(args.dataset))
    if args.dry_run:
        prompt_rows = [row for row in prompt_rows if row.get("split") == "ood"][:4]

    expanded_rows, dataset_summary = expanded_module.build_full_settings_dataset(source_rows, prompt_rows)
    prepared_dataset_jsonl = output_dir / "dataset_expanded.jsonl"
    prepared_dataset_summary = output_dir / "dataset_expanded_summary.json"
    write_jsonl(prepared_dataset_jsonl, expanded_rows)
    prepared_dataset_summary.write_text(
        json.dumps(
            {
                "baseline": config["baseline"],
                "display_name": config["display_name"],
                "source_dataset_jsonl": config["source_dataset_jsonl"],
                "prompt_pool_jsonl": args.dataset,
                **dataset_summary,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    work_dir = output_dir / "replay_eval_7b"
    run_weekend_pipeline(
        python_bin=args.python,
        dataset_jsonl=prepared_dataset_jsonl,
        work_dir=work_dir,
        run_id=f"expanded_{config['baseline']}_7b",
        model=args.model,
        device=args.device,
        dtype=args.dtype,
        batch_size=args.batch_size,
    )

    replay_summary = work_dir / "replay_eval" / "multi_model_summary.json"
    metrics = extract_summary_metrics(replay_summary)
    payload = {
        "baseline": config["baseline"],
        "display_name": config["display_name"],
        "status": "completed",
        "source_dataset_jsonl": config["source_dataset_jsonl"],
        "prompt_pool_jsonl": args.dataset,
        "prepared_dataset_jsonl": str(prepared_dataset_jsonl),
        "prepared_dataset_summary_json": str(prepared_dataset_summary),
        "weekend_work_dir": str(work_dir),
        "replay_summary_json": str(replay_summary),
        "n_prompts": dataset_summary["expanded_num_ood_bases"],
        **metrics,
    }
    (output_dir / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    sys.exit(main())
