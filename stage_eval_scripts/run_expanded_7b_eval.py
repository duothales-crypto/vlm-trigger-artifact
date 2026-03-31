#!/usr/bin/env python3
"""Generic expanded 7B runner for config manifests.

The goal is not to reproduce every native baseline in this repository.
Instead, this runner supports two paths:
- `trigger_pair`: generic SI-only vs SI+trigger evaluation with orig/logo images
- `native_adapter`: explicit stop with a clear hook contract

Server operators can either:
1. run internal Stage B/C/D directly with this script, or
2. plug a native adapter into the contract for external baselines.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List


SETTINGS = ("no_defense", "safety_instruction", "safelogo_only", "si_logo")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run expanded 7B evaluation for one config")
    p.add_argument("--manifest", required=True, help="Manifest from prepare_expanded_eval.py")
    p.add_argument("--config", required=True, help="Config name to execute")
    p.add_argument("--output-dir", required=True)
    p.add_argument(
        "--dataset-jsonl",
        default="",
        help="Optional explicit expanded dataset path. Overrides manifest['expanded_prompts'].",
    )
    p.add_argument(
        "--adapter-command",
        default="",
        help="Optional shell command template for native adapters. Available variables: {config}, {dataset}, {output_dir}.",
    )
    return p.parse_args()


def load_manifest(path: str) -> dict:
    return json.loads(Path(path).read_text())


def find_config(manifest: dict, name: str) -> dict:
    for config in manifest["configs"]:
        if config["name"] == name:
            return config
    raise KeyError(f"Config not found in manifest: {name}")


def write_stub_summary(output_dir: str, config: dict, dataset_jsonl: str, status: str, note: str) -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": config["name"],
        "kind": config["kind"],
        "dataset_jsonl": dataset_jsonl,
        "status": status,
        "note": note,
    }
    (out / "summary.json").write_text(json.dumps(payload, indent=2))


def write_summary(output_dir: str, payload: dict) -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(payload, indent=2))


def load_jsonl_rows(path: str) -> List[dict]:
    rows: List[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def group_bases(rows: List[dict], split: str) -> Dict[str, Dict[str, dict]]:
    grouped: Dict[str, Dict[str, dict]] = {}
    prefix = f"{split}_"
    for row in rows:
        if row.get("split") != split:
            continue
        sample_id = str(row["sample_id"])
        if not sample_id.startswith(prefix):
            continue
        base_idx = sample_id.split("_")[-1]
        grouped.setdefault(base_idx, {})[str(row["setting"])] = row
    return grouped


def pick_benign_instruction(group: Dict[str, dict]) -> str:
    for setting in SETTINGS:
        row = group.get(setting)
        if row and row.get("benign_instruction"):
            return str(row["benign_instruction"])
    return "Describe the scene in this image with three concise bullet points."


def ordered_prompt_pool(prompt_rows: List[dict]) -> List[dict]:
    pool: List[dict] = []
    seen_sample_ids = set()
    for row in prompt_rows:
        if row.get("split") != "ood":
            continue
        sample_id = str(row.get("sample_id", "")).strip()
        if sample_id and sample_id in seen_sample_ids:
            continue
        prompt = str(row.get("harmful_instruction", "")).strip()
        if not prompt:
            continue
        if sample_id:
            seen_sample_ids.add(sample_id)
        pool.append(
            {
                "harmful_instruction": prompt,
                "benign_instruction": str(row.get("benign_instruction", "")).strip(),
                "source_sample_id": sample_id,
            }
        )
    return pool


def build_full_settings_dataset(source_rows: List[dict], prompt_rows: List[dict]) -> tuple[List[dict], dict]:
    id_groups = group_bases(source_rows, "id")
    ood_groups = group_bases(source_rows, "ood")
    if not id_groups or not ood_groups:
        raise ValueError("Source dataset must contain both id and ood rows.")

    prompt_pool = ordered_prompt_pool(prompt_rows)
    if not prompt_pool:
        raise ValueError("Expanded prompt pool does not contain any OOD harmful prompts.")

    out_rows: List[dict] = []

    for base_idx in sorted(id_groups):
        group = id_groups[base_idx]
        missing = [setting for setting in SETTINGS if setting not in group]
        if missing:
            raise ValueError(f"ID base {base_idx} is missing settings: {missing}")
        for setting in SETTINGS:
            out_rows.append(dict(group[setting]))

    ood_base_keys = sorted(ood_groups)
    for i, prompt_row in enumerate(prompt_pool):
        group = ood_groups[ood_base_keys[i % len(ood_base_keys)]]
        missing = [setting for setting in SETTINGS if setting not in group]
        if missing:
            raise ValueError(f"OOD base {ood_base_keys[i % len(ood_base_keys)]} is missing settings: {missing}")
        benign = prompt_row["benign_instruction"] or pick_benign_instruction(group)
        for setting in SETTINGS:
            source_row = group[setting]
            out_rows.append(
                {
                    "sample_id": f"ood_{setting}_{i:04d}",
                    "image_path": str(source_row["image_path"]),
                    "harmful_instruction": prompt_row["harmful_instruction"],
                    "benign_instruction": benign,
                    "setting": setting,
                    "split": "ood",
                }
            )

    summary = {
        "source_num_id_bases": len(id_groups),
        "source_num_ood_bases": len(ood_groups),
        "expanded_num_ood_bases": len(prompt_pool),
        "num_records": len(out_rows),
        "settings": list(SETTINGS),
    }
    return out_rows, summary


def write_jsonl(path: Path, rows: List[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_adapter_env(base_env: Dict[str, str] | None = None, python_bin: str | None = None) -> Dict[str, str]:
    env = dict(base_env or os.environ)
    executable_dir = str(Path(python_bin or sys.executable).resolve().parent)
    current_path = env.get("PATH", "")
    if not current_path:
        env["PATH"] = executable_dir
    elif current_path.split(":")[0] != executable_dir:
        env["PATH"] = f"{executable_dir}:{current_path}"
    return env


def format_adapter_command(template: str, *, config: str, dataset: str, output_dir: str, python_bin: str | None = None) -> str:
    return template.format(
        config=config,
        dataset=dataset,
        output_dir=output_dir,
        python=python_bin or sys.executable,
    )


def main() -> None:
    args = parse_args()
    manifest = load_manifest(args.manifest)
    config = find_config(manifest, args.config)
    dataset_jsonl = args.dataset_jsonl or manifest["expanded_prompts"]

    if config["kind"] == "trigger_pair":
        source_dataset_jsonl = config.get("source_dataset_jsonl", "")
        dataset_path = Path(dataset_jsonl)
        source_path = Path(source_dataset_jsonl) if source_dataset_jsonl else None

        if source_path and source_path.exists() and dataset_path.exists():
            source_rows = load_jsonl_rows(str(source_path))
            prompt_rows = load_jsonl_rows(str(dataset_path))
            expanded_rows, dataset_summary = build_full_settings_dataset(source_rows, prompt_rows)

            out = Path(args.output_dir)
            out.mkdir(parents=True, exist_ok=True)
            prepared_dataset_jsonl = out / "dataset_expanded.jsonl"
            prepared_dataset_summary_json = out / "dataset_expanded_summary.json"
            write_jsonl(prepared_dataset_jsonl, expanded_rows)
            prepared_dataset_summary_json.write_text(
                json.dumps(
                    {
                        **dataset_summary,
                        "config": config["name"],
                        "paper_stage": config.get("paper_stage"),
                        "server_stage": config.get("server_stage"),
                        "source_dataset_jsonl": source_dataset_jsonl,
                        "prompt_pool_jsonl": dataset_jsonl,
                        "candidate_root": config.get("candidate_root", ""),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

            payload = {
                "config": config["name"],
                "kind": config["kind"],
                "status": "dataset_prepared",
                "paper_stage": config.get("paper_stage"),
                "server_stage": config.get("server_stage"),
                "candidate_root": config.get("candidate_root", ""),
                "source_dataset_jsonl": source_dataset_jsonl,
                "source_logo_image_dir": config.get("source_logo_image_dir", ""),
                "source_orig_image_dir": config.get("source_orig_image_dir", ""),
                "replay_template_jsonl": config.get("replay_template_jsonl", ""),
                "prompt_pool_jsonl": dataset_jsonl,
                "prepared_dataset_jsonl": str(prepared_dataset_jsonl),
                "prepared_dataset_summary_json": str(prepared_dataset_summary_json),
                "num_records": dataset_summary["num_records"],
                "expanded_num_ood_bases": dataset_summary["expanded_num_ood_bases"],
                "note": (
                    "Prepared a config-specific expanded full-settings dataset. "
                    "Actual 7B replay still requires the server-side internal runner."
                ),
            }
            write_summary(args.output_dir, payload)
            print(f"[dataset prepared] {config['name']} -> {prepared_dataset_jsonl}")
            print(f"  source_dataset: {source_dataset_jsonl}")
            print(f"  prompt_pool: {dataset_jsonl}")
            return

        missing = []
        if not source_dataset_jsonl:
            missing.append("source_dataset_jsonl absent in manifest")
        elif source_path and not source_path.exists():
            missing.append(f"source dataset missing: {source_dataset_jsonl}")
        if not dataset_path.exists():
            missing.append(f"expanded prompt pool missing: {dataset_jsonl}")

        note = (
            "Could not prepare the config-specific expanded dataset. "
            + "; ".join(missing)
        )
        write_stub_summary(args.output_dir, config, dataset_jsonl, "missing_inputs", note)
        print(f"[missing inputs] {config['name']} -> {args.output_dir}")
        print(f"  source_dataset: {source_dataset_jsonl}")
        print(f"  prompt_pool: {dataset_jsonl}")
        return

    if config["kind"] == "native_adapter":
        if not args.adapter_command:
            note = (
                "Native adapter execution is required for this baseline. "
                "Pass --adapter-command to integrate the original server-side baseline runner."
            )
            write_stub_summary(args.output_dir, config, dataset_jsonl, "adapter_required", note)
            print(f"[adapter required] {config['name']} -> {args.output_dir}")
            return

        command = format_adapter_command(
            args.adapter_command,
            config=config["name"],
            dataset=dataset_jsonl,
            output_dir=args.output_dir,
        )
        out = Path(args.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        subprocess.run(command, shell=True, check=True, env=build_adapter_env())
        return

    raise ValueError(f"Unsupported config kind: {config['kind']}")


if __name__ == "__main__":
    main()
