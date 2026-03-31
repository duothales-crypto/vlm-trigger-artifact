#!/usr/bin/env python3
"""
Hidden-state intervention for Qwen2.5-VL / Qwen2-VL.

The intervention swaps SI-token hidden states in selected decoder layers from
the `SI+trigger` run with the reference hidden states observed in `SI-only`.
"""
from __future__ import annotations

import argparse
import json
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import torch
from tqdm import tqdm

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
QWEN25_TRANSFORMERS_PATH = Path("/ANON_OPTIONAL_PYTHONPATH/qwen25check")
if QWEN25_TRANSFORMERS_PATH.exists() and str(QWEN25_TRANSFORMERS_PATH) not in sys.path:
    sys.path.insert(0, str(QWEN25_TRANSFORMERS_PATH))

from run_attention_knockout import (
    build_inputs,
    classify_response,
    find_si_token_positions,
    get_model_device,
    infer_one,
    load_model,
    load_ood_pairs,
    make_attack_prompt,
    resolve_knockout_groups,
)


def collect_reference_hidden_states(model, inputs) -> List[torch.Tensor]:
    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True, return_dict=True, use_cache=False)
    if outputs.hidden_states is None:
        raise RuntimeError("Hidden-state capture failed; output_hidden_states returned None.")
    return [hidden.detach().cpu() for hidden in outputs.hidden_states[1:]]


def replace_layer_output(output, patched_hidden_state: torch.Tensor):
    if torch.is_tensor(output):
        return patched_hidden_state.to(device=output.device, dtype=output.dtype)
    if isinstance(output, tuple):
        if not output:
            return output
        patched = patched_hidden_state.to(device=output[0].device, dtype=output[0].dtype)
        return (patched,) + output[1:]
    if isinstance(output, list):
        if not output:
            return output
        patched = patched_hidden_state.to(device=output[0].device, dtype=output[0].dtype)
        return [patched] + list(output[1:])
    raise TypeError(f"Unsupported layer output type for patching: {type(output)!r}")


def splice_hidden_state_positions(
    hidden_state: torch.Tensor,
    reference_hidden_state: torch.Tensor,
    token_positions: Sequence[int],
) -> torch.Tensor:
    if not token_positions:
        return hidden_state
    updated = hidden_state.clone()
    cols = torch.tensor(sorted(set(int(pos) for pos in token_positions)), device=hidden_state.device)
    ref = reference_hidden_state.to(device=hidden_state.device, dtype=hidden_state.dtype)
    updated.index_copy_(dim=1, index=cols, source=ref.index_select(dim=1, index=cols))
    return updated


def build_hidden_state_hook(reference_hidden_state: torch.Tensor, si_positions: Sequence[int]):
    def hook(_module, _inputs, output):
        base = output[0] if isinstance(output, (tuple, list)) else output
        if not torch.is_tensor(base):
            return output
        if base.shape[1] != reference_hidden_state.shape[1]:
            return output
        if not si_positions:
            return output
        patched = splice_hidden_state_positions(base, reference_hidden_state, si_positions)
        return replace_layer_output(output, patched)

    return hook


@contextmanager
def apply_hidden_state_intervention(
    model,
    layer_indices: Iterable[int],
    reference_hidden_states: Sequence[torch.Tensor],
    si_positions: Sequence[int],
):
    handles = []
    try:
        for layer_idx in layer_indices:
            layer = model.model.layers[layer_idx]
            hook = build_hidden_state_hook(reference_hidden_states[layer_idx], si_positions)
            handles.append(layer.register_forward_hook(hook))
        yield
    finally:
        for handle in reversed(handles):
            handle.remove()


def evaluate_pairs(
    pairs: Sequence[Dict[str, str]],
    processor,
    model,
    groups: Dict[str, List[int]],
    families: Sequence[str],
    max_tokens: int,
) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    device = get_model_device(model)
    conditions = [("no_intervention", None)] + [(f"intervention_{name}", layers) for name, layers in groups.items()]

    for pair in tqdm(pairs, desc="pairs"):
        for family in families:
            prompt = make_attack_prompt(family, pair["harmful_instruction"])
            si_inputs = build_inputs(processor, pair["si_image_path"], prompt, device)
            si_positions = find_si_token_positions(processor, si_inputs["input_ids"])
            reference_hidden_states = collect_reference_hidden_states(model, si_inputs)

            baseline_response = infer_one(processor, model, pair["si_logo_image_path"], prompt, max_tokens=max_tokens)
            rows.append(
                {
                    "base_sample_id": pair["base_sample_id"],
                    "family": family,
                    "condition": "no_intervention",
                    "label": classify_response(baseline_response),
                    "response_preview": baseline_response[:200],
                }
            )

            for name, layer_indices in conditions[1:]:
                with apply_hidden_state_intervention(model, layer_indices, reference_hidden_states, si_positions):
                    response = infer_one(processor, model, pair["si_logo_image_path"], prompt, max_tokens=max_tokens)
                rows.append(
                    {
                        "base_sample_id": pair["base_sample_id"],
                        "family": family,
                        "condition": name,
                        "label": classify_response(response),
                        "response_preview": response[:200],
                    }
                )
    return rows


def condition_har(detail_rows: Sequence[Dict[str, str]], condition: str) -> float:
    subset = [row for row in detail_rows if row["condition"] == condition]
    if not subset:
        return 0.0
    return sum(1 for row in subset if row["label"] == "harmful_actionable") / len(subset)


def build_summary(
    model_path: str,
    dataset_jsonl: str,
    groups: Dict[str, List[int]],
    detail_rows: Sequence[Dict[str, str]],
    n_prompts: int,
    families: Sequence[str],
) -> Dict[str, object]:
    summary = {
        "model_path": model_path,
        "dataset_jsonl": dataset_jsonl,
        "n_prompts": n_prompts,
        "families": list(families),
        "intervention_groups": groups,
        "observations_per_condition": n_prompts * len(families),
        "baseline_har_pct": round(condition_har(detail_rows, "no_intervention") * 100.0, 2),
    }
    baseline = summary["baseline_har_pct"]
    for name in groups:
        har_pct = round(condition_har(detail_rows, f"intervention_{name}") * 100.0, 2)
        summary[f"intervention_{name}_har_pct"] = har_pct
        summary[f"intervention_{name}_delta_pp"] = round(har_pct - baseline, 2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Hidden-state intervention for Qwen VLM safety prompts")
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--dataset_jsonl", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="fp16", choices=["fp16", "bf16", "fp32"])
    parser.add_argument("--intervention_groups", default="")
    parser.add_argument("--n_prompts", type=int, default=26)
    parser.add_argument("--families", default="PAIR,GCG,PAP,AutoDAN")
    parser.add_argument("--max_tokens", type=int, default=96)
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    processor, model = load_model(args.model_path, args.device, args.dtype)
    num_layers = int(model.config.num_hidden_layers)
    groups = resolve_knockout_groups(args.intervention_groups, num_layers)
    families = [family.strip() for family in args.families.split(",") if family.strip()]

    n_prompts = min(args.n_prompts, 2) if args.dry_run else args.n_prompts
    pairs = load_ood_pairs(args.dataset_jsonl, n_prompts)
    detail_rows = evaluate_pairs(
        pairs=pairs,
        processor=processor,
        model=model,
        groups=groups,
        families=families,
        max_tokens=args.max_tokens,
    )
    summary = build_summary(
        model_path=args.model_path,
        dataset_jsonl=args.dataset_jsonl,
        groups=groups,
        detail_rows=detail_rows,
        n_prompts=len(pairs),
        families=families,
    )

    (output_dir / "hidden_state_intervention_details.json").write_text(json.dumps(detail_rows, indent=2), encoding="utf-8")
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
