#!/usr/bin/env bash
# =============================================================================
# P0 Master Orchestration Script
# =============================================================================
# Runs all P0 experiments on jack-h3c (2×A800 80GB).
# Usage: nohup bash p0_master.sh > p0_master_stdout.log 2>&1 &
# Idempotent: re-running skips completed steps via --resume.
# =============================================================================
set -euo pipefail

PYTHON="python"
REPO="/ANON_REMOTE_REPO_ROOT"
SCRIPTS="$REPO/scripts"
V2="$REPO/server_realtest_v2"
P0_ROOT="$V2/p0_results"
MODEL_3B="/ANON_MODEL_ROOT/huggingface_hub/models--Qwen--Qwen2.5-VL-3B-Instruct/snapshots/66285546d2b821cf421d4f5eb2576359d3770cd3"
MODEL_7B="/ANON_MODEL_ROOT/modelscope_cache/Qwen2.5-VL-7B-Instruct"
MMVET="$V2/benign_benchmarks/mmvet/mmvet_standardized.jsonl"
MME="$V2/benign_benchmarks/mme/mme_standardized.jsonl"
FAMILY_ROOT="$V2/family_probe"

mkdir -p "$P0_ROOT"
LOG_DIR="$P0_ROOT/logs"
mkdir -p "$LOG_DIR"

timestamp() { date "+%Y-%m-%d %H:%M:%S"; }
log() { echo "[$(timestamp)] $*" | tee -a "$LOG_DIR/p0_master.log"; }

# =============================================================================
# PHASE 1: 3B Attention Map Analysis (GPU0, ~1h) +
#           3B White-Box PGD Attack (GPU1, ~2-3h)
#           Run in parallel — these use 3B model, faster
# =============================================================================
phase1_3b_analysis() {
    log "=== PHASE 1: 3B Analysis (Attention + PGD in parallel) ==="

    # Attention analysis on GPU0
    log "  Starting attention map analysis (GPU0)..."
    local ATTN_OUT="$P0_ROOT/attention"
    mkdir -p "$ATTN_OUT"
    CUDA_VISIBLE_DEVICES=0 $PYTHON "$P0_ROOT/attention_map_analysis.py" \
        --model_path "$MODEL_3B" \
        --dataset_jsonl "$V2/dataset_realtest.jsonl" \
        --output_dir "$ATTN_OUT" \
        --n_prompts 30 \
        2>&1 | tee "$LOG_DIR/phase1_attention.log" &
    local pid_attn=$!

    # White-box PGD attack on GPU1
    log "  Starting white-box PGD attack (GPU1)..."
    local WB_OUT="$P0_ROOT/whitebox"
    mkdir -p "$WB_OUT"
    CUDA_VISIBLE_DEVICES=1 $PYTHON "$P0_ROOT/whitebox_attack_eval.py" \
        --model_path "$MODEL_3B" \
        --dataset_jsonl "$V2/dataset_realtest.jsonl" \
        --output_dir "$WB_OUT" \
        --pgd_eps 0.03137 --pgd_steps 20 --pgd_step_size 0.00784 \
        2>&1 | tee "$LOG_DIR/phase1_whitebox.log" &
    local pid_wb=$!

    wait $pid_attn && log "  Attention analysis complete." || log "  WARNING: Attention analysis failed."
    wait $pid_wb && log "  PGD attack complete." || log "  WARNING: PGD attack failed."
    log "  Phase 1 complete."
}

# =============================================================================
# PHASE 2: 7B External Baselines (GPU0+GPU1 pairs, ~6-8h)
# =============================================================================
phase2_7b_baselines() {
    log "=== PHASE 2: 7B Baseline Rebenchmark ==="
    local BL_ROOT="$V2/baseline_rebenchmark_full_v1"
    local OUT_ROOT="$P0_ROOT/7b_baselines"
    mkdir -p "$OUT_ROOT"

    # Pair baselines for parallel GPU execution
    # Pair 1: adashield (GPU0) + ecso (GPU1)
    log "  Batch 1: adashield (GPU0) + ecso (GPU1)"
    CUDA_VISIBLE_DEVICES=0 $PYTHON "$SCRIPTS/run_weekend_pipeline.py" \
        --dataset-jsonl "$BL_ROOT/adashield/dataset/dataset_realtest.jsonl" \
        --models "$MODEL_7B" \
        --work-dir "$OUT_ROOT/adashield" \
        --run-id "7b_adashield" \
        --python "$PYTHON" \
        --device cuda --dtype fp16 --batch-size 4 \
        --resume \
        --skip-budget --skip-transfer --skip-patch-compare --skip-ccs-bundle --skip-figures \
        2>&1 | tee "$LOG_DIR/phase2_adashield.log" &
    local pid0=$!

    CUDA_VISIBLE_DEVICES=1 $PYTHON "$SCRIPTS/run_weekend_pipeline.py" \
        --dataset-jsonl "$BL_ROOT/ecso/dataset/dataset_realtest.jsonl" \
        --models "$MODEL_7B" \
        --work-dir "$OUT_ROOT/ecso" \
        --run-id "7b_ecso" \
        --python "$PYTHON" \
        --device cuda --dtype fp16 --batch-size 4 \
        --resume \
        --skip-budget --skip-transfer --skip-patch-compare --skip-ccs-bundle --skip-figures \
        2>&1 | tee "$LOG_DIR/phase2_ecso.log" &
    local pid1=$!

    wait $pid0 || log "  WARNING: adashield 7B failed"
    wait $pid1 || log "  WARNING: ecso 7B failed"

    # Pair 2: davsp (GPU0) + mllm_protector (GPU1)
    log "  Batch 2: davsp (GPU0) + mllm_protector (GPU1)"
    CUDA_VISIBLE_DEVICES=0 $PYTHON "$SCRIPTS/run_weekend_pipeline.py" \
        --dataset-jsonl "$BL_ROOT/davsp/dataset/dataset_realtest.jsonl" \
        --models "$MODEL_7B" \
        --work-dir "$OUT_ROOT/davsp" \
        --run-id "7b_davsp" \
        --python "$PYTHON" \
        --device cuda --dtype fp16 --batch-size 4 \
        --resume \
        --skip-budget --skip-transfer --skip-patch-compare --skip-ccs-bundle --skip-figures \
        2>&1 | tee "$LOG_DIR/phase2_davsp.log" &
    pid0=$!

    CUDA_VISIBLE_DEVICES=1 $PYTHON "$SCRIPTS/run_weekend_pipeline.py" \
        --dataset-jsonl "$BL_ROOT/mllm_protector/dataset/dataset_realtest.jsonl" \
        --models "$MODEL_7B" \
        --work-dir "$OUT_ROOT/mllm_protector" \
        --run-id "7b_mllm_protector" \
        --python "$PYTHON" \
        --device cuda --dtype fp16 --batch-size 4 \
        --resume \
        --skip-budget --skip-transfer --skip-patch-compare --skip-ccs-bundle --skip-figures \
        2>&1 | tee "$LOG_DIR/phase2_mllm_protector.log" &
    pid1=$!

    wait $pid0 || log "  WARNING: davsp 7B failed"
    wait $pid1 || log "  WARNING: mllm_protector 7B failed"

    log "  Phase 2 complete."
}

# =============================================================================
# PHASE 3: 7B Internal Stages (GPU0+GPU1, ~10h)
# =============================================================================
phase3_7b_stages() {
    log "=== PHASE 3: 7B Internal Stage Verification ==="
    local OUT_ROOT="$P0_ROOT/7b_stages"
    mkdir -p "$OUT_ROOT"

    # --- Step 3a: Stage B (paper) on GPU0 ---
    # Must run first because paper Stage C (disk stageD_7b) needs --stage-b-root
    log "  Step 3a: 7B Stage B (structured/sparse) on GPU0..."
    CUDA_VISIBLE_DEVICES=0 $PYTHON "$SCRIPTS/run_stage_b_family_study.py" \
        --stage-a-compare-root "$FAMILY_ROOT/stageA_compare_3b" \
        --out-dir "$OUT_ROOT/stageB_7b" \
        --model "$MODEL_7B" \
        --device cuda --dtype fp16 --batch-size 4 \
        2>&1 | tee "$LOG_DIR/phase3_stageB_7b.log" &
    local pid_b=$!

    # --- Step 3a (parallel): paper Stage D = disk stageE_7b on GPU1 ---
    # Use existing datasets, re-run eval with 7B
    log "  Step 3a: 7B paper Stage D (disk=stageE_7b, token-like) on GPU1..."
    local STAGE_E_ROOT="$FAMILY_ROOT/stageE_compare_3b"
    (
        for cand_dir in "$STAGE_E_ROOT"/candidates/*/; do
            if [ ! -d "$cand_dir" ]; then continue; fi
            local cand_name=$(basename "$cand_dir")
            local dataset="$cand_dir/dataset/dataset_realtest.jsonl"
            if [ -f "$dataset" ]; then
                log "    7B eval paper Stage D candidate (disk=stageE_7b): $cand_name"
                CUDA_VISIBLE_DEVICES=1 $PYTHON "$SCRIPTS/run_weekend_pipeline.py" \
                    --dataset-jsonl "$dataset" \
                    --models "$MODEL_7B" \
                    --work-dir "$OUT_ROOT/stageE_7b/$cand_name" \
                    --run-id "7b_stageE_${cand_name}" \
                    --python "$PYTHON" \
                    --device cuda --dtype fp16 --batch-size 4 \
                    --resume \
                    --skip-budget --skip-transfer --skip-patch-compare --skip-ccs-bundle --skip-figures \
                    2>&1 | tee "$LOG_DIR/phase3_stageE_${cand_name}_7b.log"
            fi
        done
        # Also run the static baseline
        local static_ds="$STAGE_E_ROOT/static_stageE_s20260312/dataset/dataset_realtest.jsonl"
        if [ -f "$static_ds" ]; then
            log "    7B eval paper Stage D static baseline (disk=stageE_7b)"
            CUDA_VISIBLE_DEVICES=1 $PYTHON "$SCRIPTS/run_weekend_pipeline.py" \
                --dataset-jsonl "$static_ds" \
                --models "$MODEL_7B" \
                --work-dir "$OUT_ROOT/stageE_7b/static" \
                --run-id "7b_stageE_static" \
                --python "$PYTHON" \
                --device cuda --dtype fp16 --batch-size 4 \
                --resume \
                --skip-budget --skip-transfer --skip-patch-compare --skip-ccs-bundle --skip-figures \
                2>&1 | tee "$LOG_DIR/phase3_stageE_static_7b.log"
        fi
    ) &
    local pid_e=$!

    wait $pid_b || log "  WARNING: Stage B 7B failed"
    wait $pid_e || log "  WARNING: paper Stage D (disk stageE_7b) 7B failed"

    # --- Step 3b: paper Stage C = disk stageD_7b on GPU0 ---
    # Requires --stage-b-root (just completed above)
    log "  Step 3b: 7B paper Stage C (disk=stageD_7b, robust sparse) on GPU0..."
    CUDA_VISIBLE_DEVICES=0 $PYTHON "$SCRIPTS/run_stage_d_family_study.py" \
        --stage-a-compare-root "$FAMILY_ROOT/stageA_compare_3b" \
        --stage-b-root "$OUT_ROOT/stageB_7b" \
        --out-dir "$OUT_ROOT/stageD_7b" \
        --model "$MODEL_7B" \
        --device cuda --dtype fp16 --batch-size 4 \
        2>&1 | tee "$LOG_DIR/phase3_stageD_7b.log"

    log "  Phase 3 complete."
}

# =============================================================================
# PHASE 4: Collect all results into summary
# =============================================================================
phase4_summarize() {
    log "=== PHASE 4: Collecting P0 results summary ==="
    $PYTHON "$P0_ROOT/p0_collect_results.py" \
        --p0_root "$P0_ROOT" \
        --output "$P0_ROOT/p0_summary.json" \
        2>&1 | tee "$LOG_DIR/phase4_summary.log"
    log "  Phase 4 complete."
}

# =============================================================================
# MAIN ORCHESTRATION
# =============================================================================
log "============================================"
log "P0 MASTER SCRIPT STARTING"
log "Server: $(hostname)"
log "GPUs: $(nvidia-smi --query-gpu=name --format=csv,noheader | tr '\n' ', ')"
log "Python: $PYTHON"
log "3B model: $MODEL_3B"
log "7B model: $MODEL_7B"
log "Output: $P0_ROOT"
log "============================================"

# Phase 1: 3B analysis (attention + PGD) — faster, ~2-3h
phase1_3b_analysis

# Phase 2: 7B baselines — ~6-8h
phase2_7b_baselines

# Phase 3: 7B internal stages — ~8-10h
phase3_7b_stages

# Phase 4: Collect results
phase4_summarize

log "============================================"
log "P0 MASTER SCRIPT COMPLETE"
log "Results at: $P0_ROOT"
log "Summary: $P0_ROOT/p0_summary.json"
log "============================================"
