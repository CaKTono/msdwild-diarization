#!/bin/bash
# =============================================================================
# Complete Cross-Dataset Diarization Evaluation Script
# =============================================================================
# This script reproduces all evaluation results documented in
# DIARIST_EVALUATION_COMPLETE.md
#
# Usage:
#   ./run_complete_evaluation.sh [--skip-inference] [--skip-scoring]
#
# Requirements:
#   - Conda environment: espnet
#   - Bug-free ESPnet at /data/zhouzhencheng/espnet
#   - All model checkpoints in place
#   - All evaluation data prepared
# =============================================================================

set -e

# =============================================================================
# Configuration
# =============================================================================
MSDWILD_DIR="/home/zhouzhencheng/espnet/egs2/msdwild/diar1"
LIBRIMIX_DIR="/home/zhouzhencheng/storage/espnet/egs2/librimix/diar1"
DIARIST_EVAL_DIR="/home/zhouzhencheng/storage/DiariST/espnet_eval"
BUG_FREE_ESPNET="/data/zhouzhencheng/espnet"

LOG_DIR="${MSDWILD_DIR}/logs"
RESULTS_FILE="${MSDWILD_DIR}/EVALUATION_RESULTS.txt"

# Scoring parameters
COLLAR=0.25
THRESHOLD=0.5
MEDIAN=1

# Parse arguments
SKIP_INFERENCE=false
SKIP_SCORING=false

while [[ $# -gt 0 ]]; do
    case $1 in
        --skip-inference) SKIP_INFERENCE=true; shift ;;
        --skip-scoring) SKIP_SCORING=true; shift ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

# =============================================================================
# Setup
# =============================================================================
mkdir -p "${LOG_DIR}"
echo "" > "${RESULTS_FILE}"

log() {
    local msg="[$(date '+%Y-%m-%d %H:%M:%S')] $1"
    echo "${msg}" | tee -a "${LOG_DIR}/complete_eval.log"
}

log_result() {
    echo "$1" >> "${RESULTS_FILE}"
    echo "$1"
}

# Activate conda and set paths
setup_env() {
    source ~/miniconda3/etc/profile.d/conda.sh
    conda activate espnet
    export PYTHONPATH="${BUG_FREE_ESPNET}:${PYTHONPATH}"
}

# =============================================================================
# Inference Functions
# =============================================================================
run_inference_16k() {
    local model_dir=$1
    local data_dir=$2
    local output_name=$3
    local output_dir="${model_dir}/diarized_${output_name}"
    
    log "Running inference: ${model_dir##*/} on ${output_name}"
    
    mkdir -p "${output_dir}/logdir"
    
    python3 "${BUG_FREE_ESPNET}/espnet2/bin/diar_inference.py" \
        --ngpu 1 \
        --fs 16k \
        --data_path_and_name_and_type "${data_dir}/wav.scp,speech,sound" \
        --key_file "${data_dir}/wav.scp" \
        --train_config "${model_dir}/config.yaml" \
        --model_file "${model_dir}/valid.acc.best.pth" \
        --output_dir "${output_dir}/logdir/output" \
        --segment_size 60 \
        2>&1 | tee "${output_dir}/inference.log"
    
    # Generate RTTM
    if [[ -f "${output_dir}/logdir/output/diarize.scp" ]]; then
        python3 "${MSDWILD_DIR}/pyscripts/utils/make_rttm.py" \
            --median ${MEDIAN} \
            --threshold ${THRESHOLD} \
            --frame_shift 256 \
            --subsampling 1 \
            --sampling_rate 16000 \
            "${output_dir}/logdir/output/diarize.scp" \
            "${output_dir}/hyp.rttm"
        log "Generated: ${output_dir}/hyp.rttm"
    else
        log "ERROR: No diarize.scp generated for ${output_name}"
    fi
}

run_inference_8k() {
    local model_dir=$1
    local data_dir=$2
    local output_name=$3
    local output_dir="${model_dir}/diarized_${output_name}"
    
    log "Running inference (8k): ${model_dir##*/} on ${output_name}"
    
    mkdir -p "${output_dir}/logdir"
    
    python3 "${BUG_FREE_ESPNET}/espnet2/bin/diar_inference.py" \
        --ngpu 1 \
        --fs 8k \
        --data_path_and_name_and_type "${data_dir}/wav.scp,speech,sound" \
        --key_file "${data_dir}/wav.scp" \
        --train_config "${model_dir}/config.yaml" \
        --model_file "${model_dir}/valid.acc.best.pth" \
        --output_dir "${output_dir}/logdir/output" \
        --segment_size 60 \
        2>&1 | tee "${output_dir}/inference.log"
    
    # Generate RTTM
    if [[ -f "${output_dir}/logdir/output/diarize.scp" ]]; then
        python3 "${MSDWILD_DIR}/pyscripts/utils/make_rttm.py" \
            --median ${MEDIAN} \
            --threshold ${THRESHOLD} \
            --frame_shift 128 \
            --subsampling 1 \
            --sampling_rate 8000 \
            "${output_dir}/logdir/output/diarize.scp" \
            "${output_dir}/hyp.rttm"
        log "Generated: ${output_dir}/hyp.rttm"
    else
        log "ERROR: No diarize.scp generated for ${output_name}"
    fi
}

# =============================================================================
# Scoring Functions
# =============================================================================
compute_der() {
    local hyp_rttm=$1
    local ref_rttm=$2
    local name=$3
    
    if [[ ! -f "${hyp_rttm}" ]]; then
        log_result "${name}: ERROR - hyp.rttm not found"
        return
    fi
    
    if [[ ! -f "${ref_rttm}" ]]; then
        log_result "${name}: ERROR - reference rttm not found"
        return
    fi
    
    # Use pyannote.metrics for DER calculation
    local der=$(python3 -c "
from pyannote.core import Annotation, Segment
from pyannote.metrics.diarization import DiarizationErrorRate

def load_rttm(path):
    annotations = {}
    with open(path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 8 and parts[0] == 'SPEAKER':
                file_id = parts[1]
                start = float(parts[3])
                duration = float(parts[4])
                speaker = parts[7]
                if file_id not in annotations:
                    annotations[file_id] = Annotation(uri=file_id)
                annotations[file_id][Segment(start, start + duration)] = speaker
    return annotations

ref = load_rttm('${ref_rttm}')
hyp = load_rttm('${hyp_rttm}')

metric = DiarizationErrorRate(collar=${COLLAR}, skip_overlap=False)
total_der = 0
total_duration = 0

for file_id in ref:
    if file_id in hyp:
        der = metric(ref[file_id], hyp[file_id])
        total_der += metric.accumulated_['diarization error rate']
        total_duration += metric.accumulated_['total']
        metric.reset()

if total_duration > 0:
    print(f'{100 * total_der / total_duration:.2f}')
else:
    print('N/A')
" 2>/dev/null || echo "ERROR")
    
    log_result "${name}: ${der}%"
}

# =============================================================================
# Data Preparation
# =============================================================================
prepare_data() {
    log "Preparing evaluation data..."
    
    cd "${MSDWILD_DIR}"
    
    # Prepare DiariST data (16kHz)
    if [[ ! -d "dump/raw/diarist_dev" ]]; then
        mkdir -p dump/raw/diarist_dev dump/raw/diarist_test
        cp "${DIARIST_EVAL_DIR}/16k/dev/"* dump/raw/diarist_dev/
        cp "${DIARIST_EVAL_DIR}/16k/test/"* dump/raw/diarist_test/
        echo "raw" > dump/raw/diarist_dev/feats_type
        echo "raw" > dump/raw/diarist_test/feats_type
        log "Prepared DiariST data (16kHz)"
    fi
    
    # Prepare LibriMix data (16kHz upsampled) - if not exists
    if [[ ! -d "dump/raw/librimix_dev_16k" ]]; then
        log "Note: librimix_dev_16k needs to be prepared manually (resample from 8kHz)"
    fi
    
    cd "${LIBRIMIX_DIR}"
    
    # Prepare DiariST data (8kHz)
    if [[ ! -d "dump/raw/diarist_dev" ]]; then
        mkdir -p dump/raw/diarist_dev dump/raw/diarist_test
        cp "${DIARIST_EVAL_DIR}/8k/dev/"* dump/raw/diarist_dev/
        cp "${DIARIST_EVAL_DIR}/8k/test/"* dump/raw/diarist_test/
        echo "raw" > dump/raw/diarist_dev/feats_type
        echo "raw" > dump/raw/diarist_test/feats_type
        log "Prepared DiariST data (8kHz)"
    fi
    
    # Prepare MSDWild data (8kHz downsampled) - if not exists
    if [[ ! -d "dump/raw/msdwild_dev_8k" ]]; then
        log "Note: msdwild_dev_8k needs to be prepared manually (resample from 16kHz)"
    fi
}

# =============================================================================
# Main Evaluation
# =============================================================================
main() {
    log "========================================"
    log "Starting Complete Cross-Dataset Evaluation"
    log "========================================"
    
    setup_env
    prepare_data
    
    log_result "========================================"
    log_result "DIARIZATION EVALUATION RESULTS"
    log_result "Collar: ${COLLAR}s, Threshold: ${THRESHOLD}, Median: ${MEDIAN}"
    log_result "Date: $(date)"
    log_result "========================================"
    log_result ""
    
    # =========================================================================
    # 1. MSDWild → MSDWild (In-Domain)
    # =========================================================================
    if [[ "${SKIP_INFERENCE}" != "true" ]]; then
        log "--- Evaluation 1: MSDWild → MSDWild ---"
        cd "${MSDWILD_DIR}"
        
        run_inference_16k "exp/diar_fair_eda" "dump/raw/dev_chunked" "msdwild_dev_fair_eda"
        run_inference_16k "exp/diar_full_eda" "dump/raw/dev_chunked" "msdwild_dev_full_eda"
    fi
    
    if [[ "${SKIP_SCORING}" != "true" ]]; then
        log_result "--- 1. MSDWild → MSDWild (In-Domain) ---"
        compute_der "exp/diar_fair_eda/diarized_msdwild_dev_fair_eda/hyp.rttm" \
                    "dump/raw/dev_chunked/rttm" \
                    "MSDWild→MSDWild (fair_eda)"
        compute_der "exp/diar_full_eda/diarized_msdwild_dev_full_eda/hyp.rttm" \
                    "dump/raw/dev_chunked/rttm" \
                    "MSDWild→MSDWild (full_eda)"
        log_result ""
    fi
    
    # =========================================================================
    # 2. MSDWild → LibriMix (Cross-Domain)
    # =========================================================================
    if [[ "${SKIP_INFERENCE}" != "true" ]]; then
        log "--- Evaluation 2: MSDWild → LibriMix ---"
        cd "${MSDWILD_DIR}"
        
        if [[ -d "dump/raw/librimix_dev_16k" ]]; then
            run_inference_16k "exp/diar_fair_eda" "dump/raw/librimix_dev_16k" "librimix_dev_16k"
            run_inference_16k "exp/diar_full_eda" "dump/raw/librimix_dev_16k" "librimix_dev_16k_full"
        else
            log "SKIP: librimix_dev_16k not prepared"
        fi
    fi
    
    if [[ "${SKIP_SCORING}" != "true" ]]; then
        log_result "--- 2. MSDWild → LibriMix (Cross-Domain) ---"
        if [[ -f "dump/raw/librimix_dev_16k/rttm" ]]; then
            compute_der "exp/diar_fair_eda/diarized_librimix_dev_16k/hyp.rttm" \
                        "dump/raw/librimix_dev_16k/rttm" \
                        "MSDWild→LibriMix (fair_eda)"
        fi
        log_result ""
    fi
    
    # =========================================================================
    # 3. LibriMix → MSDWild (Cross-Domain)
    # =========================================================================
    if [[ "${SKIP_INFERENCE}" != "true" ]]; then
        log "--- Evaluation 3: LibriMix → MSDWild ---"
        cd "${LIBRIMIX_DIR}"
        
        if [[ -d "dump/raw/msdwild_dev_8k" ]]; then
            run_inference_8k "exp_adapt/diar_train_diar_eda_adapt_raw" \
                            "dump/raw/msdwild_dev_8k" \
                            "msdwild_dev_8k"
        else
            log "SKIP: msdwild_dev_8k not prepared"
        fi
    fi
    
    if [[ "${SKIP_SCORING}" != "true" ]]; then
        log_result "--- 3. LibriMix → MSDWild (Cross-Domain) ---"
        cd "${LIBRIMIX_DIR}"
        if [[ -f "dump/raw/msdwild_dev_8k/rttm" ]]; then
            compute_der "exp_adapt/diar_train_diar_eda_adapt_raw/diarized_msdwild_dev_8k/hyp.rttm" \
                        "dump/raw/msdwild_dev_8k/rttm" \
                        "LibriMix→MSDWild (adapt_eda)"
        fi
        log_result ""
    fi
    
    # =========================================================================
    # 4. LibriMix → LibriMix (In-Domain)
    # =========================================================================
    if [[ "${SKIP_INFERENCE}" != "true" ]]; then
        log "--- Evaluation 4: LibriMix → LibriMix ---"
        cd "${LIBRIMIX_DIR}"
        
        run_inference_8k "exp_adapt/diar_train_diar_eda_adapt_raw" \
                        "dump/raw/dev" \
                        "dev_indomain"
    fi
    
    if [[ "${SKIP_SCORING}" != "true" ]]; then
        log_result "--- 4. LibriMix → LibriMix (In-Domain) ---"
        cd "${LIBRIMIX_DIR}"
        compute_der "exp_adapt/diar_train_diar_eda_adapt_raw/diarized_dev_indomain/hyp.rttm" \
                    "dump/raw/dev/rttm" \
                    "LibriMix→LibriMix (adapt_eda)"
        log_result ""
    fi
    
    # =========================================================================
    # 5. MSDWild → DiariST (Out-of-Domain)
    # =========================================================================
    if [[ "${SKIP_INFERENCE}" != "true" ]]; then
        log "--- Evaluation 5: MSDWild → DiariST ---"
        cd "${MSDWILD_DIR}"
        
        for model in fair_eda full_eda librimix_eda; do
            for split in diarist_dev diarist_test; do
                run_inference_16k "exp/diar_${model}" \
                                  "dump/raw/${split}" \
                                  "${split}_${model}"
            done
        done
    fi
    
    if [[ "${SKIP_SCORING}" != "true" ]]; then
        log_result "--- 5. MSDWild → DiariST (Out-of-Domain) ---"
        cd "${MSDWILD_DIR}"
        for model in fair_eda full_eda librimix_eda; do
            for split in diarist_dev diarist_test; do
                ref_rttm="dump/raw/${split}/rttm"
                compute_der "exp/diar_${model}/diarized_${split}_${model}/hyp.rttm" \
                            "${ref_rttm}" \
                            "MSDWild→${split} (${model})"
            done
        done
        log_result ""
    fi
    
    # =========================================================================
    # 6. LibriMix → DiariST (Out-of-Domain)
    # =========================================================================
    if [[ "${SKIP_INFERENCE}" != "true" ]]; then
        log "--- Evaluation 6: LibriMix → DiariST ---"
        cd "${LIBRIMIX_DIR}"
        
        for split in diarist_dev diarist_test; do
            run_inference_8k "exp_adapt/diar_train_diar_eda_adapt_raw" \
                            "dump/raw/${split}" \
                            "${split}"
        done
    fi
    
    if [[ "${SKIP_SCORING}" != "true" ]]; then
        log_result "--- 6. LibriMix → DiariST (Out-of-Domain) ---"
        cd "${LIBRIMIX_DIR}"
        for split in diarist_dev diarist_test; do
            ref_rttm="dump/raw/${split}/rttm"
            compute_der "exp_adapt/diar_train_diar_eda_adapt_raw/diarized_${split}/hyp.rttm" \
                        "${ref_rttm}" \
                        "LibriMix→${split} (adapt_eda)"
        done
        log_result ""
    fi
    
    # =========================================================================
    # Summary
    # =========================================================================
    log_result "========================================"
    log_result "EVALUATION COMPLETE"
    log_result "========================================"
    log_result "Results saved to: ${RESULTS_FILE}"
    log_result "Logs saved to: ${LOG_DIR}/complete_eval.log"
    
    log "========================================"
    log "All Evaluations Complete"
    log "========================================"
    
    # Display results
    echo ""
    echo "=== FINAL RESULTS ==="
    cat "${RESULTS_FILE}"
}

# Run main
main
