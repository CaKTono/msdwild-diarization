#\!/usr/bin/env bash

# MSDWILD Speaker Diarization Recipe
# Using EEND-EDA (End-to-End Neural Diarization with Encoder-Decoder Attractors)
#
# Training Pipeline:
#   Stage 1: Data preparation (includes chunking all datasets)
#   Stage 2: Prepare data and collect stats (using full chunked data as superset)
#   Stage 3: Pre-training on 2-speaker subset
#   Stage 4: Adaptation on full dataset (variable speakers)
#   Stage 5: Inference and DER evaluation

set -e
set -u
set -o pipefail

log() {
    local fname=${BASH_SOURCE[1]##*/}
    echo -e "$(date '+%Y-%m-%dT%H:%M:%S') (${fname}:${BASH_LINENO[0]}:${FUNCNAME[1]}) $*"
}

# Stage control
stage=1
stop_stage=5

# Number of GPUs (adjust based on your setup)
ngpu=2          # GPUs for pre-training
ngpu_adapt=1    # GPUs for adaptation (must be 1 due to batch_size=1)

# Parallel jobs
nj=32
inference_nj=16

# Chunking parameters
max_chunk_duration=60  # seconds

# Parse command line options
. utils/parse_options.sh || exit 1

log "MSDWILD Speaker Diarization Training"
log "Stage: ${stage} -> ${stop_stage}"

# ============================================================
# Stage 1: Data preparation + Chunking
# ============================================================
if [ ${stage} -le 1 ] && [ ${stop_stage} -ge 1 ]; then
    log "Stage 1: Data preparation"
    ./local/data.sh

    # Chunk full datasets (in addition to 2spk which data.sh already chunks)
    log "Chunking full train/dev datasets..."
    for split in train dev; do
        if [ -d "data/${split}" ] && [ \! -d "data/${split}_chunked" ]; then
            python3 local/chunk_data.py \
                --data_dir "data/${split}" \
                --output_dir "data/${split}_chunked" \
                --max_duration ${max_chunk_duration}
            utils/fix_data_dir.sh "data/${split}_chunked" || true
            log "Created: data/${split}_chunked"
        fi
    done
fi

# ============================================================
# Stage 2: Format data and collect stats (using superset)
# ============================================================
if [ ${stage} -le 2 ] && [ ${stop_stage} -ge 2 ]; then
    log "Stage 2: Preparing data and collecting stats (using full chunked superset)"

    # Use full chunked data (superset) for stats - works for both pretrain and adapt
    ./diar.sh \
        --stage 2 \
        --stop_stage 4 \
        --ngpu 1 \
        --nj ${nj} \
        --fs 16k \
        --hop_length 256 \
        --feats_type raw \
        --audio_format wav \
        --train_set train_chunked \
        --valid_set dev_chunked \
        --test_sets "test" \
        --diar_config conf/tuning/train_diar_eda_adapt.yaml \
        --diar_tag full_eda

    # Also format the 2spk_chunked data (reuses stats from superset)
    log "Formatting 2-speaker chunked data..."
    ./diar.sh \
        --stage 2 \
        --stop_stage 3 \
        --ngpu 1 \
        --nj ${nj} \
        --fs 16k \
        --hop_length 256 \
        --feats_type raw \
        --audio_format wav \
        --train_set train_2spk_chunked \
        --valid_set dev_2spk_chunked \
        --test_sets "test" \
        --diar_config conf/tuning/train_diar_eda_pretrain.yaml \
        --diar_tag pretrain_2spk

    # Fix RTTM files - restore original speaker labels
    log "Fixing RTTM files..."
    for dset in train_chunked dev_chunked train_2spk_chunked dev_2spk_chunked; do
        if [ -f "data/${dset}/rttm" ] && [ -d "dump/raw/${dset}" ]; then
            cp "data/${dset}/rttm" "dump/raw/${dset}/rttm"
            python3 pyscripts/utils/convert_rttm.py \
                --rttm "dump/raw/${dset}/rttm" \
                --wavscp "dump/raw/${dset}/wav.scp" \
                --output_path "dump/raw/${dset}" \
                --sampling_rate 16k
            log "Fixed RTTM for ${dset}"
        fi
    done

    log "Data preparation complete. Stats in exp/diar_stats_16k/"
fi

# ============================================================
# Stage 3: Pre-training on 2-speaker subset
# ============================================================
if [ ${stage} -le 3 ] && [ ${stop_stage} -ge 3 ]; then
    log "Stage 3: Pre-training on 2-speaker subset"

    ./diar.sh \
        --stage 5 \
        --stop_stage 5 \
        --ngpu ${ngpu} \
        --nj ${nj} \
        --fs 16k \
        --hop_length 256 \
        --feats_type raw \
        --audio_format wav \
        --train_set train_2spk_chunked \
        --valid_set dev_2spk_chunked \
        --test_sets "test" \
        --diar_config conf/tuning/train_diar_eda_pretrain.yaml \
        --diar_tag pretrain_2spk

    log "Pre-training complete: exp/diar_pretrain_2spk/"
fi

# ============================================================
# Stage 4: Adaptation on full dataset (variable speakers)
# ============================================================
if [ ${stage} -le 4 ] && [ ${stop_stage} -ge 4 ]; then
    log "Stage 4: Adaptation on full dataset (variable speakers)"

    # Initialize from pretrained model if available
    pretrain_model="exp/diar_pretrain_2spk/valid.acc.best.pth"
    init_args=""
    if [ -f "${pretrain_model}" ]; then
        log "Initializing from pretrained model: ${pretrain_model}"
        init_args="--init_param ${pretrain_model}"
    else
        log "WARNING: No pretrained model found, training from scratch"
    fi

    ./diar.sh \
        --stage 5 \
        --stop_stage 5 \
        --ngpu ${ngpu_adapt} \
        --nj ${nj} \
        --fs 16k \
        --hop_length 256 \
        --feats_type raw \
        --audio_format wav \
        --train_set train_chunked \
        --valid_set dev_chunked \
        --test_sets "test" \
        --diar_config conf/tuning/train_diar_eda_adapt.yaml \
        --diar_args "${init_args}" \
        --diar_tag full_eda

    log "Adaptation complete: exp/diar_full_eda/"
fi

# ============================================================
# Stage 5: Inference and scoring
# ============================================================
if [ ${stage} -le 5 ] && [ ${stop_stage} -ge 5 ]; then
    log "Stage 5: Inference and DER evaluation"

    # Determine which model to use
    if [ -d "exp/diar_full_eda" ]; then
        diar_tag="full_eda"
    elif [ -d "exp/diar_pretrain_2spk" ]; then
        diar_tag="pretrain_2spk"
    else
        log "Error: No trained model found"
        exit 1
    fi

    log "Using model: exp/diar_${diar_tag}/"

    ./diar.sh \
        --stage 6 \
        --stop_stage 7 \
        --ngpu 1 \
        --inference_nj ${inference_nj} \
        --fs 16k \
        --hop_length 256 \
        --train_set train_chunked \
        --valid_set dev_chunked \
        --test_sets "dev test" \
        --inference_config conf/decode_diar_eda.yaml \
        --diar_tag "${diar_tag}" \
        --collar 0.25 \
        --frame_shift 256

    log "Evaluation complete\!"
    log "Results: exp/diar_${diar_tag}/RESULTS.md"
fi

log "MSDWILD diarization recipe complete\!"
