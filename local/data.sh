#!/usr/bin/env bash

# MSDWILD Data Preparation Script
# Converts MSDWILD dataset to ESPnet diarization format

set -e
set -u
set -o pipefail

log() {
    local fname=${BASH_SOURCE[1]##*/}
    echo -e "$(date '+%Y-%m-%dT%H:%M:%S') (${fname}:${BASH_LINENO[0]}:${FUNCNAME[1]}) $*"
}

. ./path.sh || exit 1
. ./cmd.sh || exit 1
. ./db.sh || exit 1

# Check MSDWILD path
if [ -z "${MSDWILD:-}" ]; then
    log "Error: MSDWILD path not set in db.sh"
    log "Please edit db.sh and set: MSDWILD=/path/to/MSDWILD"
    exit 1
fi

if [ ! -d "${MSDWILD}" ]; then
    log "Error: MSDWILD directory not found: ${MSDWILD}"
    exit 1
fi

# Check required subdirectories (MSDWILD server structure)
if [ ! -d "${MSDWILD}/raw_wav" ]; then
    log "Error: WAV directory not found: ${MSDWILD}/raw_wav"
    exit 1
fi

if [ ! -d "${MSDWILD}/rttm_label" ]; then
    log "Error: RTTM directory not found: ${MSDWILD}/rttm_label"
    exit 1
fi

log "Starting MSDWILD data preparation..."
log "MSDWILD directory: ${MSDWILD}"

# Run the Python data preparation script
python3 local/prepare_msdwild.py \
    --msdwild_dir "${MSDWILD}" \
    --output_dir data \
    --create_2spk_subset

# Fix data directories using Kaldi utils
log "Fixing data directories..."
for dir in data/train data/dev data/test data/train_2spk data/dev_2spk; do
    if [ -d "${dir}" ]; then
        utils/fix_data_dir.sh "${dir}" || true
        log "Fixed: ${dir}"
    fi
done

# Chunk long recordings to prevent OOM during training
# This creates new datasets with "_chunked" suffix
log "Chunking long recordings (max 60s) to prevent OOM..."
max_chunk_duration=60

for split in train_2spk dev_2spk; do
    input_dir="data/${split}"
    output_dir="data/${split}_chunked"

    if [ -d "${input_dir}" ]; then
        log "Chunking ${split}..."
        python3 local/chunk_data.py \
            --data_dir "${input_dir}" \
            --output_dir "${output_dir}" \
            --max_duration ${max_chunk_duration}

        # Fix the chunked data directory
        utils/fix_data_dir.sh "${output_dir}" || true
        log "Created chunked dataset: ${output_dir}"
    fi
done

log "Data preparation complete!"
log "Created splits:"
for dir in data/train data/dev data/test data/train_2spk data/dev_2spk data/train_2spk_chunked data/dev_2spk_chunked; do
    if [ -d "${dir}" ]; then
        count=$(wc -l < "${dir}/wav.scp" 2>/dev/null || echo 0)
        log "  ${dir}: ${count} recordings"
    fi
done
