# DiariST Cross-Dataset Diarization Evaluation - Complete Documentation

**Last Updated**: 2026-01-05  
**Author**: Auto-generated from evaluation pipeline analysis

---

## Table of Contents
1. [Executive Summary](#1-executive-summary)
2. [Model Overview](#2-model-overview)
3. [Dataset Locations](#3-dataset-locations)
4. [Inference Results Map](#4-inference-results-map)
5. [Complete Results Table](#5-complete-results-table)
6. [Critical: EDA Bug Fix](#6-critical-eda-bug-fix)
7. [Decode Configurations](#7-decode-configurations)
8. [Scoring Methodology](#8-scoring-methodology)
9. [Reproducible Commands](#9-reproducible-commands)
10. [File Structure](#10-file-structure)

---

## 1. Executive Summary

### Key Findings
| Metric | Value |
|--------|-------|
| Best In-domain DER (MSDWild) | 10.81% (full_eda) |
| Best In-domain DER (LibriMix) | 8.15% (adapt_eda) |
| Cross-domain DER (MSDWild→LibriMix) | 56.96% |
| Cross-domain DER (LibriMix→MSDWild) | 134.31% |
| DiariST DER (best MSDWild model) | 69.30% (full_eda on test) |

### Conclusion
Models show **poor cross-domain generalization**. In-domain performance is acceptable (~8-11% DER), but performance degrades significantly (57-134% DER) when applied to different data distributions.

---

## 2. Model Overview

### 2.1 MSDWild Models (16kHz)

All trained on MSDWild data at 16kHz sample rate.

| Model | Config | Initialized From | Description |
|-------|--------|------------------|-------------|
| `diar_fair_eda` | train_diar_fair_adapt.yaml | diar_fair_msdwild/valid.acc.best.pth | MSDWild fair subset |
| `diar_full_eda` | train_diar_eda_adapt.yaml | diar_pretrain_2spk/valid.acc.best.pth | MSDWild full dataset |
| `diar_librimix_eda` | train_diar_librimix_adapt.yaml | diar_librimix_identical/valid.acc.best.pth | MSDWild with LibriMix-style init |

**Model Path**: `/home/zhouzhencheng/espnet/egs2/msdwild/diar1/exp/`

### 2.2 LibriMix Model (8kHz)

| Model | Config | Initialized From | Description |
|-------|--------|------------------|-------------|
| `adapt_eda` | train_diar_eda_adapt.yaml | diar_train_diar_eda_raw/valid.acc.ave_10best.pth | LibriMix 3-speaker mixtures |

**Model Path**: `/home/zhouzhencheng/storage/espnet/egs2/librimix/diar1/exp_adapt/diar_train_diar_eda_adapt_raw/`

### 2.3 Architecture (Common)
- **Encoder**: 4-block Transformer (256 output dim, 512 linear units, 4 heads)
- **Attractor**: RNN-based (EEND-EDA style, 256 units, 1 layer)
- **Frontend**: 512 FFT, 256 hop length
- **Training**: Adam optimizer, lr=0.0001, 50 epochs

---

## 3. Dataset Locations

### 3.1 Training Data

| Dataset | Sample Rate | Path |
|---------|-------------|------|
| MSDWild (chunked) | 16kHz | `~/espnet/egs2/msdwild/diar1/dump/raw/train_chunked/` |
| LibriMix | 8kHz | `~/storage/espnet/egs2/librimix/diar1/dump/raw/train/` |

### 3.2 Evaluation Data

| Dataset | Sample Rate | Path |
|---------|-------------|------|
| MSDWild dev | 16kHz | `~/espnet/egs2/msdwild/diar1/dump/raw/dev_chunked/` |
| LibriMix dev | 8kHz | `~/storage/espnet/egs2/librimix/diar1/dump/raw/dev/` |
| DiariST dev (16k) | 16kHz | `~/storage/DiariST/espnet_eval/16k/dev/` |
| DiariST test (16k) | 16kHz | `~/storage/DiariST/espnet_eval/16k/test/` |
| DiariST dev (8k) | 8kHz | `~/storage/DiariST/espnet_eval/8k/dev/` |
| DiariST test (8k) | 8kHz | `~/storage/DiariST/espnet_eval/8k/test/` |

### 3.3 Cross-Domain Resampled Data

| Dataset | Sample Rate | Path |
|---------|-------------|------|
| LibriMix dev (16k) | 16kHz | `~/espnet/egs2/msdwild/diar1/dump/raw/librimix_dev_16k/` |
| MSDWild dev (8k) | 8kHz | `~/storage/espnet/egs2/librimix/diar1/dump/raw/msdwild_dev_8k/` |

---

## 4. Inference Results Map

### 4.1 MSDWild Models → Various Datasets

**Base Path**: `/home/zhouzhencheng/espnet/egs2/msdwild/diar1/exp/`

| Model | Test Set | Result Directory | Output File |
|-------|----------|------------------|-------------|
| fair_eda | MSDWild dev | `diar_fair_eda/diarized_msdwild_dev_fair_eda/` | hyp.rttm |
| fair_eda | DiariST dev | `diar_fair_eda/diarized_diarist_dev_fair_eda/` | hyp.rttm |
| fair_eda | DiariST test | `diar_fair_eda/diarized_diarist_test_fair_eda/` | hyp.rttm |
| fair_eda | LibriMix dev | `diar_fair_eda/diarized_librimix_dev_16k/` | hyp.rttm |
| full_eda | MSDWild dev | `diar_full_eda/diarized_msdwild_dev_full_eda/` | hyp.rttm |
| full_eda | DiariST dev | `diar_full_eda/diarized_diarist_dev_full_eda/` | hyp.rttm |
| full_eda | DiariST test | `diar_full_eda/diarized_diarist_test_full_eda/` | hyp.rttm |
| full_eda | LibriMix dev | `diar_full_eda/diarized_librimix_dev_16k/` | hyp.rttm |
| librimix_eda | DiariST dev | `diar_librimix_eda/diarized_diarist_dev_librimix_eda/` | hyp.rttm |
| librimix_eda | DiariST test | `diar_librimix_eda/diarized_diarist_test_librimix_eda/` | hyp.rttm |

### 4.2 LibriMix Model → Various Datasets

**Base Path**: `/home/zhouzhencheng/storage/espnet/egs2/librimix/diar1/exp_adapt/diar_train_diar_eda_adapt_raw/`

| Model | Test Set | Result Directory | Output File |
|-------|----------|------------------|-------------|
| adapt_eda | LibriMix dev | `diarized_dev_indomain/` | hyp.rttm |
| adapt_eda | MSDWild dev (8k) | `diarized_msdwild_dev_8k/` | hyp.rttm |

---

## 5. Complete Results Table

### 5.1 In-Domain Evaluation

| Train Data | Test Data | Model | DER% | Notes |
|------------|-----------|-------|------|-------|
| MSDWild | MSDWild dev | fair_eda | 10.89% | Fair subset |
| MSDWild | MSDWild dev | full_eda | **10.81%** | Full dataset |
| LibriMix | LibriMix dev | adapt_eda | **8.15%** | Best in-domain |

### 5.2 Cross-Domain Evaluation

| Train Data | Test Data | Model | DER% | Notes |
|------------|-----------|-------|------|-------|
| MSDWild | LibriMix dev (16k) | fair_eda | 56.96% | Poor generalization |
| LibriMix | MSDWild dev (8k) | adapt_eda | 134.31% | Very poor generalization |

### 5.3 DiariST Evaluation (Out-of-Domain)

| Train Data | Test Data | Model | DER% | Notes |
|------------|-----------|-------|------|-------|
| MSDWild | DiariST-dev | fair_eda | 73.53% | |
| MSDWild | DiariST-dev | full_eda | 71.71% | |
| MSDWild | DiariST-dev | librimix_eda | TBD | Needs scoring |
| MSDWild | DiariST-test | fair_eda | 71.08% | |
| MSDWild | DiariST-test | full_eda | **69.30%** | Best on DiariST |
| MSDWild | DiariST-test | librimix_eda | TBD | Needs scoring |
| LibriMix | DiariST-dev (8k) | adapt_eda | TBD | Needs evaluation |
| LibriMix | DiariST-test (8k) | adapt_eda | TBD | Needs evaluation |

---

## 6. Critical: EDA Bug Fix

### Problem
EEND-EDA fails on audio segments longer than ~60 seconds, incorrectly estimating only 1 speaker regardless of actual speaker count.

### Solution
1. Use `segment_size: 60` in decode configuration
2. Use bug-free ESPnet from `/data/zhouzhencheng/espnet` for inference

### Affected Versions
- Home directory ESPnet (`~/espnet`) has the bug
- `/data/zhouzhencheng/espnet` is the bug-free version

---

## 7. Decode Configurations

### 7.1 EDA with Segmentation (Recommended)
**File**: `conf/decode_diar_eda_segment.yaml`
```yaml
# EDA inference with 60s segmentation (matches training)
fs: 16000
segment_size: 60
# num_spk NOT specified - let EDA estimate per segment
```

### 7.2 Fixed 2-Speaker with Segmentation
**File**: `conf/decode_diar_2spk_segment.yaml`
```yaml
# EEND-EDA Inference Configuration
# 2 speakers (matching training), 60-second segments
fs: 16000
segment_size: 60
num_spk: 2
```

### 7.3 Standard EDA (No Segmentation)
**File**: `conf/decode_diar_eda.yaml`
```yaml
# EEND-EDA Inference Configuration for MSDWILD
fs: 16000
# num_spk: Uncomment and set a value to force fixed speaker count
```

---

## 8. Scoring Methodology

### 8.1 DER Calculation Pipeline

1. **Inference** → Generates `diarize.scp` (frame-level predictions)
2. **RTTM Generation** → Converts to `hyp.rttm` using `make_rttm.py`
3. **Scoring** → Uses `md-eval.pl` via `score_der.sh`

### 8.2 Scoring Parameters

| Parameter | Value | Notes |
|-----------|-------|-------|
| Collar | 0.25s | Forgiveness window around reference boundaries |
| Frame Shift | 256 (16kHz) / 128 (8kHz) | Matches frontend hop_length |
| Thresholds | 0.3, 0.4, 0.5, 0.6, 0.7 | Voice activity thresholds |
| Median Filter | 1, 11 | Smoothing window sizes |

### 8.3 RTTM Generation Command
```bash
python3 pyscripts/utils/make_rttm.py \
    --median 1 \
    --threshold 0.5 \
    --frame_shift 256 \
    --subsampling 1 \
    --sampling_rate 16000 \
    <diarize.scp> <output.rttm>
```

### 8.4 DER Scoring Command
```bash
scripts/utils/score_der.sh \
    --collar 0.25 --fs 16k --frame_shift 256 \
    <scoring_dir> <diarize.scp> <reference.rttm>
```

---

## 9. Reproducible Commands

### 9.1 Environment Setup
```bash
cd /home/zhouzhencheng/espnet/egs2/msdwild/diar1
source ~/miniconda3/etc/profile.d/conda.sh && conda activate espnet

# Use bug-free ESPnet for inference
export PYTHONPATH=/data/zhouzhencheng/espnet:$PYTHONPATH
```

### 9.2 MSDWild → MSDWild (In-Domain)
```bash
# Run inference
python3 /data/zhouzhencheng/espnet/espnet2/bin/diar_inference.py \
    --ngpu 1 --fs 16k \
    --data_path_and_name_and_type dump/raw/dev_chunked/wav.scp,speech,sound \
    --key_file dump/raw/dev_chunked/wav.scp \
    --train_config exp/diar_fair_eda/config.yaml \
    --model_file exp/diar_fair_eda/valid.acc.best.pth \
    --output_dir exp/diar_fair_eda/diarized_msdwild_dev_fair_eda/logdir/output \
    --config conf/decode_diar_eda_segment.yaml

# Generate RTTM
python3 pyscripts/utils/make_rttm.py \
    --median 1 --threshold 0.5 --frame_shift 256 --sampling_rate 16000 \
    exp/diar_fair_eda/diarized_msdwild_dev_fair_eda/logdir/output/diarize.scp \
    exp/diar_fair_eda/diarized_msdwild_dev_fair_eda/hyp.rttm
```

### 9.3 MSDWild → DiariST
```bash
# Ensure DiariST data is prepared
mkdir -p dump/raw/diarist_dev dump/raw/diarist_test
cp /home/zhouzhencheng/storage/DiariST/espnet_eval/16k/dev/* dump/raw/diarist_dev/
cp /home/zhouzhencheng/storage/DiariST/espnet_eval/16k/test/* dump/raw/diarist_test/

# Run inference on DiariST dev
python3 /data/zhouzhencheng/espnet/espnet2/bin/diar_inference.py \
    --ngpu 1 --fs 16k \
    --data_path_and_name_and_type dump/raw/diarist_dev/wav.scp,speech,sound \
    --key_file dump/raw/diarist_dev/wav.scp \
    --train_config exp/diar_fair_eda/config.yaml \
    --model_file exp/diar_fair_eda/valid.acc.best.pth \
    --output_dir exp/diar_fair_eda/diarized_diarist_dev/logdir/output \
    --config conf/decode_diar_eda_segment.yaml
```

### 9.4 LibriMix → MSDWild (Cross-Domain 8kHz)
```bash
cd /home/zhouzhencheng/storage/espnet/egs2/librimix/diar1

# Prepare MSDWild data at 8kHz (already done in dump/raw/msdwild_dev_8k/)

python3 /data/zhouzhencheng/espnet/espnet2/bin/diar_inference.py \
    --ngpu 1 --fs 8k \
    --data_path_and_name_and_type dump/raw/msdwild_dev_8k/wav.scp,speech,sound \
    --key_file dump/raw/msdwild_dev_8k/wav.scp \
    --train_config exp_adapt/diar_train_diar_eda_adapt_raw/config.yaml \
    --model_file exp_adapt/diar_train_diar_eda_adapt_raw/valid.acc.best.pth \
    --output_dir exp_adapt/diar_train_diar_eda_adapt_raw/diarized_msdwild_dev_8k/logdir/output \
    --segment_size 60
```

---

## 10. File Structure

```
/home/zhouzhencheng/espnet/egs2/msdwild/diar1/
├── conf/
│   ├── decode_diar_eda.yaml           # Standard EDA config
│   ├── decode_diar_eda_segment.yaml   # EDA with 60s segments (RECOMMENDED)
│   ├── decode_diar_2spk_segment.yaml  # Fixed 2-speaker
│   └── tuning/
│       ├── train_diar_fair_adapt.yaml
│       ├── train_diar_eda_adapt.yaml
│       └── train_diar_librimix_adapt.yaml
├── dump/raw/
│   ├── train_chunked/                 # MSDWild training data
│   ├── dev_chunked/                   # MSDWild validation data
│   ├── diarist_dev/                   # DiariST dev (16kHz)
│   ├── diarist_test/                  # DiariST test (16kHz)
│   └── librimix_dev_16k/              # LibriMix upsampled to 16kHz
├── exp/
│   ├── diar_fair_eda/
│   │   ├── config.yaml
│   │   ├── valid.acc.best.pth
│   │   ├── diarized_msdwild_dev_fair_eda/
│   │   ├── diarized_diarist_dev_fair_eda/
│   │   ├── diarized_diarist_test_fair_eda/
│   │   └── diarized_librimix_dev_16k/
│   ├── diar_full_eda/
│   │   └── [similar structure]
│   └── diar_librimix_eda/
│       └── [similar structure]
├── logs/
│   ├── cross_eval.log
│   └── cross_eval_stdout.log
├── run_diarist_evaluation.sh          # DiariST evaluation script
├── run_proper_eval.sh                 # Proper evaluation script
└── DIARIST_EVALUATION_COMPLETE.md     # This documentation

/home/zhouzhencheng/storage/espnet/egs2/librimix/diar1/
├── dump/raw/
│   ├── dev/                           # LibriMix dev (8kHz)
│   ├── dev3/                          # LibriMix dev variant
│   └── msdwild_dev_8k/                # MSDWild downsampled to 8kHz
└── exp_adapt/diar_train_diar_eda_adapt_raw/
    ├── config.yaml
    ├── valid.acc.best.pth
    ├── diarized_dev_indomain/
    └── diarized_msdwild_dev_8k/

/home/zhouzhencheng/storage/DiariST/espnet_eval/
├── 8k/                                # For LibriMix model
│   ├── dev/
│   └── test/
├── 16k/                               # For MSDWild models
│   ├── dev/
│   └── test/
└── README.md

/data/zhouzhencheng/espnet/             # Bug-free ESPnet installation
```

---

## Appendix A: Pyannote Import Fix

The original `~/pyannote` directory was renamed to `~/pyannote_local_backup` to prevent import conflicts with the installed pyannote package.

## Appendix B: Training Logs

Training logs are available at:
- `exp/diar_fair_eda/train.log`
- `exp/diar_full_eda/train.log`
- `exp/diar_librimix_eda/train.log`

Use `visualize_training.py` to generate training progress plots.

---

*End of Documentation*
