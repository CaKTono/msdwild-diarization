# MSDWild Speaker Diarization (EEND-EDA)

ESPnet2 recipe for end-to-end neural diarization on the MSDWild dataset.

## Results
| Model | MSDWild Dev | DiariST Test |
|-------|-------------|--------------|
| full_eda | 10.41% | 69.30% |

## Quick Start
```bash
# Install ESPnet2 first, then:
./local/data.sh          # Prepare data
./run.sh --stage 1-5     # Train
./run.sh --stage 6-7     # Evaluate
```

### Important
Use `segment_size: 60` in decode config for audio >60s (EDA bug fix).

See `DIARIST_EVALUATION_COMPLETE.md` for details.
