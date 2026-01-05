#!/usr/bin/env python3
"""
MSDWILD Data Preparation Script for ESPnet Diarization

This script converts MSDWILD dataset format to ESPnet diar1 format:
1. Converts 10-field RTTM to 9-field RTTM
2. Generates wav.scp, utt2spk, spk2utt, reco2dur
3. Creates speaker-count filtered subsets (e.g., train_2spk)

MSDWILD RTTM format (10 fields):
    SPEAKER <file_id> 0 <start> <duration> <NA> <NA> <spk_id> <NA> <NA>

ESPnet RTTM format (9 fields):
    SPEAKER <file_id> 0 <start> <duration> <NA> <NA> <spk_id> <NA>
"""

import argparse
import os
import re
from collections import defaultdict
from pathlib import Path

import soundfile as sf


def parse_rttm(rttm_path):
    """
    Parse MSDWILD RTTM file (10 fields) and return structured data.

    Returns:
        dict: {recording_id: [(spk_id, start, duration), ...]}
    """
    data = defaultdict(list)

    with open(rttm_path, 'r') as f:
        for line in f:
            fields = re.split(r'\s+', line.strip())

            # MSDWILD has 10 fields, we need to handle both 9 and 10
            if len(fields) < 9:
                continue

            label_type = fields[0]
            if label_type != 'SPEAKER':
                continue

            rec_id = fields[1]
            start = float(fields[3])
            duration = float(fields[4])
            spk_id = fields[7]

            data[rec_id].append((spk_id, start, duration))

    return data


def get_speaker_count(segments):
    """Count unique speakers in a list of segments."""
    speakers = set(spk_id for spk_id, _, _ in segments)
    return len(speakers)


def write_9field_rttm(data, output_path):
    """Write 9-field RTTM format."""
    with open(output_path, 'w') as f:
        for rec_id in sorted(data.keys()):
            for spk_id, start, duration in data[rec_id]:
                f.write(f"SPEAKER {rec_id} 0 {start:.6f} {duration:.6f} <NA> <NA> {spk_id} <NA>\n")


def write_wav_scp(rec_ids, wav_dir, output_path):
    """Write wav.scp file."""
    with open(output_path, 'w') as f:
        for rec_id in sorted(rec_ids):
            wav_path = os.path.join(wav_dir, f"{rec_id}.wav")
            f.write(f"{rec_id} {wav_path}\n")


def write_utt2spk(rec_ids, output_path):
    """Write utt2spk file (for diarization, utt_id = spk_id = rec_id)."""
    with open(output_path, 'w') as f:
        for rec_id in sorted(rec_ids):
            f.write(f"{rec_id} {rec_id}\n")


def write_spk2utt(rec_ids, output_path):
    """Write spk2utt file (for diarization, spk_id = utt_id = rec_id)."""
    with open(output_path, 'w') as f:
        for rec_id in sorted(rec_ids):
            f.write(f"{rec_id} {rec_id}\n")


def write_reco2dur(rec_ids, wav_dir, output_path):
    """Write reco2dur file with actual audio durations."""
    with open(output_path, 'w') as f:
        for rec_id in sorted(rec_ids):
            wav_path = os.path.join(wav_dir, f"{rec_id}.wav")
            if os.path.exists(wav_path):
                info = sf.info(wav_path)
                duration = info.duration
            else:
                # Fallback: estimate from RTTM
                duration = 0.0
            f.write(f"{rec_id} {duration:.6f}\n")


def get_rttm_duration(segments):
    """Get recording duration from RTTM segments (max end time)."""
    if not segments:
        return 0.0
    return max(start + duration for _, start, duration in segments)


def write_segments(rttm_data, output_path):
    """Write segments file required by diar.sh.

    Format: <segment-id> <recording-id> <start-time> <end-time>
    For diarization, each recording is one segment covering the full duration.
    """
    with open(output_path, 'w') as f:
        for rec_id in sorted(rttm_data.keys()):
            duration = get_rttm_duration(rttm_data[rec_id])
            f.write(f"{rec_id} {rec_id} 0.000000 {duration:.6f}\n")


def prepare_split(rttm_data, wav_dir, output_dir, split_name,
                  filter_spk_count=None, rec_filter=None):
    """
    Prepare a data split.

    Args:
        rttm_data: Parsed RTTM data
        wav_dir: Path to WAV files
        output_dir: Base output directory
        split_name: Name of the split (e.g., 'train', 'train_2spk')
        filter_spk_count: If set, only include recordings with this speaker count
        rec_filter: Optional set of recording IDs to include
    """
    split_dir = os.path.join(output_dir, split_name)
    os.makedirs(split_dir, exist_ok=True)

    # Filter recordings
    filtered_data = {}
    for rec_id, segments in rttm_data.items():
        # Apply recording filter
        if rec_filter is not None and rec_id not in rec_filter:
            continue

        # Apply speaker count filter
        if filter_spk_count is not None:
            if get_speaker_count(segments) != filter_spk_count:
                continue

        # Check if WAV file exists
        wav_path = os.path.join(wav_dir, f"{rec_id}.wav")
        if not os.path.exists(wav_path):
            print(f"Warning: WAV file not found for {rec_id}, skipping")
            continue

        filtered_data[rec_id] = segments

    if not filtered_data:
        print(f"Warning: No recordings for split {split_name}")
        return

    rec_ids = set(filtered_data.keys())

    # Write all files
    write_9field_rttm(filtered_data, os.path.join(split_dir, 'rttm'))
    write_wav_scp(rec_ids, wav_dir, os.path.join(split_dir, 'wav.scp'))
    write_utt2spk(rec_ids, os.path.join(split_dir, 'utt2spk'))
    write_spk2utt(rec_ids, os.path.join(split_dir, 'spk2utt'))
    write_reco2dur(rec_ids, wav_dir, os.path.join(split_dir, 'reco2dur'))
    write_segments(filtered_data, os.path.join(split_dir, 'segments'))

    # Print statistics
    spk_counts = defaultdict(int)
    for rec_id, segments in filtered_data.items():
        spk_counts[get_speaker_count(segments)] += 1

    print(f"\n{split_name}: {len(rec_ids)} recordings")
    print(f"  Speaker count distribution:")
    for spk_count in sorted(spk_counts.keys()):
        print(f"    {spk_count} speakers: {spk_counts[spk_count]} recordings")


def main():
    parser = argparse.ArgumentParser(
        description='Prepare MSDWILD dataset for ESPnet diarization'
    )
    parser.add_argument(
        '--msdwild_dir',
        type=str,
        required=True,
        help='Path to MSDWILD dataset root directory'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        required=True,
        help='Output directory for prepared data'
    )
    parser.add_argument(
        '--create_2spk_subset',
        action='store_true',
        default=True,
        help='Create 2-speaker subsets for pre-training'
    )
    args = parser.parse_args()

    msdwild_dir = args.msdwild_dir
    output_dir = args.output_dir

    # Paths (MSDWILD server structure: raw_wav/ and rttm_label/)          
    rttm_dir = os.path.join(msdwild_dir, 'rttm_label')                    
    wav_dir = os.path.join(msdwild_dir, 'raw_wav')        

    # Check paths exist
    if not os.path.exists(rttm_dir):
        raise FileNotFoundError(f"RTTM directory not found: {rttm_dir}")
    if not os.path.exists(wav_dir):
        raise FileNotFoundError(f"WAV directory not found: {wav_dir}")

    # Parse RTTM files
    print("Parsing RTTM files...")

    train_rttm = os.path.join(rttm_dir, 'few.train.rttm')
    dev_rttm = os.path.join(rttm_dir, 'few.val.rttm')
    test_rttm = os.path.join(rttm_dir, 'many.val.rttm')

    train_data = parse_rttm(train_rttm) if os.path.exists(train_rttm) else {}
    dev_data = parse_rttm(dev_rttm) if os.path.exists(dev_rttm) else {}
    test_data = parse_rttm(test_rttm) if os.path.exists(test_rttm) else {}

    print(f"Parsed: train={len(train_data)}, dev={len(dev_data)}, test={len(test_data)} recordings")

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Prepare main splits
    print("\nPreparing main splits...")
    prepare_split(train_data, wav_dir, output_dir, 'train')
    prepare_split(dev_data, wav_dir, output_dir, 'dev')
    prepare_split(test_data, wav_dir, output_dir, 'test')

    # Create 2-speaker subsets for pre-training
    if args.create_2spk_subset:
        print("\nPreparing 2-speaker subsets for pre-training...")
        prepare_split(train_data, wav_dir, output_dir, 'train_2spk', filter_spk_count=2)
        prepare_split(dev_data, wav_dir, output_dir, 'dev_2spk', filter_spk_count=2)

    print("\nData preparation complete!")
    print(f"Output directory: {output_dir}")


if __name__ == '__main__':
    main()
