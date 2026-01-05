#!/usr/bin/env python3
"""
Chunk long audio files and corresponding RTTM labels into fixed-length segments.

This script addresses OOM issues caused by very long recordings in the MSDWILD
dataset by pre-chunking audio and RTTM labels during data preparation.

Usage:
    python local/chunk_data.py \
        --data_dir data/train_2spk \
        --output_dir data/train_2spk_chunked \
        --max_duration 60

The script will:
1. Read wav.scp and rttm from data_dir
2. Chunk recordings longer than max_duration into fixed-length segments
3. Split RTTM labels at chunk boundaries
4. Write chunked wav.scp, rttm, utt2spk, spk2utt to output_dir
"""

import argparse
import os
import subprocess
from collections import defaultdict
from pathlib import Path


def parse_wav_scp(wav_scp_path):
    """
    Parse wav.scp file.

    Returns:
        dict: {utt_id: wav_path_or_command}
    """
    wav_scp = {}
    with open(wav_scp_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(maxsplit=1)
            if len(parts) == 2:
                utt_id, wav_path = parts
                wav_scp[utt_id] = wav_path
    return wav_scp


def parse_rttm(rttm_path):
    """
    Parse RTTM file.

    Returns:
        dict: {rec_id: [(spk_id, start, duration), ...]}
    """
    rttm_data = defaultdict(list)
    with open(rttm_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 8 or parts[0] != 'SPEAKER':
                continue
            rec_id = parts[1]
            start = float(parts[3])
            duration = float(parts[4])
            spk_id = parts[7]
            rttm_data[rec_id].append((spk_id, start, duration))
    return dict(rttm_data)


def get_audio_duration(wav_entry):
    """
    Get audio duration in seconds using soxi or ffprobe.

    Args:
        wav_entry: Either a file path or a pipe command (ending with |)

    Returns:
        float: Duration in seconds
    """
    if wav_entry.strip().endswith('|'):
        parts = wav_entry.strip().rstrip('|').split()
        wav_file = None
        for p in parts:
            if p.endswith('.wav') or p.endswith('.flac'):
                wav_file = p
                break
        if wav_file is None:
            raise ValueError(f"Cannot determine file from pipe: {wav_entry}")
    else:
        wav_file = wav_entry.strip()

    try:
        result = subprocess.run(
            ['soxi', '-D', wav_file],
            capture_output=True, text=True, check=True
        )
        return float(result.stdout.strip())
    except (subprocess.CalledProcessError, FileNotFoundError):
        pass

    try:
        result = subprocess.run(
            ['ffprobe', '-v', 'error', '-show_entries', 'format=duration',
             '-of', 'default=noprint_wrappers=1:nokey=1', wav_file],
            capture_output=True, text=True, check=True
        )
        return float(result.stdout.strip())
    except (subprocess.CalledProcessError, FileNotFoundError):
        pass

    raise RuntimeError(f"Cannot get duration for: {wav_file}")


def get_rttm_duration(segments):
    """Get recording duration from RTTM segments (max end time)."""
    if not segments:
        return 0.0
    return max(start + duration for _, start, duration in segments)


def get_all_speakers(segments):
    """Get all unique speaker IDs from recording."""
    return sorted(set(spk_id for spk_id, _, _ in segments))


def chunk_rttm_segments(segments, chunk_start, chunk_end, all_speaker_ids=None):
    """
    Extract RTTM segments for a specific chunk, adjusting timestamps.

    Args:
        segments: List of (spk_id, start, duration) tuples
        chunk_start: Start time of chunk in seconds
        chunk_end: End time of chunk in seconds
        all_speaker_ids: List of all speaker IDs to ensure are represented

    Returns:
        List of (spk_id, new_start, new_duration) tuples relative to chunk start
    """
    chunk_segments = []
    found_speakers = set()

    for spk_id, start, duration in segments:
        seg_end = start + duration
        # Check if segment overlaps with chunk
        if start < chunk_end and seg_end > chunk_start:
            # Calculate overlap within chunk (relative to chunk start)
            new_start = max(0, start - chunk_start)
            new_end = min(chunk_end - chunk_start, seg_end - chunk_start)
            new_duration = new_end - new_start
            if new_duration > 0.001:  # Minimum 1ms segment
                chunk_segments.append((spk_id, new_start, new_duration))
                found_speakers.add(spk_id)

    # Add placeholder entries for missing speakers (ensures consistent label dimensions)
    if all_speaker_ids:
        for spk_id in all_speaker_ids:
            if spk_id not in found_speakers:
                # Add minimal placeholder (0.001s at start, won't affect frame-level labels)
                chunk_segments.append((spk_id, 0.0, 0.001))

    return chunk_segments


def create_sox_pipe_command(original_wav, start_sec, duration_sec):
    """
    Create a sox pipe command to extract a chunk from audio.

    Args:
        original_wav: Original wav path or command
        start_sec: Start time in seconds
        duration_sec: Duration in seconds

    Returns:
        str: Sox pipe command
    """
    if original_wav.strip().endswith('|'):
        parts = original_wav.strip().rstrip('|').split()
        wav_file = None
        for p in parts:
            if p.endswith('.wav') or p.endswith('.flac'):
                wav_file = p
                break
        if wav_file is None:
            wav_file = parts[-1]
    else:
        wav_file = original_wav.strip()

    return f"sox {wav_file} -t wav - trim {start_sec:.6f} {duration_sec:.6f} |"


def main():
    parser = argparse.ArgumentParser(
        description='Chunk long audio files and RTTM labels'
    )
    parser.add_argument(
        '--data_dir', type=str, required=True,
        help='Input data directory containing wav.scp and rttm'
    )
    parser.add_argument(
        '--output_dir', type=str, required=True,
        help='Output directory for chunked data'
    )
    parser.add_argument(
        '--max_duration', type=float, default=60.0,
        help='Maximum chunk duration in seconds (default: 60)'
    )
    parser.add_argument(
        '--min_chunk_duration', type=float, default=1.0,
        help='Minimum chunk duration in seconds (default: 1.0)'
    )
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    max_duration = args.max_duration
    min_chunk_duration = args.min_chunk_duration

    # Read input files
    wav_scp_path = data_dir / 'wav.scp'
    rttm_path = data_dir / 'rttm'

    if not wav_scp_path.exists():
        raise FileNotFoundError(f"wav.scp not found: {wav_scp_path}")
    if not rttm_path.exists():
        raise FileNotFoundError(f"rttm not found: {rttm_path}")

    wav_scp = parse_wav_scp(wav_scp_path)
    rttm_data = parse_rttm(rttm_path)

    print(f"Loaded {len(wav_scp)} recordings from wav.scp")
    print(f"Loaded {len(rttm_data)} recordings from rttm")

    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)

    # Process each recording
    new_wav_scp = {}
    new_rttm_data = {}
    new_segments = {}

    stats = {
        'total_recordings': len(wav_scp),
        'unchanged': 0,
        'chunked': 0,
        'total_chunks': 0,
        'skipped_no_rttm': 0,
    }

    for utt_id, wav_entry in wav_scp.items():
        if utt_id not in rttm_data:
            print(f"Warning: No RTTM data for {utt_id}, skipping")
            stats['skipped_no_rttm'] += 1
            continue

        segments = rttm_data[utt_id]
        all_speakers = get_all_speakers(segments)  # Get all speaker IDs

        duration = get_rttm_duration(segments)

        if duration <= 0:
            print(f"Warning: Zero duration for {utt_id}, skipping")
            continue

        if duration <= max_duration:
            # Recording is short enough, keep as-is
            new_wav_scp[utt_id] = wav_entry
            new_rttm_data[utt_id] = segments
            new_segments[utt_id] = (utt_id, 0.0, duration)
            stats['unchanged'] += 1
            stats['total_chunks'] += 1
        else:
            # Recording needs chunking
            stats['chunked'] += 1
            chunk_idx = 0
            chunk_start = 0.0

            while chunk_start < duration:
                chunk_end = min(chunk_start + max_duration, duration)
                chunk_duration = chunk_end - chunk_start

                if chunk_duration < min_chunk_duration:
                    break

                chunk_id = f"{utt_id}_c{chunk_idx:03d}"

                chunk_wav = create_sox_pipe_command(wav_entry, chunk_start, chunk_duration)
                new_wav_scp[chunk_id] = chunk_wav

                # Extract RTTM segments with all speaker IDs preserved
                chunk_segments = chunk_rttm_segments(segments, chunk_start, chunk_end, all_speakers)
                new_rttm_data[chunk_id] = chunk_segments

                new_segments[chunk_id] = (chunk_id, 0.0, chunk_duration)

                stats['total_chunks'] += 1
                chunk_idx += 1
                chunk_start = chunk_end

    # Write output files
    with open(output_dir / 'wav.scp', 'w') as f:
        for utt_id in sorted(new_wav_scp.keys()):
            f.write(f"{utt_id} {new_wav_scp[utt_id]}\n")

    with open(output_dir / 'rttm', 'w') as f:
        for utt_id in sorted(new_rttm_data.keys()):
            for spk_id, start, duration in new_rttm_data[utt_id]:
                f.write(f"SPEAKER {utt_id} 0 {start:.6f} {duration:.6f} <NA> <NA> {spk_id} <NA>\n")

    with open(output_dir / 'utt2spk', 'w') as f:
        for utt_id in sorted(new_wav_scp.keys()):
            f.write(f"{utt_id} {utt_id}\n")

    with open(output_dir / 'spk2utt', 'w') as f:
        for utt_id in sorted(new_wav_scp.keys()):
            f.write(f"{utt_id} {utt_id}\n")

    with open(output_dir / 'segments', 'w') as f:
        for utt_id in sorted(new_segments.keys()):
            rec_id, start, end = new_segments[utt_id]
            f.write(f"{utt_id} {rec_id} {start:.6f} {end:.6f}\n")

    print(f"\n{'='*50}")
    print("Chunking Statistics:")
    print(f"  Total input recordings: {stats['total_recordings']}")
    print(f"  Unchanged (≤{max_duration}s): {stats['unchanged']}")
    print(f"  Chunked (>{max_duration}s): {stats['chunked']}")
    print(f"  Skipped (no RTTM): {stats['skipped_no_rttm']}")
    print(f"  Total output chunks: {stats['total_chunks']}")
    print(f"\nOutput written to: {output_dir}")
    print(f"{'='*50}")


if __name__ == '__main__':
    main()
