#!/usr/bin/env python3
"""
Compute DER using pyannote.metrics
Usage: python3 compute_der.py <hyp_rttm> <ref_rttm> [--collar 0.25]
"""
import argparse
from pyannote.core import Annotation, Segment
from pyannote.metrics.diarization import DiarizationErrorRate
import warnings
warnings.filterwarnings('ignore')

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

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('hyp_rttm', help='Hypothesis RTTM file')
    parser.add_argument('ref_rttm', help='Reference RTTM file')
    parser.add_argument('--collar', type=float, default=0.25, help='Collar in seconds')
    args = parser.parse_args()
    
    ref = load_rttm(args.ref_rttm)
    hyp = load_rttm(args.hyp_rttm)
    
    if not ref:
        print('ERROR: Empty reference')
        return
    if not hyp:
        print('ERROR: Empty hypothesis')
        return
    
    metric = DiarizationErrorRate(collar=args.collar, skip_overlap=False)
    
    common = set(ref.keys()) & set(hyp.keys())
    if not common:
        print('ERROR: No common files')
        return
    
    for file_id in ref:
        if file_id in hyp:
            metric(ref[file_id], hyp[file_id])
    
    overall_der = abs(metric)
    print(f'{100*overall_der:.2f}')

if __name__ == '__main__':
    main()
