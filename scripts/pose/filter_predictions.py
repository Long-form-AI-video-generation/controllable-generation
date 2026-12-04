"""Rebuild filtered pose controls from one saved shot bundle."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.pose.bundle_io import publish_bundle, write_json
from scripts.pose.prepare_video_pilot import render_filtered_pose
from src.data.frame_sampling import select_frame_indices


def filter_bundle(bundle, output_dir):
    manifest = json.loads((bundle / 'manifest.json').read_text())
    raw = (bundle / 'raw_predictions.json').read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != manifest['raw_predictions_sha256']:
        raise ValueError('raw prediction hash mismatch')
    rows = json.loads(raw)
    by_index = {row['source_frame_index']: row['result'] for row in rows}
    channels, count, height, width = manifest['shape_cthw']
    indices = manifest['source_frame_indices']
    expected = select_frame_indices(*manifest['source_interval_half_open'], count)
    if (channels != 3 or count < 1 or indices != list(expected)
            or len(by_index) != len(rows) or set(indices) != set(by_index)):
        raise ValueError('raw predictions and manifest frame indices differ')

    maps, removed = [], {}
    for index in indices:
        frame, decisions = render_filtered_pose(by_index[index], height, width, manifest['sigma_pixels'])
        maps.append(frame)
        removed[str(index)] = decisions
    with publish_bundle(output_dir) as out:
        np.savez_compressed(out / 'filtered.npz', pose_encoded=np.stack(maps, axis=1),
                            source_frame_indices=indices)
        write_json(out / 'removed.json', removed)
        write_json(out / 'manifest.json', {
            'policy': 'confidence_weighted_leg_mask_v1', 'training_eligible': False,
            'video_id': manifest['video_id'], 'shot_id': manifest['shot_id'],
            'raw_predictions_sha256': digest, 'source_frame_indices': indices,
            'shape_cthw': manifest['shape_cthw'], 'sigma_pixels': manifest['sigma_pixels'],
        })


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    filter_bundle(args.bundle, args.output_dir)
