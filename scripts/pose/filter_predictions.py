"""Rebuild filtered pose controls from saved shot or batch predictions."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.pose.bundle_io import file_hash, publish_bundle, write_json
from scripts.pose.prepare_shot_pilot import load_inputs, select_shot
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
        filtered = out / 'filtered.npz'
        np.savez_compressed(filtered, pose_encoded=np.stack(maps, axis=1),
                            source_frame_indices=indices)
        write_json(out / 'removed.json', removed)
        write_json(out / 'manifest.json', {
            'policy': 'confidence_weighted_leg_mask_v1', 'training_eligible': False,
            'video_id': manifest['video_id'], 'shot_id': manifest['shot_id'],
            'raw_predictions_sha256': digest, 'source_frame_indices': indices,
            'filtered_sha256': file_hash(filtered),
            'shape_cthw': manifest['shape_cthw'], 'sigma_pixels': manifest['sigma_pixels'],
        })


def filter_batch(batch_root, output_dir):
    """Publish replay bundles for every shot in an existing extraction batch."""
    batch = json.loads((batch_root / 'batch.json').read_text())
    config = batch['config']
    for key in ('annotations', 'split_manifest'):
        if file_hash(config[key]) != batch['input_hashes'][key]:
            raise ValueError(f'extraction input changed: {key}')
    annotations, splits = load_inputs(config['annotations'], config['split_manifest'])
    with publish_bundle(output_dir) as out:
        for shot in config['shots']:
            select_shot(annotations, splits, **shot)
            relative = Path(shot['video_id']) / shot['shot_id']
            filter_bundle(batch_root / 'bundles' / relative, out / relative)
        write_json(out / 'manifest.json', {'shots': len(config['shots'])})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--bundle', type=Path, help='Replay a single saved shot.')
    source.add_argument('--batch', type=Path, help='Replay every shot in a saved extraction batch.')
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    if args.batch is not None:
        filter_batch(args.batch, args.output_dir)
    else:
        filter_bundle(args.bundle, args.output_dir)


if __name__ == '__main__':
    main()
