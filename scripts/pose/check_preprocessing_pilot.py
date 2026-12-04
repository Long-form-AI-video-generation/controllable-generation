"""Verify saved shot bundles against their source inputs."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from scripts.pose.bundle_io import file_hash
from scripts.pose.prepare_video_pilot import build_sequence
from src.data.frame_sampling import resolve_frame_interval


def check_artifacts(folder, videos_dir, annotations_path, split_path):
    """Check source identity and rebuild the tensor before any model is loaded."""
    folder = Path(folder)
    manifest = json.loads((folder / 'manifest.json').read_text())
    if manifest['training_eligible'] is not False:
        raise ValueError('this command accepts diagnostic bundles only')
    vid, shot = manifest['video_id'], manifest['shot_id']
    for value in (vid, shot):
        if not isinstance(value, str) or not value or value in ('.', '..') or '/' in value or '\\' in value:
            raise ValueError('invalid video or shot identifier')
    paths = {
        'source_video_sha256': Path(videos_dir) / f'{vid}.mp4',
        'annotations_sha256': Path(annotations_path),
        'split_manifest_sha256': Path(split_path),
        'raw_predictions_sha256': folder / 'raw_predictions.json',
    }
    for key, path in paths.items():
        if file_hash(path) != manifest[key]:
            raise ValueError(f'hash mismatch: {key}')
    split = json.loads(Path(split_path).read_text())
    sets = {key: {str(v) for v in split[key]} for key in ('train', 'val', 'test')}
    if any(sets[a] & sets[b] for a, b in (('train', 'val'), ('train', 'test'), ('val', 'test'))):
        raise ValueError('overlapping frozen splits')
    if manifest['partition'] not in ('train', 'val') or vid not in sets[manifest['partition']]:
        raise ValueError('source is not in the declared development partition')
    annotations = json.loads(Path(annotations_path).read_text())
    matches = [row for row in annotations if str(row['video_id']) == vid and str(row['shot_id']) == shot]
    if len(matches) != 1:
        raise ValueError('annotation must match exactly one shot')
    ann = matches[0]
    interval = resolve_frame_interval(int(ann['segment_start_frame']), int(ann['segment_end_frame']),
                                      manifest['source_frame_count'])
    if list(interval) != manifest['source_interval_half_open']:
        raise ValueError('annotation and saved frame interval differ')
    rows = json.loads((folder / 'raw_predictions.json').read_text())
    shape = manifest['shape_cthw']
    if len(shape) != 4 or shape[0] != 3 or any(type(d) is not int or d <= 0 for d in shape):
        raise ValueError('invalid control shape')
    rebuilt, indices, selected = build_sequence(rows, *interval, shape[1], shape[2], shape[3],
                                                 manifest['sigma_pixels'])
    if indices != manifest['source_frame_indices']:
        raise ValueError('stored frame indices do not match shared sampler')
    if selected[0]['model_info']['config_sha256'] != manifest['extractor_config_sha256']:
        raise ValueError('extractor configuration differs')
    path = folder / 'controls' / vid / f'shot_{shot}_controls_encoded.npz'
    if 'control_file_sha256' in manifest and file_hash(path) != manifest['control_file_sha256']:
        raise ValueError('hash mismatch: control_file_sha256')
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != {'pose_encoded'}:
            raise ValueError('unexpected control archive keys')
        stored = archive['pose_encoded']
        if stored.shape != tuple(shape) or not np.isfinite(stored).all():
            raise ValueError('invalid control tensor')
        if not np.allclose(stored, rebuilt, atol=1e-6, rtol=1e-6):
            raise ValueError('control tensor does not match retained raw predictions')
    return manifest, path
