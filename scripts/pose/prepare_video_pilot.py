"""Render aligned three-channel pose maps."""
from __future__ import annotations


import numpy as np

from src.data.frame_sampling import select_frame_indices
from src.pose_models.extraction.dwpose import CANONICAL_JOINT_NAMES


GROUPS = ((0, 1, 2, 3, 4), (5, 6, 11, 12), (7, 8, 9, 10, 13, 14, 15, 16))


def leg_removal_reason(person, joint, source_height):
    if joint not in (13, 14, 15, 16):
        return None
    points = person['xy_pixels']
    scores = person['joint_scores_raw']
    _, top, _, bottom = person['box_xyxy']
    if points[joint][1] > bottom + 0.05 * (bottom - top):
        return 'below_box'
    pair = (13, 14) if joint < 15 else (15, 16)
    if bottom >= 0.98 * source_height and all(
        points[k] is None or (scores[k] is not None and scores[k] < 0.30)
        for k in pair
    ):
        return 'bottom_crop_weak_pair'
    return None


def render_pose(result, height, width, sigma):
    """Render the original unweighted extraction maps."""
    return _render_pose(result, height, width, sigma, removed=None)


def render_filtered_pose(result, height, width, sigma):
    """Return confidence-weighted maps and the rejected leg observations."""
    removed = []
    maps = _render_pose(result, height, width, sigma, removed)
    return maps, removed


def _render_pose(result, height, width, sigma, removed):
    if (not isinstance(height, int) or not isinstance(width, int)
            or height <= 0 or width <= 0 or not np.isfinite(sigma) or sigma <= 0):
        raise ValueError('height, width and sigma must be positive')
    source_h, source_w = result['height'], result['width']
    if source_h <= 1 or source_w <= 1:
        raise ValueError('source dimensions must exceed one pixel')
    yy, xx = np.ogrid[:height, :width]
    maps = np.zeros((3, height, width), dtype=np.float32)
    for person in result['candidates']:
        if person['joint_names'] != CANONICAL_JOINT_NAMES:
            raise ValueError('unexpected joint ordering')
        if len(person['xy_pixels']) != 17:
            raise ValueError('expected 17 joint positions')
        for channel, indices in enumerate(GROUPS):
            for joint in indices:
                point = person['xy_pixels'][joint]
                if point is None:
                    continue
                x, y = map(float, point)
                if not np.isfinite([x, y]).all() or not (0 <= x < source_w and 0 <= y < source_h):
                    raise ValueError('joint outside source frame')
                weight = 1.0
                if removed is not None:
                    reason = leg_removal_reason(person, joint, source_h)
                    if reason:
                        removed.append(dict(person=person['candidate_id'], joint=joint, reason=reason))
                        continue
                    score = person['joint_scores_raw'][joint]
                    if score is None or not np.isfinite(score):
                        raise ValueError('in-frame joint missing a finite score')
                    weight = np.clip(score, 0, 1)
                # Match pixel-centre scaling used by OpenCV's direct resize.
                x = (x + 0.5) * width / source_w - 0.5
                y = (y + 0.5) * height / source_h - 0.5
                bump = np.exp(-((xx-x)**2 + (yy-y)**2) / (2*sigma**2))
                maps[channel] = np.maximum(maps[channel], bump * weight)
    return maps


def build_sequence(rows, start, end, count, height, width, sigma):
    if start < 0 or end <= start or count <= 0:
        raise ValueError('invalid frame interval or count')
    indices = [int(i) for i in select_frame_indices(start, end, count)]
    by_index = {}
    for row in rows:
        index = row['source_frame_index']
        if index in by_index:
            raise ValueError(f'duplicate source frame {index}')
        by_index[index] = row['result']
    missing = sorted(set(indices) - set(by_index))
    if missing:
        raise ValueError(f'missing source frames: {missing}')
    chosen = [by_index[i] for i in indices]
    sizes = {(r['width'], r['height']) for r in chosen}
    hashes = {r['model_info']['config_sha256'] for r in chosen}
    if len(sizes) != 1 or len(hashes) != 1:
        raise ValueError('selected frames have inconsistent dimensions or extractor configuration')
    maps = np.stack([render_pose(r, height, width, sigma) for r in chosen], axis=1)
    return maps, indices, chosen
