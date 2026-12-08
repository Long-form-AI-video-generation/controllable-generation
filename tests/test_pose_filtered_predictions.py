import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts.pose.filter_predictions import filter_bundle
from scripts.pose.prepare_video_pilot import render_filtered_pose
from src.pose_models.extraction.dwpose import CANONICAL_JOINT_NAMES


class FilterTests(unittest.TestCase):
    def setUp(self):
        self.points = [None] * 17
        self.scores = [None] * 17
        self.person = dict(candidate_id='a', joint_names=CANONICAL_JOINT_NAMES,
                           xy_pixels=self.points, joint_scores_raw=self.scores,
                           box_xyxy=[0, 0, 99, 98])
        self.frame = dict(height=100, width=100, candidates=[self.person])

    def test_bottom_crop_checks_pairs_and_preserves_threshold_equality(self):
        for j, score in [(13, .21), (14, .30), (15, .299)]:
            self.points[j] = [j, 35]
            self.scores[j] = score
        maps, removed = render_filtered_pose(self.frame, 100, 100, 1)
        self.assertEqual(removed, [dict(person='a', joint=15, reason='bottom_crop_weak_pair')])
        self.assertAlmostEqual(maps[2, 35, 14], .30)

    def test_below_box_uses_strict_margin(self):
        self.person['box_xyxy'] = [0, 20, 80, 60]
        self.points[13:15] = [[10, 62], [20, 63]]
        self.scores[13:15] = [1.2, .9]
        maps, removed = render_filtered_pose(self.frame, 100, 100, 1)
        self.assertEqual(maps[2, 62, 10], 1)
        self.assertEqual(removed, [dict(person='a', joint=14, reason='below_box')])

    def test_replay_keeps_empty_and_padded_positions(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp)
            empty = dict(self.frame, candidates=[])
            self.points[0], self.scores[0] = [10, 10], .7
            rows = [dict(source_frame_index=i, result=r) for i, r in [(3, empty), (4, self.frame)]]
            raw = json.dumps(rows).encode()
            (bundle / 'raw_predictions.json').write_bytes(raw)
            manifest = dict(video_id='v', shot_id='s', raw_predictions_sha256=hashlib.sha256(raw).hexdigest(),
                            source_frame_indices=[3, 4, 4], source_interval_half_open=[3, 5],
                            shape_cthw=[3, 3, 100, 100], sigma_pixels=1)
            (bundle / 'manifest.json').write_text(json.dumps(manifest))
            out = bundle / 'filtered'
            filter_bundle(bundle, out)
            with np.load(out / 'filtered.npz') as data:
                np.testing.assert_array_equal(data['source_frame_indices'], [3, 4, 4])
                maps = data['pose_encoded']
                self.assertEqual(maps[:, 0].max(), 0)
                self.assertAlmostEqual(maps[:, 1].max(), .7)
                np.testing.assert_array_equal(maps[:, 1], maps[:, 2])
            with self.assertRaises(FileExistsError):
                filter_bundle(bundle, out)
            (bundle / 'raw_predictions.json').write_bytes(raw + b' ')
            with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                filter_bundle(bundle, bundle / 'another')
