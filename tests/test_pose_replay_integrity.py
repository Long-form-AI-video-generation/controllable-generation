"""Replay integrity of saved pose predictions, using small synthetic bundles."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from scripts.pose.bundle_io import write_json
from scripts.pose.filter_predictions import filter_bundle
from src.pose_models.extraction.dwpose import CANONICAL_JOINT_NAMES

HEIGHT, WIDTH = 16, 24
INTERVAL = [10, 20]
INDICES = [10, 13, 16, 19]  # Four evenly spaced frames from INTERVAL.
NOSE_X = {10: 3, 13: 8, 16: 13, 19: 18}  # A distinct position identifies each frame.


def make_record(index, nose_x):
    points, scores = [None] * 17, [None] * 17
    points[0], scores[0] = [nose_x, 5], 0.75
    person = dict(candidate_id='a', joint_names=CANONICAL_JOINT_NAMES, xy_pixels=points,
                  joint_scores_raw=scores, box_xyxy=[0, 0, WIDTH - 1, HEIGHT - 1])
    return dict(source_frame_index=index,
                result=dict(height=HEIGHT, width=WIDTH, candidates=[person]))


class ReplayIntegrityTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.bundle = self.root / 'bundle'
        self.bundle.mkdir()
        self.output = self.root / 'filtered'
        self.records = [make_record(index, NOSE_X[index]) for index in INDICES]
        self.manifest = dict(video_id='v', shot_id='s', source_frame_indices=INDICES,
                             source_interval_half_open=INTERVAL,
                             shape_cthw=[3, len(INDICES), HEIGHT, WIDTH], sigma_pixels=1)

    def replay(self, output=None):
        """Save the bundle with a correct hash, replay it and return the saved arrays."""
        raw = json.dumps(self.records).encode()
        self.manifest['raw_predictions_sha256'] = hashlib.sha256(raw).hexdigest()
        (self.bundle / 'raw_predictions.json').write_bytes(raw)
        (self.bundle / 'manifest.json').write_text(json.dumps(self.manifest))
        output = output or self.output
        filter_bundle(self.bundle, output)
        with np.load(output / 'filtered.npz') as data:
            return data['pose_encoded'], data['source_frame_indices']

    def assert_rejected(self):
        with self.assertRaisesRegex(ValueError, 'frame indices differ'):
            self.replay()
        self.assertFalse(self.output.exists())

    def assert_frames_in_order(self, maps):
        nose_positions = [int(frame.max(axis=0).argmax()) for frame in maps[0]]
        self.assertEqual(nose_positions, [NOSE_X[index] for index in INDICES])

    def test_missing_prediction_record_is_rejected(self):
        del self.records[1]
        self.assert_rejected()

    def test_duplicate_prediction_record_is_rejected(self):
        self.records.append(make_record(13, nose_x=20))
        self.assert_rejected()

    def test_prediction_outside_selection_is_rejected(self):
        self.records.append(make_record(11, nose_x=20))
        self.assert_rejected()

    def test_manifest_indices_out_of_order_are_rejected(self):
        self.manifest['source_frame_indices'] = [10, 16, 13, 19]
        self.assert_rejected()

    def test_manifest_indices_from_another_sampling_are_rejected(self):
        # Records and manifest agree with each other, but not with the interval.
        self.records[1] = make_record(12, NOSE_X[13])
        self.manifest['source_frame_indices'] = [10, 12, 16, 19]
        self.assert_rejected()

    def test_wrong_channel_count_is_rejected(self):
        for channels in (1, 4):
            with self.subTest(channels=channels):
                self.manifest['shape_cthw'][0] = channels
                self.assert_rejected()

    def test_unordered_records_are_rebuilt_in_frame_order(self):
        self.records = [self.records[position] for position in (2, 0, 3, 1)]
        maps, indices = self.replay()
        self.assertEqual(indices.tolist(), INDICES)
        self.assert_frames_in_order(maps)

    def test_repeated_replay_gives_identical_output(self):
        first, second = self.root / 'first', self.root / 'second'
        first_maps, first_indices = self.replay(first)
        second_maps, second_indices = self.replay(second)
        np.testing.assert_array_equal(first_maps, second_maps)
        np.testing.assert_array_equal(first_indices, second_indices)
        for name in ('manifest.json', 'removed.json'):
            self.assertEqual((first / name).read_bytes(), (second / name).read_bytes(), name)

    def test_render_failure_publishes_nothing(self):
        self.records[-1]['result']['candidates'][0]['xy_pixels'][0] = [WIDTH, 5]
        with self.assertRaisesRegex(ValueError, 'joint outside source frame'):
            self.replay()
        self.assertFalse(self.output.exists())

    def test_write_failure_publishes_nothing_and_can_be_retried(self):
        # Fail on the last file, after the maps and removal decisions are on disk.
        def fail_on_manifest(path, value):
            if path.name == 'manifest.json':
                raise OSError('disk full')
            write_json(path, value)

        with patch('scripts.pose.filter_predictions.write_json', side_effect=fail_on_manifest):
            with self.assertRaisesRegex(OSError, 'disk full'):
                self.replay()
        self.assertFalse(self.output.exists())
        # The partial attempt is kept under a hidden name and marked as failed.
        [attempt] = self.root.glob('.filtered.incomplete-*')
        self.assertTrue((attempt / 'filtered.npz').is_file())
        self.assertTrue((attempt / 'failure.json').is_file())
        maps, _ = self.replay()
        self.assert_frames_in_order(maps)

    def test_saved_output_matches_its_manifest(self):
        maps, indices = self.replay()
        saved = json.loads((self.output / 'manifest.json').read_text())
        raw = (self.bundle / 'raw_predictions.json').read_bytes()
        self.assertEqual(saved, dict(
            policy='confidence_weighted_leg_mask_v1', training_eligible=False,
            video_id='v', shot_id='s', raw_predictions_sha256=hashlib.sha256(raw).hexdigest(),
            source_frame_indices=INDICES, shape_cthw=list(maps.shape), sigma_pixels=1))
        self.assertEqual(indices.tolist(), INDICES)
        removed = json.loads((self.output / 'removed.json').read_text())
        self.assertEqual(removed, {str(index): [] for index in INDICES})
        self.assert_frames_in_order(maps)


if __name__ == '__main__':
    unittest.main()
