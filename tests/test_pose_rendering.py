from copy import deepcopy
import unittest

import numpy as np

from scripts.pose.prepare_video_pilot import render_filtered_pose, render_pose
from src.pose_models.extraction.dwpose import CANONICAL_JOINT_NAMES


def person(candidate_id, joints, box=(0, 0, 63, 50)):
    """Build one candidate from {joint index: ((x, y), score)}."""
    points, scores = [None] * 17, [None] * 17
    for index, (point, score) in joints.items():
        points[index], scores[index] = list(point), score
    return dict(candidate_id=candidate_id, joint_names=list(CANONICAL_JOINT_NAMES),
                xy_pixels=points, joint_scores_raw=scores, box_xyxy=list(box))


def frame(*people):
    return dict(width=64, height=64, candidates=list(people))


def render(result):
    # Output size equals the source size, so joint (x, y) lands on maps[c, y, x].
    return render_filtered_pose(result, 64, 64, 1.0)


class PoseRenderingTests(unittest.TestCase):
    def test_each_joint_renders_into_its_group_channel(self):
        channels = [0] * 5 + [1, 1, 2, 2, 2, 2, 1, 1, 2, 2, 2, 2]
        for joint, channel in enumerate(channels):
            with self.subTest(joint=CANONICAL_JOINT_NAMES[joint]):
                maps, _ = render(frame(person('a', {joint: ((20, 30), 1.0)})))
                self.assertEqual(maps[channel, 30, 20], 1)
                self.assertEqual(np.delete(maps, channel, axis=0).max(), 0)

    def test_every_person_contributes_to_the_maps(self):
        maps, _ = render(frame(person('a', {0: ((10, 10), .9)}),
                               person('b', {0: ((40, 10), .8)}),
                               person('c', {5: ((10, 40), .7)})))
        self.assertAlmostEqual(maps[0, 10, 10], .9)
        self.assertAlmostEqual(maps[0, 10, 40], .8)
        self.assertAlmostEqual(maps[1, 40, 10], .7)

    def test_overlapping_joints_keep_the_strongest_contribution(self):
        weak = person('a', {0: ((20, 20), .4)})
        strong = person('b', {1: ((20, 20), .9)})
        for people in ((weak, strong), (strong, weak)):
            maps, _ = render(frame(*people))
            self.assertAlmostEqual(maps[0, 20, 20], .9)

    def test_leg_filtering_is_independent_per_person(self):
        short_box = person('a', {0: ((10, 10), 1.0), 13: ((10, 60), 1.0)})
        tall_box = person('b', {13: ((40, 60), 1.0)}, box=(0, 0, 63, 61))
        maps, removed = render(frame(short_box, tall_box))
        self.assertEqual(removed, [dict(person='a', joint=13, reason='below_box')])
        self.assertEqual(maps[2, 60, 10], 0)
        self.assertEqual(maps[2, 60, 40], 1)
        self.assertEqual(maps[0, 10, 10], 1)

    def test_intensity_follows_confidence_only_when_filtered(self):
        result = frame(person('a', {0: ((10, 10), .2), 1: ((40, 10), .8)}))
        filtered, _ = render(result)
        self.assertAlmostEqual(filtered[0, 10, 10], .2)
        self.assertAlmostEqual(filtered[0, 10, 40], .8)
        unweighted = render_pose(result, 64, 64, 1.0)
        self.assertEqual(unweighted[0, 10, 10], 1)
        self.assertEqual(unweighted[0, 10, 40], 1)

    def test_visible_joint_without_finite_score_is_rejected(self):
        for score in (None, float('nan'), float('inf'), float('-inf')):
            with self.subTest(score=score):
                with self.assertRaisesRegex(ValueError, 'missing a finite score'):
                    render(frame(person('a', {0: ((20, 20), score)})))

    def test_scores_are_clipped_to_unit_range(self):
        for score, expected in [(-.5, 0), (0, 0), (1, 1), (1.7, 1)]:
            with self.subTest(score=score):
                maps, _ = render(frame(person('a', {0: ((20, 20), score)})))
                self.assertEqual(maps.max(), expected)

    def test_rendering_leaves_predictions_unchanged(self):
        result = frame(person('a', {0: ((10, 10), 1.7), 13: ((20, 60), .9)}),
                       person('b', {5: ((40, 20), -.5)}))
        original = deepcopy(result)
        render_pose(result, 32, 32, 1.0)
        _, removed = render_filtered_pose(result, 32, 32, 1.0)
        self.assertEqual(len(removed), 1)
        self.assertEqual(result, original)

    def test_identical_inputs_give_identical_output(self):
        result = frame(person('a', {0: ((10, 10), .6), 13: ((20, 60), .9)}),
                       person('b', {0: ((11, 10), .5), 14: ((40, 60), .9)}))
        first_maps, first_removed = render(result)
        second_maps, second_removed = render(deepcopy(result))
        np.testing.assert_array_equal(first_maps, second_maps)
        self.assertEqual(first_removed, second_removed)
        self.assertEqual([(r['person'], r['joint']) for r in first_removed],
                         [('a', 13), ('b', 14)])


if __name__ == '__main__':
    unittest.main()
