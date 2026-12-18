"""Model-free checks for grasp frame conversion and sorting retries."""
import unittest
from unittest.mock import patch

import numpy as np

import graspgen
import sorting


class GraspGenTests(unittest.TestCase):
    def test_downward_pinch_frame(self):
        base = np.diag([1., -1., -1., 1.])
        base[:3, 3] = [.1, .2, .5]
        current = np.array([[0., 1., 0.], [1., 0., 0.], [0., 0., -1.]])
        for sign in [1, -1]:
            current[:, :2] *= sign
            pose = graspgen.pinch_pose(base, current)
            np.testing.assert_allclose(pose[:3, 3], [.1, .2, .364])
            np.testing.assert_allclose(pose[:3, :3], current)

    def test_invalid_transform(self):
        for matrix in [np.diag([-1., 1., 1., 1.]), np.zeros((4, 4)), np.eye(3),
                       np.diag([1., 1., 1., 0.])]:
            with self.assertRaises(ValueError):
                graspgen.pinch_pose(matrix, np.eye(3))

    def test_stale_cloud(self):
        nodes = [dict(action=a, target="cube") for a in ("push", "grasp")]
        with self.assertRaisesRegex(ValueError, "fresh points"):
            graspgen.generate({}, None, nodes, None)

    def test_failed_release_retries_only_the_last_grasp(self):
        nodes = [dict(target=k, grasp_candidates="a.npz", index=2, score=.8,
                      pinch_pose=np.eye(4).tolist()) for k in ("a", "b")]

        def simulate(scene, data, graph, picks, progress):
            progress.extend(["a", "b"])
            self.assertIn("pinch_pose", picks[0])
            if "pinch_pose" in picks[1]:
                raise ValueError("unstable")
            return picks[1]["failed_transfers"]

        with patch.object(sorting, "sequence", side_effect=simulate) as mock:
            self.assertEqual(sorting.preview_sort(None, {}, None, nodes), {"2": "unstable"})
            self.assertEqual(mock.call_count, 2)
