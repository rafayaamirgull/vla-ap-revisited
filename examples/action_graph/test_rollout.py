"""Model-free regression checks for learned controller evaluation."""

from types import SimpleNamespace
import unittest

from planning import compact_scene, compile_commands
from rollout import ActionError, achieved, check_plan


class RolloutTests(unittest.TestCase):
    def setUp(self):
        self.obj = {"id": "block", "type": "object", "label": "cube",
                    "centroid_world_m": [0, 0.4, 0.275], "table_contact": True,
                    "floor_contact": False, "gripper_pad_contacts": [],
                    "world_aabb_m": {"min": [-.025, .375, .25], "max": [.025, .425, .3]}}

    def test_plan_recompiled_from_source(self):
        graph = {"coordinate_frame": "MuJoCo world, meters", "provenance": {"rgb_sha256": "abc"},
                 "nodes": [self.obj], "edges": []}
        scene = compact_scene(graph)
        plan = dict(compile_commands([["grasp", "block"]], scene), image={"rgb_sha256": "abc"},
                    scene=scene)
        self.assertEqual(check_plan(plan, graph), plan["nodes"])
        plan["nodes"][0]["target"] = "other"
        with self.assertRaisesRegex(ValueError, "differs"):
            check_plan(plan, graph)
        plan["image"]["rgb_sha256"] = "xyz"
        with self.assertRaisesRegex(ValueError, "matching"):
            check_plan(plan, graph)

    def test_grasp_requires_lift_and_contact(self):
        node = {"action": "grasp", "target": "block"}
        lifted = dict(self.obj, centroid_world_m=[0, .4, .4], table_contact=False)
        after = {"nodes": [lifted]}
        self.assertFalse(achieved(node, self.obj, after, None, False))
        lifted["gripper_pad_contacts"] = ["left", "right"]
        self.assertTrue(achieved(node, self.obj, after, None, True))
        lifted["floor_contact"] = True
        with self.assertRaises(ActionError):
            achieved(node, self.obj, after, None, True)

    def test_push_requires_contact_and_settled_footprint(self):
        node = {"action": "push", "target": "block"}
        region = SimpleNamespace(center_xy_m=(0, .4), half_size_xy_m=(.05, .05))
        before = dict(self.obj, centroid_world_m=[.1, .4, .275])
        after = {"nodes": [self.obj]}
        self.assertFalse(achieved(node, before, after, region, False))
        self.assertTrue(achieved(node, before, after, region, True))
        self.obj["world_aabb_m"]["max"][0] = .06
        self.assertFalse(achieved(node, before, after, region, True))
