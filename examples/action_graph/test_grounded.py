"""Model-free checks for joint planning, verified teacher data and policy evaluation."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

import numpy as np
from PIL import Image

from demos import action_chunk, load_demo, prediction_errors
from grounded import add_visual_evidence, propose_grounded
from relative import relation_holds, spatial_destination


def obj(lo, hi):
    return {"type": "object", "label": "toy", "aabb_m": [lo, hi],
            "center_m": np.mean([lo, hi], axis=0).tolist()}


class GroundedTests(unittest.TestCase):
    def setUp(self):
        self.scene = {"source": "wrist", "relations": [["block", "on", "table"]], "nodes": {
            "table": {"type": "support_surface", "aabb_m": [[-0.65, 0.17, 0.15], [0.65, 0.93, 0.25]]},
            "toy": obj([-0.21, 0.44, 0.25], [-0.07, 0.54, 0.42]),
            "block": obj([-0.36, 0.36, 0.25], [-0.31, 0.41, 0.30])}}
        self.image = Image.new("RGB", (4, 3), "green")

    def plan(self, *answers, goal="move the toy"):
        model = Mock()
        model.generate.side_effect = answers
        result, attempts = propose_grounded(model, self.image, self.scene, goal)
        first = model.generate.call_args_list[0].args
        self.assertIs(first[0], self.image)
        self.assertIn("block", first[1])
        return result, attempts

    def test_corner_requires_both_axes(self):
        plan, _ = self.plan("push|toy|upper_left")
        self.assertEqual(plan["status"], "infeasible")
        self.assertIn("both X and Y", plan["reason"])
        self.assertEqual(plan["desired_effects"], [["push", "toy", "upper_left"]])
        self.assertFalse(plan["nodes"])
        self.scene["nodes"]["toy"] = obj([-0.53, 0.44, 0.25], [-0.45, 0.54, 0.42])
        xy, _ = spatial_destination(self.scene, "toy", ["upper_left"], True)
        self.assertAlmostEqual(xy[0], -0.49)
        self.assertGreater(xy[1], 0.75)

    def test_stacking_is_never_substituted(self):
        plan, attempts = self.plan("move|toy|next_to|block", "on")
        self.assertEqual(plan["desired_effects"][0][2], "on")
        self.assertEqual(attempts[0]["relation_check"], "on")
        self.assertEqual(plan["status"], "infeasible")
        self.assertIn("8.5 cm", plan["reason"])
        self.assertFalse(plan["nodes"])
        plan, _ = self.plan("move|block|left_of|toy", "right_of")
        self.assertEqual(plan["status"], "abstained")
        plan, _ = self.plan("carry|block|on|toy", "on")
        self.assertEqual([n["action"] for n in plan["nodes"]], ["grasp", "stack"])
        self.assertEqual(plan["nodes"][1]["relative_to"], "toy")
        for cmd in ("push|block|on|toy", "carry|block|on|block", "move|block|on|unknown"):
            plan, _ = self.plan(cmd, "on")
            self.assertFalse(plan["nodes"])
        plan, _ = self.plan("move|block|next_to|toy", "on")
        self.assertEqual(plan["status"], "abstained")

    def test_stack_needs_released_contact_with_the_requested_body(self):
        request = {"target": "block", "reference": "toy", "relation": "on"}
        block = dict(id="block", table_contact=False, floor_contact=False, gripper_pad_contacts=[])
        snapshot = {"nodes": [block, dict(id="toy", table_contact=True)], "edges": []}
        self.assertFalse(relation_holds(snapshot, request))
        snapshot["edges"].append(dict(source="block", target="toy", relation="on"))
        self.assertTrue(relation_holds(snapshot, request))
        block["gripper_pad_contacts"] = ["left"]
        self.assertFalse(relation_holds(snapshot, request))

    def test_confirmed_placement_and_timed_hold(self):
        plan, _ = self.plan("move|block|next_to|toy", "next_to")
        self.assertEqual([n["action"] for n in plan["nodes"]], ["grasp", "place"])
        self.assertEqual(plan["relative_goal"]["reference"], "toy")
        plan, _ = self.plan("grasp|block", goal="hold the block for 10 minutes")
        self.assertEqual(plan["nodes"][-1]["duration_s"], 600)
        plan, _ = self.plan("carry|toy|center")
        self.assertEqual(plan["status"], "infeasible")

    def test_removal_requires_confirmation(self):
        for result in ("KEEP", "DISCARD", "YES"):
            plan, _ = self.plan("push_off_table|toy", result)
            self.assertFalse(plan["nodes"])
        plan, _ = self.plan("push_off_table|toy", "SLIDE_OFF")
        self.assertEqual(plan["nodes"][0]["action"], "push_off_table")
        plan, _ = self.plan("skip")
        self.assertFalse(plan["nodes"])

    def test_mask_fingerprints_and_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = Path(tmp) / "report.json"
            mask = Image.new("L", self.image.size, 255)
            mask.save(report.parent / "mask.png")
            digest = hashlib.sha256(bytes([1] * 12)).hexdigest()
            report.write_text(json.dumps({"inputs": {"rgb": {"sha256": "abc"}},
                                          "detections": [{"mask_file": "mask.png", "mask_sha256": digest}]}))
            graph = {"nodes": [{"id": "toy", "mask_file": "mask.png"}],
                     "provenance": {"rgb_sha256": "abc", "detections_report": str(report)}}
            add_visual_evidence(self.scene, graph, self.image)
            self.assertEqual(self.scene["nodes"]["toy"]["median_rgb"], [0, 128, 0])
            self.assertEqual(self.scene["nodes"]["toy"]["box_xyxy_1000"], [0, 0, 1000, 1000])
            mask.putpixel((0, 0), 0)
            mask.save(report.parent / "mask.png")
            with self.assertRaisesRegex(ValueError, "Stale mask"):
                add_visual_evidence(self.scene, graph, self.image)

    def test_policy_chunks_are_causal_and_do_not_cross_phases(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "example.npz"
            np.savez(path, rgb=np.zeros((3, 192, 256, 3), np.uint8), state=np.ones((3, 7), np.float32),
                     action=np.array([[0.5]*7, [0.75]*7, [0]*7], np.float32),
                     phase=["a1", "a1", "a2"], task=["grasp", "grasp", "place"], time_s=[0, .1, .2])
            demo = load_demo(path)
            commands, mask = action_chunk(demo, 0, 4)
            self.assertEqual(mask.tolist(), [False, False, True, True])
            self.assertEqual(commands[:, 0].tolist(), [-.5, -.25, -.25, -.25])
            self.assertEqual(commands[:, -1].tolist(), [.5, .75, .75, .75])
            predict = Mock(return_value=np.zeros((10, 7)))
            errors = prediction_errors(demo, predict, 5)
            self.assertEqual(predict.call_count, 2)
            self.assertEqual(errors.shape, (3, 7))
            self.assertEqual(errors[:, 0].tolist(), [.5, .25, 1.])
