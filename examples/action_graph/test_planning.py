"""Exercise planner inputs and model-output rejection without loading a model."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from PIL import Image

from planning import CONTRACTS, action_graph, compact_scene, make_prompt
from planning import compile_commands, parse_intent, split_duration
from relative import relation_holds
from run import propose, wrist_image


def step(action, target="object_00", **extra):
    pre, post = CONTRACTS[action]
    return {"target": target, "action": action, "pre": pre, "post": post, **extra}


def answer(*steps):
    return json.dumps({"steps": steps})


class PlanningTests(unittest.TestCase):
    def setUp(self):
        self.graph = {
            "coordinate_frame": "MuJoCo world, meters",
            "nodes": [
                {"id": "table", "label": "table", "type": "support_surface",
                 "world_aabb_m": {"min": [-0.65, 0.17, 0.15], "max": [0.65, 0.93, 0.25]},
                 "centroid_world_m": [0, 0.55, 0.2]},
                {"id": "object_00", "label": "cube", "type": "object",
                 "world_aabb_m": {"min": [-0.025, 0.375, 0.25], "max": [0.025, 0.425, 0.3]},
                 "centroid_world_m": [0, 0.4, 0.275], "clip": {"embedding": [1] * 512}},
            ],
            "edges": [{"source": "object_00", "target": "table", "relation": "on"}],
        }
        self.scene = compact_scene(self.graph)

    def test_prompt_and_chain(self):
        prompt = make_prompt(self.scene, "Move the cube")
        self.assertIn('["object_00","on","table"]', prompt)
        self.assertNotIn("embedding", prompt)
        response = answer(step("grasp"), step("place", xy=[0.1, 0.5]))
        plan = action_graph(response, self.scene)
        self.assertEqual(plan["edges"], [{"source": "a1", "target": "a2", "relation": "before"}])
        self.assertEqual(plan["nodes"][0]["postconditions"], ["held"])
        self.assertIn("held", plan["nodes"][1]["preconditions"])

    def test_reject_invalid_actions(self):
        for steps in [
            [step("grasp", "absent")], [step("grasp", "table")],
            [step("place", xy=[0.1, 0.5])], [step("grasp"), step("grasp")],
            [step("grasp"), step("push", xy=[0, 0.6])],
            [step("pull")], [step("push", xy=[0.4, 0.6])],
            [step("push", xy=[0, 2])], [step("push", xy=[0, float("nan")])],
            [step("push", xy=[0, True])], [step("push")],
            [dict(step("grasp"), pre=[])], [dict(step("grasp"), action="teleport")],
        ]:
            with self.subTest(steps=steps), self.assertRaises(ValueError):
                action_graph(answer(*steps), self.scene)

    def test_push_uses_previous_destination(self):
        result = action_graph(answer(step("push", xy=[0, 0.6]),
                                     step("push", xy=[0.2, 0.6])), self.scene)
        self.assertEqual(result["nodes"][1]["target_xy_m"], [0.2, 0.6])

    def test_optional_reason_does_not_change_the_plan(self):
        response = json.loads(answer(step("grasp"), step("place", xy=["0.3", "0.4"])))
        expected = action_graph(json.dumps(response), self.scene)
        response["reason"] = "The cube is the object to be picked up."
        self.assertEqual(action_graph(json.dumps(response), self.scene), expected)
        with self.assertRaisesRegex(ValueError, "reason must be text"):
            action_graph(json.dumps(dict(response, reason={})), self.scene)
        with self.assertRaisesRegex(ValueError, "Unexpected plan fields"):
            action_graph(json.dumps(dict(response, extra=True)), self.scene)

    def test_contract_expansion(self):
        response = answer({"action": "grasp", "target": "object_00"},
                          {"action": "place", "target": "object_00", "xy": ["-0.16", "0.62"]})
        plan = action_graph(response + ".", self.scene)
        self.assertEqual(plan["nodes"][1]["target_xy_m"], [-0.16, 0.62])
        self.assertEqual(plan["nodes"][0]["postconditions"], ["held"])
        self.assertIn("held", plan["nodes"][1]["preconditions"])

    def test_relative_placement(self):
        self.graph["nodes"].append({
            "id": "ref", "type": "object", "label": "green frog",
            "clip": {"top_prompt": "toy hippopotamus"},
            "centroid_world_m": [0.2, 0.6, 0.3],
            "world_aabb_m": {"min": [0.15, 0.55, 0.25], "max": [0.25, 0.65, 0.35]},
        })
        scene = compact_scene(self.graph)
        self.assertIn("toy hippopotamus", make_prompt(scene, "goal"))
        for relation in ("next_to", "left_of", "right_of", "in_front_of", "behind"):
            request = {"target": "object_00", "reference": "ref", "relation": relation}
            commands = [["move", "object_00", relation, "ref"]]
            place = compile_commands(commands, scene)["nodes"][1]
            self.assertEqual(place["target"], "object_00")
            self.assertEqual(place["relative_to"], "ref")
            x, y = place["target_xy_m"]
            snapshot = {"nodes": [self.graph["nodes"][-1], {
                "id": "object_00", "table_contact": True, "centroid_world_m": [x, y, 0.275],
                "world_aabb_m": {"min": [x - 0.025, y - 0.025], "max": [x + 0.025, y + 0.025]},
            }]}
            self.assertTrue(relation_holds(snapshot, request))
            snapshot["nodes"][1]["table_contact"] = False
            self.assertFalse(relation_holds(snapshot, request))
        for reference in ("absent", "object_00", "table"):
            with self.assertRaisesRegex(ValueError, "distinct"):
                compile_commands([["move", "object_00", "next_to", reference]], scene)
        scene["nodes"]["table"]["aabb_m"] = [[-0.1, 0.3, 0.15], [0.1, 0.5, 0.25]]
        with self.assertRaisesRegex(ValueError, "No clear"):
            compile_commands(commands, scene)

    def test_off_table_removal(self):
        plan = compile_commands([["remove", "object_00"]], self.scene)
        self.assertEqual(plan["nodes"][1]["postconditions"], ["empty", "off_table"])
        self.assertEqual(plan["nodes"][1]["relative_to"], "table")
        request = {"target": "object_00", "reference": "table", "relation": "off_table"}
        with self.assertRaises(ValueError):
            action_graph(answer(step("grasp"), step("release_off_table")), self.scene)
        with self.assertRaises(ValueError):
            compile_commands([["move", "object_00", "0", "0.1"]], self.scene)
        with self.assertRaises(ValueError):
            compile_commands([["remove", "other"]], self.scene)
        with self.assertRaises(ValueError):
            parse_intent("remove|object_00|0|0.1")
        cube = dict(self.graph["nodes"][1], table_contact=False, floor_contact=False,
                    gripper_pad_contacts=[])
        snapshot = {"nodes": [self.graph["nodes"][0], cube]}
        self.assertFalse(relation_holds(snapshot, request))
        cube["world_aabb_m"] = {"min": [0.30, 0.05, 0], "max": [0.35, 0.10, 0.05]}
        self.assertFalse(relation_holds(snapshot, request))
        cube["floor_contact"] = True
        self.assertTrue(relation_holds(snapshot, request))

    def test_explicit_push_off_table_needs_no_grasp(self):
        self.scene["nodes"]["object_00"]["aabb_m"] = [[-0.1, 0.3, 0.25], [0.1, 0.5, 0.38]]
        planner = Mock()
        planner.generate.side_effect = ["skip", "push_off_table|hippo", "YES", "SLIDE", "object_00"]
        result, _ = propose(planner, None, self.scene, "find where is hippo and push it out of the table")
        self.assertEqual([n["action"] for n in result["nodes"]], ["push_off_table"])
        self.assertNotIn("target_xy_m", result["nodes"][0])
        request = result["relative_goal"]
        cube = dict(self.graph["nodes"][1], table_contact=False, floor_contact=True,
                    gripper_pad_contacts=[])
        snapshot = {"nodes": [self.graph["nodes"][0], cube]}
        for x, y in ((-0.8, 0.6), (0.8, 0.5), (0, 0), (0, 1.1)):
            cube["world_aabb_m"] = {"min": [x, y, 0], "max": [x+0.05, y+0.05, 0.05]}
            self.assertTrue(relation_holds(snapshot, request))
        cube["world_aabb_m"] = {"min": [-0.66, 0.5, 0], "max": [-0.61, 0.55, 0.05]}
        self.assertFalse(relation_holds(snapshot, request))
        with self.assertRaises(ValueError):
            action_graph(answer(step("push_off_table")), self.scene)
        with self.assertRaises(ValueError):
            compile_commands([["push_off_table", "object_00"], ["grasp", "object_00"]], self.scene)

    def test_edge_push_requires_confirmed_method_and_destination(self):
        for replies in (["skip", "push_off_table|cube", "NO"],
                        ["skip", "push_off_table|cube", "YES", "CARRY"]):
            planner = Mock()
            planner.generate.side_effect = replies
            result, _ = propose(planner, None, self.scene, "goal")
            self.assertEqual(result["status"], "abstained")
        planner = Mock()
        planner.generate.side_effect = ["remove|cube", "YES", "EITHER", "object_00"]
        result, _ = propose(planner, None, self.scene, "goal")
        self.assertEqual([n["action"] for n in result["nodes"]], ["grasp", "release_off_table"])

    def test_spatial_order_and_object_identity(self):
        cube = self.graph["nodes"][1]
        self.graph["nodes"].extend([dict(cube, id="second"), dict(cube, id="third")])
        self.graph["ternary_relations"] = [
            {"subject": "object_00", "relation": "between", "references": ["second", "third"]}
        ]
        scene = compact_scene(self.graph)
        self.assertIn(["object_00", "between", "second", "third"], scene["relations"])
        with self.assertRaisesRegex(ValueError, "same object"):
            action_graph(answer(step("grasp"), step("place", "second", xy=[0.1, 0.6])), scene)
        self.graph["nodes"].pop()
        with self.assertRaisesRegex(ValueError, "missing scene node"):
            compact_scene(self.graph)

    def test_op3dsg_part_link_and_drawer_state(self):
        graph = {"backend": "OP3DSG", "coordinate_frame": "input capture world frame",
                 "nodes": [{"id": "obj_0", "type": "object", "label": "cabinet",
                            "center_m": [0, 0.7, 0.3], "connected_parts": ["part_0"]},
                           {"id": "part_0", "type": "part", "label": "handle",
                            "center_m": [0, 0.6, 0.3]}], "relations": []}
        scene = compact_scene(graph)
        pull = step("pull", "part_0")
        plan = action_graph(answer(pull, step("push_drawer", "part_0")), scene)
        self.assertEqual(plan["nodes"][1]["postconditions"], ["empty", "closed"])
        with self.assertRaises(ValueError):
            action_graph(answer(pull, pull), scene)
        graph["nodes"].append(dict(graph["nodes"][0], id="obj_1"))
        with self.assertRaisesRegex(ValueError, "one parent"):
            action_graph(answer(pull), compact_scene(graph))
        scene["relations"].clear()
        with self.assertRaises(ValueError):
            action_graph(answer(pull), scene)

    def test_image_pairing(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            image = Image.new("RGB", (4, 3), "red")
            image.save(path / "rgb.png")
            report = path / "report.json"
            report.write_text(json.dumps({"inputs": {"rgb": {"path": "rgb.png"}}}))
            self.graph["provenance"] = {"detections_report": str(report),
                                        "rgb_sha256": hashlib.sha256(image.tobytes()).hexdigest()}
            self.assertEqual(wrist_image(self.graph, None)[0].tobytes(), image.tobytes())
            Image.new("RGB", (4, 3), "blue").save(path / "rgb.png")
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                wrist_image(self.graph, None)

    def test_goal_inference_and_visual_grounding(self):
        image = Image.new("RGB", (4, 3))
        goal = "My little block belongs in the middle."
        planner = Mock()
        planner.generate.side_effect = ["move|little block|center", "CARRY", "YES", "object_00"]
        plan, attempts = propose(planner, image, self.scene, goal)
        self.assertEqual([n["action"] for n in plan["nodes"]], ["grasp", "place"])
        self.assertEqual(plan["nodes"][-1]["target_xy_m"], [0, 0.55])
        self.assertIn(goal, planner.generate.call_args_list[0].args[1])
        self.assertIs(planner.generate.call_args.args[0], image)
        self.assertIn("object_00", planner.generate.call_args.args[1])
        self.assertEqual(attempts[0]["grounding"], {"little block": "object_00"})

    def test_timed_grasp_preserves_duration_and_target(self):
        for phrase, seconds in (("10second", 10), ("10 second", 10), ("10 seconds", 10),
                                ("next 10 minutes", 600), ("10 minutes", 600),
                                ("1 minute", 60), ("the next 0.5 min", 30)):
            with self.subTest(phrase=phrase):
                goal = f"Pick up the red cube and hold it for {phrase}."
                planner = Mock()
                planner.generate.side_effect = ["grasp|red cube", "YES", "object_00"]
                result, _ = propose(planner, None, self.scene, goal)
                self.assertIn("hold it.", planner.generate.call_args_list[0].args[1])
                self.assertIn(goal, planner.generate.call_args.args[1])
                grasp, hold = result["nodes"]
                self.assertEqual(grasp["action"], "grasp")
                self.assertEqual(hold["action"], "hold")
                self.assertEqual(hold["target"], grasp["target"])
                self.assertEqual(hold["duration_s"], seconds)
                self.assertEqual(hold["preconditions"], ["held"])
                self.assertIn("duration_elapsed", hold["postconditions"])
                self.assertEqual(result["edges"][0]["target"], hold["id"])

    def test_invalid_or_unrelated_timing_does_not_start_a_hold(self):
        for phrase in ("for 0 seconds", "for -1 min", "for 1 min and 2 sec"):
            with self.assertRaises(ValueError):
                split_duration(f"Hold the cube {phrase}")
        for duration in (0, -1, True, "10", float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                action_graph(answer(step("grasp"), step("hold", duration_s=duration)), self.scene)
        with self.assertRaises(ValueError):
            action_graph(answer(step("hold", duration_s=10)), self.scene)
        self.scene["nodes"]["other"] = self.scene["nodes"]["object_00"]
        with self.assertRaises(ValueError):
            action_graph(answer(step("grasp"), step("hold", "other", duration_s=10)), self.scene)
        planner = Mock()
        planner.generate.return_value = "push|cube|forward|0.1"
        result, _ = propose(planner, None, self.scene, "Push the cube for 10 seconds")
        self.assertEqual(result["status"], "abstained")

    def test_displacement_and_multi_action_prediction(self):
        planner = Mock()
        planner.generate.side_effect = ["move|cube|forward|0.12", "SLIDE", "YES", "object_00"]
        plan, _ = propose(planner, None, self.scene, "Scoot it forward 12 cm.")
        self.assertEqual(plan["nodes"][0]["action"], "push")
        self.assertEqual(plan["nodes"][0]["target_xy_m"], [0, 0.52])
        commands = parse_intent("move|object_00|0.2|0.5\npush|object_00|right|0.1")
        result = compile_commands(commands, self.scene)
        self.assertEqual(result["nodes"][-1]["target_xy_m"], [0.3, 0.5])
        self.assertEqual(self.scene["nodes"]["object_00"]["center_m"], [0, 0.4, 0.275])
        self.assertEqual(len(result["edges"]), 2)

    def test_scene_size_only_changes_unconstrained_method(self):
        self.scene["nodes"]["object_00"]["aabb_m"] = [[-0.06, 0.34, 0.25], [0.06, 0.46, 0.3]]
        planner = Mock()
        for mode in ("EITHER", "CARRY"):
            planner.generate.side_effect = ["move|cube|forward|0.15", mode, "YES", "object_00"]
            result, _ = propose(planner, None, self.scene, "goal")
            if mode == "EITHER":
                self.assertEqual(result["nodes"][0]["action"], "push")
            else:
                self.assertEqual(result["status"], "abstained")

    def test_retry_and_abstention(self):
        planner = Mock()
        planner.generate.side_effect = ["bad output", "grasp|cube", "YES", "object_00"]
        result, attempts = propose(planner, None, self.scene, "goal")
        self.assertEqual(result["status"], "proposed")
        self.assertIn("error", attempts[0])
        planner.generate.side_effect = ["{}", "[]"]
        result, _ = propose(planner, None, self.scene, "goal")
        self.assertEqual(result["status"], "invalid")
        self.assertEqual(result["nodes"], [])
        for replies in (["skip", "skip"], ["remove|cube", "NO"], ["grasp|mug", "YES", "NONE"],
                        ["move|cube|left|2", "CARRY", "YES", "object_00"]):
            planner.generate.side_effect = replies
            result, _ = propose(planner, None, self.scene, "goal")
            self.assertEqual(result["status"], "abstained")
            self.assertFalse(result["nodes"])
        abstained = action_graph('{"steps":[],"reason":"no match"}', self.scene)
        self.assertEqual(abstained["status"], "abstained")
