"""Model-free checks for basket planning and physical containment."""

import unittest

from sorting import BASKETS, compile_sort, sequence


class BasketTests(unittest.TestCase):
    def test_validate_entire_batch(self):
        scene = {"nodes": {name: {"type": "object"} for name in ("a", "b", "c")}}
        for answer in ("skip", "a|purple_basket", "missing|red_basket",
                       "a|red_basket\na|yellow_basket", "a|red_basket\nb|red_basket\nc|red_basket"):
            with self.subTest(answer=answer), self.assertRaises(ValueError):
                compile_sort(answer, scene)
        plan = compile_sort("a|red_basket\nb|yellow_basket", scene)
        self.assertEqual(len(plan["edges"]), 3)
        self.assertEqual([n["slot"] for n in plan["nodes"] if "slot" in n], [0, 0])

    def test_rotated_box_width_and_loading_order(self):
        scene = {"nodes": {"cube": {"type": "object"},
                           "box": {"type": "object", "aabb_m": [[0,0,0],[.13,.14,.10]]}}}
        answer = "cube|yellow_basket\nbox|yellow_basket"
        plan = compile_sort(answer, scene, {"box": ("proxy", .068)})
        self.assertEqual(plan["nodes"][0]["target"], "box")
        self.assertEqual(plan["nodes"][0]["box_geom"], "proxy")
        self.assertEqual(plan["nodes"][3]["slot"], 1)
        for boxes in ({}, {"box": ("proxy", .09)}):
            with self.assertRaisesRegex(ValueError, "8.5 cm"):
                compile_sort(answer, scene, boxes)

    def test_two_objects_settle_in_same_basket(self):
        from replay import scene_module, LiveSceneGraph
        from action_primitives.run import initialize

        sim = scene_module.build_scene(cube_only=True, sorting=True)
        data = initialize(sim)
        live = LiveSceneGraph(sim.model, data, sim.objects)
        graph = live.snapshot(data)
        scene = {"nodes": {n["id"]: n for n in graph["nodes"]}}
        self.assertTrue(set(BASKETS) <= scene["nodes"].keys())
        plan = compile_sort("red_cube|yellow_basket\ntissue_box|yellow_basket", scene)
        placed = sequence(sim, data, graph, plan["nodes"])
        self.assertEqual(placed, [("red_cube", "yellow_basket"), ("tissue_box", "yellow_basket")])
        self.assertFalse(any(n["table_contact"] for n in live.snapshot(data)["nodes"]
                             if n["type"] == "object"))
