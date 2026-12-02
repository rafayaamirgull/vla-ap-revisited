import unittest

from inspect_graph import build_graph


class GraphAdapterTest(unittest.TestCase):
    def test_upstream_initial_and_unified_formats_preserve_evidence(self):
        prior = {
            "object": {
                "obj_0": {"label": "furniture", "center": [0, 0, 0], "extent": [1, 2, 3]},
                "obj_1": {"label": "raven figurine", "center": [0, 0.3, 0.4], "extent": [0.1] * 3},
            },
            "part": {
                "part_0": {"label": "handle", "center": [0.05, 0, 0], "extent": [0.01] * 3},
            },
            "spatial_relation": {"1": [[0, "on"]]},
            "functional_relation": [],
        }
        unified = {
            "object": {
                **prior["object"],
                "obj_0": {
                    **prior["object"]["obj_0"],
                    "label": "drawer",
                    "center": [0.0004, 0, 0],
                    "connected_parts": ["part_0"],
                    "affordance": ["pull open"],
                },
            },
            "part": {
                "part_0": {**prior["part"]["part_0"], "affordance": ["grasp"]},
            },
            "spatial_relation": [{"pair": ["obj_0", "part_0"], "label": "part of"}],
            "functional_relation": [
                {"pair": ["obj_1", "obj_0"], "label": "stow after opening",
                 "score": 0.8, "reason": "A container may provide storage."},
                {"pair": ["part_9", "obj_0"], "label": "push closed", "score": 0.5},
            ],
        }

        initial = build_graph(prior)
        self.assertAlmostEqual(initial["pairwise_geometry"][0]["center_distance_m"], 0.5)

        graph = build_graph(prior, unified)
        drawer = graph["nodes"][0]
        self.assertEqual((drawer["prior_label"], drawer["label"]), ("furniture", "drawer"))
        self.assertEqual(drawer["connected_parts"], ["part_0"])
        self.assertEqual(drawer["affordance_hypotheses"], ["pull open"])
        self.assertEqual(graph["relations"][0]["pair"], ["obj_1", "obj_0"])
        self.assertEqual(graph["relations"][0]["evidence"], "geometry_prior_hypothesis")
        self.assertEqual(graph["relations"][1]["pair"], ["obj_0", "part_0"])
        self.assertEqual(graph["relations"][2]["score"], 0.8)
        self.assertEqual(graph["rejected_claims"][0]["rejection"], "unknown_node")
        self.assertEqual(graph["manipulation_status"], "requires_validation")

        unified["object"]["obj_0"]["center"][0] = 0.25
        with self.assertRaisesRegex(ValueError, "geometry differs"):
            build_graph(prior, unified)
