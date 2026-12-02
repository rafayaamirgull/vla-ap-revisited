import unittest
from types import SimpleNamespace

from prior_options import expand_part_vocabulary


class PriorOptionsTest(unittest.TestCase):
    def test_expansion_uses_exact_effective_parent_names(self):
        def upstream(raw_tags, knowledge, cfg):
            return ["Drawer ", "potato", "window"], ["window:handle"]

        curate = expand_part_vocabulary(upstream)
        knowledge = {"ram_add_part": {
            "drawer": ["handle", "knob"],
            "pot": ["lid"],
            "window": ["handle"],
        }}
        objects, parts = curate(["potato", "window"], knowledge,
                                SimpleNamespace(use_part_knowledge=True))
        self.assertEqual(objects, ["Drawer ", "potato", "window"])
        self.assertEqual(parts, ["window:handle", "drawer:handle", "drawer:knob"])

        _, disabled = curate(["potato", "window"], knowledge,
                             SimpleNamespace(use_part_knowledge=False))
        self.assertEqual(disabled, ["window:handle"])

    def test_graph_guided_vocabulary_keeps_standalone_parts(self):
        def upstream(raw_tags, knowledge, cfg):
            return ["cabinet", "radiator"], ["window:handle", "wall_plug"]

        curate = expand_part_vocabulary(upstream, {"cabinet"})
        knowledge = {"ram_add_part": {"cabinet": ["handle", "knob"], "radiator": ["valve"]}}
        objects, parts = curate([], knowledge, SimpleNamespace(use_part_knowledge=True))
        self.assertEqual(objects, ["cabinet", "radiator"])
        self.assertEqual(parts, ["wall_plug", "handle", "knob"])
