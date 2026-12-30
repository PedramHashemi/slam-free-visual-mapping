import unittest

from mapping.corridor_mapping import transitions
from mapping.intersection_detection import classify


class GraphTests(unittest.TestCase):
    def test_gaps_and_repeated_frames(self):
        rows = [(0, 0, .7), (1, 0, .8), (2, 1, .9), (4, 0, .9)]
        self.assertEqual(list(transitions(rows)), [
            (0, 1, "inferred_adjacency", 2, dict(from_frame=1, scores=[.8, .9]))])

    def test_backtracking_is_not_a_loop(self):
        def loops(path):
            events = transitions((i, p, .9) for i, p in enumerate(path))
            return [d["path"] for _, _, kind, _, d in events if kind == "loop"]
        self.assertEqual(loops("ABCBA"), [])
        self.assertEqual(loops("ABCBDA"), [list("ABDA")])

    def test_visual_overlap_and_endpoints_do_not_imply_branches_or_dead_ends(self):
        evidence = [dict(source=1, target=2, kind="visual_overlap"),
                    dict(source=0, target=1, kind="inferred_adjacency")]
        nodes = list(classify(range(3), evidence))
        self.assertEqual(nodes[1]["neighbors"], [0])
        self.assertEqual(nodes[2]["neighbors"], [])
        self.assertTrue(all(n["candidate"] == "unknown" for n in nodes))
