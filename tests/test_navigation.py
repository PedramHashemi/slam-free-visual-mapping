import unittest

from graph.path_search import related, route
from localization.relocalization import rank
from navigation import plan


def graph(*edges):
    return dict(map_id="map", nodes=[dict(place=i) for i in range(5)],
                evidence=[dict(source=a, target=b, kind=k, run_id="visit") for a, b, k in edges])


VERIFIED = "verified_traversal"
INFERRED = "inferred_adjacency"
OVERLAP = "visual_overlap"


def observation(status, *scores):
    return dict(status=status, candidates=[dict(place=p, score=s) for p, s in scores])


class NavigationTests(unittest.TestCase):
    def test_depth_and_cycles(self):
        g = graph((0, 1, OVERLAP), (1, 0, OVERLAP), (1, 2, INFERRED), (2, 3, "revisit"))
        self.assertEqual([r["place"] for r in related(g, 0, 0)], [0])
        self.assertEqual([r["place"] for r in related(g, 0, 1)], [0, 1])
        hits = related(g, 0, 100)
        self.assertEqual([r["place"] for r in hits], [0, 1, 2])
        self.assertEqual(hits[-1]["kinds"], [OVERLAP, INFERRED])
        self.assertAlmostEqual(hits[-1]["score"], .325)
        with self.assertRaises(ValueError):
            related(g, 0, -1)

    def test_stronger_path_respects_hop_budget(self):
        g = graph((0, 2, OVERLAP), (0, 1, VERIFIED), (1, 2, VERIFIED), (2, 3, INFERRED))
        hits = {r["place"]: r for r in related(g, 0, 2)}
        self.assertEqual(hits[2]["path"], [0, 1, 2])
        self.assertEqual(hits[3]["path"], [0, 2, 3])

    def test_minimum_hops_and_no_unverified_shortcut(self):
        g = graph((0, 3, INFERRED), (0, 3, OVERLAP), (0, 1, VERIFIED),
                  (1, 2, VERIFIED), (2, 3, VERIFIED), (0, 2, VERIFIED), (2, 0, VERIFIED))
        self.assertEqual(route(g, 0, 3), [0, 2, 3])
        self.assertIsNone(route(g, 3, 0))
        self.assertIsNone(route(g, 0, 4))
        self.assertEqual(route(g, 0, 0), [0])
        with self.assertRaises(ValueError):
            route(g, 0, 99)

    def test_context_can_challenge_but_never_confirm(self):
        g = graph((0, 2, VERIFIED))
        previous = observation("recognized", (0, 1))
        current = observation("recognized", (1, .6), (2, .45))
        result = rank(g, current, previous)
        self.assertEqual(result["status"], "ambiguous")
        self.assertEqual([c["place"] for c in result["candidates"]], [2, 1])
        self.assertIsNone(plan(g, result, 2)["path"])
        self.assertEqual(rank(g, current, previous, exclude_run="visit")["place"], 1)
        for status in ("unknown", "ambiguous"):
            result = rank(g, observation(status, (2, .8)), previous)
            self.assertEqual(result["status"], status)
            self.assertIsNone(result["place"])
            self.assertEqual(plan(g, result, 2)["status"], "location_uncertain")
        self.assertEqual(rank(g, observation("unknown"), previous)["candidates"], [])
