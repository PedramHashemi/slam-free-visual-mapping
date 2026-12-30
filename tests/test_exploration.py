import unittest

from navigation.control import Simulator, follow
from navigation.exploration import branches, explore
from tests.test_navigation import graph, INFERRED, OVERLAP, VERIFIED


def fix(place):
    return dict(place=place, status="recognized")


class ExplorationTests(unittest.TestCase):
    def setUp(self):
        self.map = graph((0, 1, VERIFIED), (1, 2, VERIFIED), (1, 3, INFERRED),
                         (1, 3, INFERRED), (2, 4, INFERRED), (0, 4, OVERLAP))

    def test_visit_nearest_inspection_source_only(self):
        proposal = explore(self.map, fix(0))
        self.assertEqual(proposal["path"], [0, 1])
        self.assertEqual(proposal["inspect"]["target"], 3)
        self.assertEqual(proposal["inspect"]["sightings"], 2)
        self.assertEqual(len(proposal["branches"]), 4)
        sim = Simulator()
        trace = follow(self.map, proposal, enumerate(map(fix, [0, 1, 3])), sim)
        self.assertEqual(trace["status"], "inspection_required")
        self.assertEqual(sim.commands, [dict(action="waypoint", source=0, target=1),
                                        dict(action="stop", reason="inspection_required")])
        self.assertEqual(branches(self.map), proposal["branches"])

    def test_unavailable_branches_and_direction(self):
        self.assertEqual(explore(self.map, fix(4))["status"], "no_reachable_branch")
        self.assertEqual(explore(graph((0, 1, VERIFIED)), fix(0))["status"], "no_pending_branches")
        directed = graph((0, 1, VERIFIED), (1, 0, INFERRED))
        self.assertEqual(explore(directed, fix(1))["path"], [1])
        self.assertIsNone(explore(directed, dict(status="unknown"))["path"])

    def test_progress_waits_for_each_hop(self):
        sim = Simulator()
        result = follow(self.map, dict(path=[0, 1, 2]), enumerate(map(fix, [0, 0, 1, 1, 2])), sim)
        self.assertEqual([t["waypoint_index"] for t in result["trace"]], [0, 0, 1, 1, 2])
        self.assertEqual([cmd.get("target") for cmd in sim.commands], [1, 2, None])
        self.assertEqual(result["status"], "arrived")

    def test_stop_conditions(self):
        for observations, reason in [
            ([], "observations_exhausted"),
            ([(0, fix(0)), (2, fix(1))], "frame_gap"),
            ([(0, fix(0)), (0, fix(1))], "frame_gap"),
            ([(0, fix(0)), (1, fix(2))], "off_route"),
            ([(0, fix(1))], "off_route"),
            (list(enumerate(map(fix, [0, 0, 0]))), "stalled"),
            ([(0, fix(0)), (1, dict(status="ambiguous", place=None))], "location_uncertain"),
            ([(0, dict(status="unknown", place=None))], "location_uncertain"),
        ]:
            with self.subTest(observations=observations):
                sim = Simulator()
                result = follow(self.map, dict(path=[0, 1, 2]), observations, sim, max_wait=2)
                self.assertEqual(result["status"], reason)
                self.assertEqual(sim.commands[-1], dict(action="stop", reason=reason))
                self.assertLessEqual(len(sim.commands), 2)

    def test_reject_entire_unverified_plan_before_first_hop(self):
        sim = Simulator()
        follow(self.map, dict(path=[0, 1, 3]), [(0, fix(0))], sim)
        self.assertEqual(sim.commands, [dict(action="stop", reason="unverified_path")])

    def test_exception_still_requests_stop(self):
        def broken():
            yield 0, fix(0)
            raise RuntimeError("observation failed")

        sim = Simulator()
        with self.assertRaises(RuntimeError):
            follow(self.map, dict(path=[0, 1]), broken(), sim)
        self.assertEqual(sim.commands[-1], dict(action="stop", reason="interrupted"))
