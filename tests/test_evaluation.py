from pathlib import Path
import tempfile
import unittest

from simulation.evaluate.__main__ import planner_checks, validate
from simulation.evaluate.metrics import connectivity, recognition, tracking, translation_precision
from simulation.evaluate.scenarios import generate


class EvaluationTests(unittest.TestCase):
    def test_scoring_abstentions_and_wrong_places(self):
        scores = recognition([0, 1, 2, "unknown", "ambiguous"], [0, "unknown", 1, 0, "ambiguous"])
        self.assertEqual(scores["correct_places"], 1)
        self.assertEqual(scores["false_recognitions"], 2)
        self.assertEqual(scores["exact_decisions"], 2)
        self.assertEqual(scores["precision"], .3333)
        self.assertEqual(scores["recall"], .3333)
        self.assertEqual(scores["unknown_rate"], .2)
        self.assertIsNone(recognition(["unknown"], ["unknown"])["precision"])
        self.assertIsNone(recognition(["unknown"], [0])["recall"])

    def test_invalid_labels(self):
        for labels in ([], [True], [-1], ["0"], ["missing"], {"place": 0}):
            with self.assertRaises(ValueError):
                validate(labels)
        with self.assertRaises(ValueError):
            recognition([0, 1], [0])

    def test_graph_ignores_gaps_and_other_visits(self):
        event = dict(source=0, target=1, kind="inferred_adjacency", run_id="a")
        metrics = connectivity([0, 1, "unknown", 2], [event])
        self.assertEqual(metrics["recall"], 1)
        graph = dict(nodes=[dict(place=i) for i in range(3)],
                     evidence=[event, dict(event, source=1, target=2, run_id="b")])
        self.assertEqual(planner_checks(graph, [0, 1, 2, 0], "a")["passed"], 0)

    def test_track_motion_and_lifetime(self):
        frames = [dict(tracks=[dict(id=0, xy=[40, 50]), dict(id=1, xy=[60, 70])], recovered=0),
                  dict(tracks=[dict(id=0, xy=[43, 50]), dict(id=1, xy=[80, 90])], recovered=0)]
        self.assertEqual(translation_precision(frames)["precision"], .5)
        self.assertEqual(tracking(frames)["mean_observations"], 2)

    def test_generator_labels_and_reproducibility(self):
        with tempfile.TemporaryDirectory() as root:
            a, b = Path(root) / "a", Path(root) / "b"
            cases = generate(a)
            self.assertEqual(cases, generate(b))
            self.assertEqual(len(cases), 9)
            self.assertEqual(len(list((a / "reference").glob("*.png"))), 24)
            for name, labels in cases.items():
                validate(labels)
                self.assertEqual(len(list((a / name).glob("*.png"))), len(labels))
                self.assertEqual((a / name / "000000.png").read_bytes(),
                                 (b / name / "000000.png").read_bytes())
