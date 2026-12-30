import json
import os
import tempfile
from pathlib import Path
import unittest
from uuid import UUID, uuid4

import cv2
import numpy as np
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from memory.landmarks.repository import Recording, covisible
from memory.observations import Observation
from memory.persistence.database import database
from memory.vector_store.pgvector_store import PgVectorStore, orb_bits
from tracking.persistent_landmarks import Evidence
from vision.feature_detection import Features, OrbExtractor
from vision.__main__ import run


class DescriptorTests(unittest.TestCase):
    def test_binary_encoding(self):
        self.assertEqual(orb_bits(bytes(31) + b"\x03"), "0" * 254 + "11")
        with self.assertRaises(ValueError):
            orb_bits(bytes(31))


@unittest.skipUnless(os.getenv("MAPPING_TEST_DB") == "1", "requires migrated pgvector")
class MemoryTests(unittest.TestCase):
    def setUp(self):
        engine = database()
        self.addCleanup(engine.dispose)
        recording = Recording(engine)
        self.runs = [recording.run_id]

        def cleanup():
            with engine.begin() as conn:
                for table in ("feature_observations", "landmarks", "observations"):
                    conn.execute(text(f"DELETE FROM {table} WHERE run_id = ANY(:runs)"),
                                 {"runs": self.runs})

        self.addCleanup(cleanup)
        self.engine = engine
        self.recording = recording

    def test_recovery_after_reload(self):
        rng = np.random.default_rng(18)
        view = rng.integers(256, size=(240, 320), dtype=np.uint8)
        frames = [Observation(Path(f"{i}.png"), i, image)
                  for i, image in enumerate([view, np.zeros_like(view), view])]
        with tempfile.TemporaryDirectory() as folder:
            run(frames, Path(folder) / "output", OrbExtractor(100), recording=self.recording)
        self.engine.dispose()
        with self.engine.connect() as conn:
            hits = conn.execute(text("""
                SELECT track, source_frame, confidence FROM feature_observations
                WHERE run_id = :run AND frame = 2 AND source_frame IS NOT NULL
            """), {"run": self.recording.run_id}).all()
        self.assertGreater(len(hits), 50)
        self.assertTrue(all(source == 0 and 0 < score < 1 for _, source, score in hits))
        neighbors = covisible(self.engine, self.recording.run_id, hits[0].track)
        self.assertEqual(neighbors[0].shared_frames, 2)

    def test_history_search_and_rollback(self):
        engine, recording = self.engine, self.recording
        key = {"run": recording.run_id}
        frame = Observation(Path("test.png"), 0, np.zeros((64, 64), np.uint8))
        raw = uuid4().bytes + uuid4().bytes
        changed = bytes([raw[0] ^ 3]) + raw[1:]
        features = Features([cv2.KeyPoint(5, 6, 8)], np.frombuffer(raw, np.uint8)[None])
        recording.save(0, frame, features, [(9, 1)], {})
        features.descriptors = np.frombuffer(changed, np.uint8)[None]
        recording.save(1, frame, features, [(9, 2)], {0: Evidence(0, 2, 0.65)})
        with self.assertRaises(IntegrityError):
            recording.save(2, frame, features, [(9, 1)], {})
        engine.dispose()
        hit = PgVectorStore(engine).search(changed, 1)[0]
        self.assertEqual((hit.run_id, hit.track, hit.distance), (recording.run_id, 9, 2))
        with engine.connect() as conn:
            self.assertEqual(conn.scalar(text(
                "SELECT count(*) FROM observations WHERE run_id = :run"), key), 2)
            rows = conn.execute(text("""
                SELECT descriptor, match_distance FROM feature_observations
                WHERE run_id = :run ORDER BY frame
            """), key).all()
            self.assertEqual(rows, [(raw, None), (changed, 2)])

    def process(self, recording, images):
        frames = [Observation(Path(f"{i}.png"), i, image) for i, image in enumerate(images)]
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "output"
            run(frames, output, OrbExtractor(120), recording=recording, max_gap=1)
            return [json.loads(line) for line in (output / "frames.jsonl").read_text().splitlines()]

    def test_archive_recovery_and_continuation(self):
        image = np.random.default_rng(42).integers(256, size=(240, 320), dtype=np.uint8)
        frames = self.process(self.recording, [image] + [np.zeros_like(image)] * 5 + [image, image])
        self.assertGreater(frames[6]["archive_recovered"], 80)
        self.assertEqual(frames[7]["longest_active"], 3)
        for i, track in enumerate(frames[6]["tracks"]):
            if track["age"] == 2:
                self.assertEqual(track["id"], frames[0]["tracks"][i]["id"])
                self.assertEqual(track["source_frame"], 0)

    def test_reference_after_reconnect(self):
        rng = np.random.default_rng(52)
        image = rng.integers(256, size=(240, 320), dtype=np.uint8)
        other = rng.integers(256, size=image.shape, dtype=np.uint8)
        self.process(self.recording, [image])
        self.engine.dispose()
        second = Recording(self.engine, self.recording.run_id)
        self.runs.append(second.run_id)
        unknown, revisit = self.process(second, [other, np.roll(image, 4, axis=1)])
        self.assertEqual(unknown["reference_links"], [])
        links = revisit["reference_links"]
        self.assertGreater(len(links), 20)
        self.assertTrue(all(link["reference_run"] == str(self.recording.run_id)
                            for link in links))
        self.engine.dispose()
        with self.engine.connect() as conn:
            count = conn.scalar(text("""
                SELECT count(*) FROM landmark_links WHERE run_id = :run
                AND reference_run = :ref AND NOT ambiguous
            """), dict(run=second.run_id, ref=self.recording.run_id))
        self.assertEqual(count, len(links))

    def test_diverse_views_and_unique_results(self):
        frame = Observation(Path("test.png"), 0, np.zeros((64, 64), np.uint8))
        raw = uuid4().bytes + uuid4().bytes
        for i, bits in enumerate([0, 2, 20, 40, 60]):
            changed = (int.from_bytes(raw, "big") ^ ((1 << bits) - 1)).to_bytes(32, "big")
            features = Features([cv2.KeyPoint(5, 6, 8)], np.frombuffer(changed, np.uint8)[None])
            evidence = {0: Evidence(i - 1, 20, 0.6)} if i else {}
            self.recording.save(i, frame, features, [(9, i + 1)], evidence)
            if i == 3:
                probe = changed
        with self.engine.connect() as conn:
            frames = conn.scalars(text("""
                SELECT frame FROM landmark_views WHERE run_id = :run ORDER BY frame
            """), dict(run=self.recording.run_id)).all()
        self.assertEqual(frames, [0, 2, 3])
        hits = PgVectorStore(self.engine).search(probe, 5)
        self.assertEqual((hits[0].run_id, hits[0].distance), (self.recording.run_id, 0))
        self.assertEqual(len({(h.run_id, h.track) for h in hits}), len(hits))

    def test_reference_conflicts_and_scrambled_geometry(self):
        image = np.random.default_rng(7).integers(256, size=(240, 320), dtype=np.uint8)
        features = OrbExtractor(100)(image)
        n = len(features.points)
        # Simulate independent track IDs in visually identical historical views.
        for frame in range(2):
            observation = Observation(Path("test.png"), frame, image)
            tracks = [(frame * n + i, 1) for i in range(n)]
            self.recording.save(frame, observation, features, tracks, {})
        second = Recording(self.engine, self.recording.run_id)
        self.runs.append(second.run_id)
        links = second.reference_links(features, tracks)
        self.assertGreater(len(links), n)
        self.assertTrue(all(link["ambiguous"] for link in links))
        scrambled = Features(features.points[::-1], features.descriptors)
        self.assertEqual(second.reference_links(scrambled, tracks), [])

    def test_place_decisions_and_reload(self):
        rng = np.random.default_rng(77)
        image = rng.integers(256, size=(240, 320), dtype=np.uint8)
        shifted = np.roll(image, 3, axis=1)
        unrelated = rng.integers(256, size=image.shape, dtype=np.uint8)
        self.process(self.recording, [image, shifted])
        query = Recording(self.engine, self.recording.run_id)
        self.runs.append(query.run_id)
        revisit, novel, blank = self.process(query, [image, unrelated, np.zeros_like(image)])
        self.assertEqual(revisit["place"]["status"], "recognized")
        top = revisit["place"]["candidates"][0]
        self.assertEqual(top["place"], 0)
        self.assertEqual(len(top["views"]), 2)
        self.assertGreaterEqual(top["persistent"], 8)
        self.assertEqual(novel["place"]["status"], "unknown")
        self.assertEqual(blank["place"]["status"], "unknown")
        self.engine.dispose()
        with self.engine.connect() as conn:
            saved = conn.execute(text("""
                SELECT status, candidates FROM place_hypotheses
                WHERE run_id = :run ORDER BY frame
            """), dict(run=query.run_id)).all()
        self.assertEqual([row.status for row in saved], ["recognized", "unknown", "unknown"])
        self.assertEqual(saved[0].candidates, revisit["place"]["candidates"])

    def test_identical_disconnected_visits_stay_ambiguous(self):
        image = np.random.default_rng(81).integers(256, size=(240, 320), dtype=np.uint8)
        views = [image, np.roll(image, 2, axis=1)]
        self.process(self.recording, views + [np.zeros_like(image)] + views)
        query = Recording(self.engine, self.recording.run_id)
        self.runs.append(query.run_id)
        result = self.process(query, [image])[0]["place"]
        self.assertEqual(result["status"], "ambiguous")
        self.assertEqual({c["place"] for c in result["candidates"]}, {0, 3})

    def test_duplicate_reference_images_are_insufficient(self):
        image = np.random.default_rng(42).integers(256, size=(240, 320), dtype=np.uint8)
        self.process(self.recording, [image, image])
        query = Recording(self.engine, self.recording.run_id)
        self.runs.append(query.run_id)
        result = self.process(query, [image])[0]["place"]
        self.assertEqual(result["status"], "unknown")
        self.assertEqual(result["candidates"][0]["persistent"], 0)

    def test_walk_graph_reload_and_directed_confirmation(self):
        from graph.map_graph import build, confirm, load
        from localization.relocalization import locate
        from navigation import plan
        from navigation.replay import replay
        from simulation.walk import sequences

        ref, visit = sequences()
        self.process(self.recording, ref)
        map_id = self.recording.run_id
        query = Recording(self.engine, map_id)
        self.runs.append(query.run_id)
        results = self.process(query, visit)
        self.assertEqual([r["place"]["status"] for r in results], ["recognized"] * 7)
        build(self.engine, map_id, query.run_id)
        first = load(self.engine, map_id)
        build(self.engine, map_id, query.run_id)
        self.engine.dispose()
        self.assertEqual(load(self.engine, map_id), first)
        self.assertEqual([node["candidate"] for node in first["nodes"]],
                         ["corridor", "junction", "dead_end", "corridor", "corridor"])
        events = first["evidence"]
        self.assertEqual([e["details"]["path"] for e in events if e["kind"] == "loop"],
                         [[0, 2, 7, 10, 0]])
        self.assertFalse(any(e["kind"] == "verified_traversal" for e in events))
        with self.assertRaises(ValueError):
            confirm(self.engine, map_id, query.run_id, 0, "No transition")
        confirm(self.engine, map_id, query.run_id, 2, "Synthetic fixture only")
        build(self.engine, map_id, query.run_id)
        verified = [e for e in load(self.engine, map_id)["evidence"]
                    if e["kind"] == "verified_traversal"]
        self.assertEqual([(e["source"], e["target"]) for e in verified], [(2, 4)])

        initial = replay(self.engine, first, query.run_id)
        self.assertEqual(initial["status"], "inspection_required")
        self.assertEqual(initial["commands"], [dict(action="stop", reason="inspection_required")])
        location = locate(self.engine, first, query.run_id, 0)
        self.assertEqual(plan(first, location, 4)["status"], "no_verified_route")
        confirm(self.engine, map_id, query.run_id, 1, "Synthetic fixture only")
        self.engine.dispose()
        graph = load(self.engine, map_id)
        self.assertEqual(plan(graph, location, 4)["path"], [0, 2, 4])
        inspection = replay(self.engine, graph, query.run_id)
        self.assertEqual(inspection["proposal"]["path"], [0, 2])
        self.assertEqual(inspection["proposal"]["inspect"]["target"], 7)
        self.assertEqual(inspection["status"], "inspection_required")
        progress = replay(self.engine, graph, query.run_id, target=4)
        self.assertEqual(progress["status"], "arrived")
        self.assertEqual([c.get("target") for c in progress["commands"]], [2, 4, None])
        self.assertEqual(replay(self.engine, graph, query.run_id, 2, 0)["status"],
                         "no_verified_route")
        self.assertEqual(load(self.engine, map_id), graph)
        arrival = locate(self.engine, graph, query.run_id, 2)
        self.assertEqual(arrival["candidates"][0]["context"]["path"], [2, 4])
        self.assertEqual(plan(graph, arrival, 4)["status"], "already_there")
        self.assertEqual(plan(graph, arrival, 0)["status"], "no_verified_route")
        with self.assertRaises(ValueError):
            locate(self.engine, graph, query.run_id, 99)

    def test_graph_overlap_across_gap_preserves_distinct_places(self):
        from graph.map_graph import build, load

        image = np.random.default_rng(42).integers(256, size=(240, 320), dtype=np.uint8)
        self.process(self.recording, [image, np.zeros_like(image), image])
        build(self.engine, self.recording.run_id)
        graph = load(self.engine, self.recording.run_id)
        self.assertEqual([node["place"] for node in graph["nodes"]], [0, 2])
        self.assertEqual({e["kind"] for e in graph["evidence"]}, {"visual_overlap", "revisit"})
        self.assertTrue(all(not node["neighbors"] for node in graph["nodes"]))

    def test_labeled_folder_evaluation(self):
        from simulation.evaluate.__main__ import evaluate
        from simulation.evaluate.scenarios import write_images

        image = np.random.default_rng(108).integers(256, size=(240, 320), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            write_images(root / "ref", [image, np.roll(image, 3, axis=1)])
            write_images(root / "visit", [image, np.zeros_like(image)])
            labels = root / "labels.json"
            labels.write_text('[0, "unknown"]')
            report = evaluate(self.engine, root / "out", 3, 120,
                              [root / "ref", root / "visit", labels])
            self.runs.extend([UUID(report["reference"]["run_id"]),
                              UUID(report["cases"]["recorded"]["run_id"])])
            saved = json.loads((root / "out" / "report.json").read_text())
            self.assertEqual(saved["summary"]["exact_decisions"], 2)
            self.assertNotIn("planner", saved)
            self.assertNotIn("translation", saved["reference"])
