import os
from pathlib import Path
import unittest
from uuid import uuid4

import cv2
import numpy as np
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from memory.landmarks.repository import Recording
from memory.observations import Observation
from memory.persistence.database import database
from memory.vector_store.pgvector_store import PgVectorStore, orb_bits
from vision.feature_detection import Features


class DescriptorTests(unittest.TestCase):
    def test_binary_encoding(self):
        self.assertEqual(orb_bits(bytes(31) + b"\x03"), "0" * 254 + "11")
        with self.assertRaises(ValueError):
            orb_bits(bytes(31))


@unittest.skipUnless(os.getenv("MAPPING_TEST_DB") == "1", "requires migrated pgvector")
class MemoryTests(unittest.TestCase):
    def test_history_search_and_rollback(self):
        engine = database()
        self.addCleanup(engine.dispose)
        recording = Recording(engine)
        key = {"run": recording.run_id}

        def cleanup():
            with engine.begin() as conn:
                for table in ("feature_observations", "landmarks", "observations"):
                    conn.execute(text(f"DELETE FROM {table} WHERE run_id = :run"), key)

        self.addCleanup(cleanup)
        frame = Observation(Path("test.png"), 0, np.zeros((64, 64), np.uint8))
        raw = uuid4().bytes + uuid4().bytes
        changed = bytes([raw[0] ^ 3]) + raw[1:]
        features = Features([cv2.KeyPoint(5, 6, 8)], np.frombuffer(raw, np.uint8)[None])
        recording.save(0, frame, features, [(9, 1)], [])
        features.descriptors = np.frombuffer(changed, np.uint8)[None]
        recording.save(1, frame, features, [(9, 2)], [cv2.DMatch(0, 0, 2.)])
        with self.assertRaises(IntegrityError):
            recording.save(2, frame, features, [(9, 1)], [])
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
