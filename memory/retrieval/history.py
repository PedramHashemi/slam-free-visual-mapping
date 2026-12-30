"""Retrieve candidate frames by descriptor votes, then verify the entire view."""
from collections import defaultdict
from dataclasses import dataclass

import cv2
import numpy as np
from sqlalchemy import text

from memory.vector_store.pgvector_store import orb_bits
from vision.feature_detection import Features
from vision.image_matching import match_orb


@dataclass(frozen=True)
class Hit:
    frame: int
    track: int
    distance: int
    age: int


def retrieve(engine, run_id, features, before=None):
    if len(features.points) < 8:
        return {}
    # Probe a spatially distributed subset of the grid-ranked ORB descriptors.
    probes = [orb_bits(d.tobytes()) for d in features.descriptors[:64]]
    votes = text("""
        WITH votes AS (
            SELECT probe.id, hit.frame
            FROM unnest(CAST(:bits AS text[])) WITH ORDINALITY AS probe(bits, id)
            CROSS JOIN LATERAL (
                SELECT frame, descriptor <~> CAST(probe.bits AS bit(256)) AS distance
                FROM landmark_views WHERE run_id = :run AND frame < :cutoff
                ORDER BY distance LIMIT 12
            ) hit WHERE hit.distance <= 48
        )
        SELECT frame FROM votes GROUP BY frame HAVING count(DISTINCT id) >= 3
        ORDER BY count(DISTINCT id) DESC, frame LIMIT 6
    """)
    options = defaultdict(dict)
    with engine.begin() as conn:
        conn.execute(text("SET LOCAL hnsw.iterative_scan = 'strict_order'"))
        frames = conn.scalars(votes, dict(bits=probes, run=run_id,
                                         cutoff=before if before is not None else 2147483647)).all()
        for frame in frames:
            rows, old = load_view(conn, run_id, frame)
            if not rows:
                continue
            _, matches = match_orb(old, features)
            for m in matches:
                if m.distance > 48:
                    continue
                track = rows[m.queryIdx].track
                group = options[m.trainIdx]
                if track not in group or m.distance < group[track][1]:
                    group[track] = (frame, int(m.distance))

        ids = sorted({track for group in options.values() for track in group})
        if not ids:
            return {}
        counts = conn.execute(text("""
            SELECT track, count(*), max(frame) FROM feature_observations
            WHERE run_id = :run AND track = ANY(:ids) GROUP BY track
        """), dict(run=run_id, ids=ids))
        ages = {track: count for track, count, last in counts
                if before is None or last < before}
    return {i: [Hit(frame, track, distance, ages[track])
                for track, (frame, distance) in group.items() if track in ages]
            for i, group in options.items()}


def load_view(conn, run_id, frame):
    rows = conn.execute(text("""
        SELECT track, x, y, size, angle, descriptor FROM feature_observations
        WHERE run_id = :run AND frame = :frame ORDER BY track
    """), dict(run=run_id, frame=frame)).all()
    if not rows:
        return [], None
    old = Features([cv2.KeyPoint(r.x, r.y, r.size, r.angle) for r in rows],
                   np.frombuffer(b"".join(r.descriptor for r in rows), np.uint8)
                   .reshape(-1, 32))
    return rows, old
