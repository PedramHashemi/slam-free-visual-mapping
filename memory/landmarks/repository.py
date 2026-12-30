import json
from collections import Counter
from uuid import uuid4

from sqlalchemy import text

from localization.place_recognition import index_places, recognize
from memory.retrieval.history import retrieve
from memory.vector_store.pgvector_store import orb_bits


class Recording:
    """One tracker session. Commit each observation and its tracks atomically."""

    def __init__(self, engine, reference_run=None):
        self.engine = engine
        self.run_id = uuid4()

        self.reference_run = reference_run
        if reference_run is not None:
            with engine.connect() as conn:
                if not conn.scalar(text("SELECT 1 FROM observations WHERE run_id = :run LIMIT 1"),
                                   {"run": reference_run}):
                    raise ValueError(f"Unknown reference recording {reference_run}")

            index_places(engine, reference_run)

    def archive(self, features, cutoff):
        return retrieve(self.engine, self.run_id, features, cutoff)

    def reference_links(self, features, tracks):
        if self.reference_run is None:
            return []
        hits = retrieve(self.engine, self.reference_run, features)
        counts = Counter(hit.track for group in hits.values() for hit in group)
        return [dict(track=tracks[i][0], reference_run=str(self.reference_run),
                     reference_frame=hit.frame, reference_track=hit.track,
                     distance=hit.distance,
                     ambiguous=len(group) > 1 or counts[hit.track] > 1)
                for i, group in hits.items() for hit in group]

    def save(self, index, frame, features, tracks, evidence, links=()):
        place = None
        if self.reference_run is not None:
            place = recognize(self.engine, self.reference_run, features, links)
            place["reference_run"] = str(self.reference_run)
        key = dict(run=self.run_id, frame=index)
        new, measurements = [], []
        items = zip(tracks, features.points, features.descriptors, strict=True)
        for i, ((track, age), point, descriptor) in enumerate(items):
            raw = descriptor.tobytes()
            if age == 1:
                new.append(dict(key, track=track, bits=orb_bits(raw)))
            hit = evidence.get(i)
            measurements.append(dict(
                key, track=track, x=point.pt[0], y=point.pt[1], size=point.size,
                angle=point.angle, raw=raw, distance=hit.distance if hit else None,
                source_frame=hit.source_frame if hit else None,
                confidence=hit.confidence if hit else None
            ))
        with self.engine.begin() as conn:
            conn.execute(text("""
                INSERT INTO observations (run_id, frame, seconds, source)
                VALUES (:run, :frame, :seconds, :source)
            """), dict(key, seconds=frame.timestamp, source=str(frame.path.resolve())))
            if new:
                conn.execute(text("""
                    INSERT INTO landmarks (run_id, track, first_frame, descriptor)
                    VALUES (:run, :track, :frame, CAST(:bits AS bit(256)))
                """), new)
            if measurements:
                conn.execute(text("""
                    INSERT INTO feature_observations
                        (run_id, frame, track, x, y, size, angle, descriptor, match_distance,
                         source_frame, confidence)
                    VALUES (:run, :frame, :track, :x, :y, :size, :angle, :raw, :distance,
                            :source_frame, :confidence)
                """), measurements)
                conn.execute(text("SELECT index_landmark_views(:run, :frame)"), key)
            if place is not None:
                conn.execute(text("""
                    INSERT INTO place_hypotheses
                        (run_id, frame, reference_run, status, candidates)
                    VALUES (:run, :frame, :reference, :status, CAST(:candidates AS jsonb))
                """), dict(key, reference=self.reference_run, status=place["status"],
                           candidates=json.dumps(place["candidates"])))
            if links:
                conn.execute(text("""
                    INSERT INTO landmark_links
                        (run_id, frame, track, reference_run, reference_frame,
                         reference_track, distance, ambiguous)
                    VALUES (:run, :frame, :track, :reference_run, :reference_frame,
                            :reference_track, :distance, :ambiguous)
                """), [dict(key, **link) for link in links])
        return place


def covisible(engine, run_id, track, limit=20):
    """Rank neighbors by how many sampled frames contain both track IDs."""
    with engine.connect() as conn:
        return conn.execute(text("""
            SELECT neighbor.track, count(*) AS shared_frames
            FROM feature_observations AS anchor
            JOIN feature_observations AS neighbor USING (run_id, frame)
            WHERE anchor.run_id = :run AND anchor.track = :track
              AND neighbor.track <> anchor.track
            GROUP BY neighbor.track
            ORDER BY shared_frames DESC, neighbor.track
            LIMIT :limit
        """), dict(run=run_id, track=track, limit=limit)).all()
