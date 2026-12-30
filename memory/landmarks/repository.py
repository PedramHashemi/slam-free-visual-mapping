from uuid import uuid4

from sqlalchemy import text

from memory.vector_store.pgvector_store import orb_bits


class Recording:
    """One tracker session. Commit each observation and its tracks atomically."""

    def __init__(self, engine):
        self.engine = engine
        self.run_id = uuid4()

    def save(self, index, frame, features, tracks, matches):
        key = dict(run=self.run_id, frame=index)
        distances = {m.trainIdx: int(m.distance) for m in matches}
        new, measurements = [], []
        items = zip(tracks, features.points, features.descriptors, strict=True)
        for i, ((track, age), point, descriptor) in enumerate(items):
            raw = descriptor.tobytes()
            if age == 1:
                new.append(dict(key, track=track, bits=orb_bits(raw)))
            measurements.append(dict(
                key, track=track, x=point.pt[0], y=point.pt[1], size=point.size,
                angle=point.angle, raw=raw, distance=distances.get(i)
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
                        (run_id, frame, track, x, y, size, angle, descriptor, match_distance)
                    VALUES (:run, :frame, :track, :x, :y, :size, :angle, :raw, :distance)
                """), measurements)
