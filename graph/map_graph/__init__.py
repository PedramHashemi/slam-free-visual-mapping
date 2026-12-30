"""Materialize and inspect evidence for one reference traversal."""
import json

from sqlalchemy import text

from localization.place_recognition import index_places
from mapping.corridor_mapping import transitions
from mapping.intersection_detection import classify


def _write(conn, map_id, run_id, events):
    rows = [dict(map=map_id, run=run_id, a=a, b=b, kind=kind, frame=f,
                 details=json.dumps(details)) for a, b, kind, f, details in events]
    if rows:
        conn.execute(text("""
            INSERT INTO map_evidence (map_id, source, target, kind, evidence_run, frame, details)
            VALUES (:map, :a, :b, :kind, :run, :frame, CAST(:details AS jsonb))
            ON CONFLICT DO NOTHING
        """), rows)


def _overlaps(conn, map_id):
    # Count distinct shared track IDs, never the number of repeated observations.
    pairs = conn.execute(text("""
        WITH tracks AS (
            SELECT DISTINCT place, track FROM place_views
            JOIN feature_observations USING (run_id, frame) WHERE run_id = :map
        )
        SELECT a.place, b.place, count(*), (
            SELECT max(frame) FROM place_views WHERE run_id = :map AND place = a.place
        ) AS last_frame
        FROM tracks a JOIN tracks b USING (track)
        WHERE a.place < b.place GROUP BY a.place, b.place HAVING count(*) >= 8
    """), dict(map=map_id))
    for a, b, count, last_frame in pairs:
        yield a, b, "visual_overlap", b, dict(shared_tracks=count)
        yield b, a, "visual_overlap", b, dict(shared_tracks=count)
        if b > last_frame + 1:
            yield b, a, "revisit", b, dict(shared_tracks=count, previous_end=last_frame)


def build(engine, map_id, visit=None):
    index_places(engine, map_id)
    with engine.begin() as conn:
        if not conn.scalar(text("SELECT 1 FROM observations WHERE run_id = :map LIMIT 1"),
                           dict(map=map_id)):
            raise ValueError("Unknown reference recording")
        samples = conn.execute(text("""
            SELECT frame, place, NULL FROM place_views WHERE run_id = :map ORDER BY frame
        """), dict(map=map_id))
        _write(conn, map_id, map_id, transitions(samples))
        _write(conn, map_id, map_id, _overlaps(conn, map_id))
        if visit is not None:
            rows = conn.execute(text("""
                SELECT frame, status, candidates FROM place_hypotheses
                WHERE run_id = :visit AND reference_run = :map ORDER BY frame
            """), dict(visit=visit, map=map_id)).all()
            if not rows:
                raise ValueError("Visit has no hypotheses for this reference recording")
            samples = ((frame, c[0]["place"], c[0]["score"])
                       for frame, status, c in rows if status == "recognized")
            _write(conn, map_id, visit, transitions(samples))


def confirm(engine, map_id, run_id, frame, note):
    """Record an operator's independent confirmation for one observed direction."""
    if not note.strip():
        raise ValueError("Provide the basis for confirming traversal")
    with engine.begin() as conn:
        edge = conn.execute(text("""
            SELECT source, target FROM map_evidence WHERE map_id = :map
            AND kind = 'inferred_adjacency' AND evidence_run = :run AND frame = :frame
        """), dict(map=map_id, run=run_id, frame=frame)).one_or_none()
        if edge is None:
            raise ValueError("No inferred transition at this recording and arrival frame")
        _write(conn, map_id, run_id, [(edge.source, edge.target, "verified_traversal",
                                      frame, dict(note=note))])


def load(engine, map_id):
    with engine.connect() as conn:
        if not conn.scalar(text("SELECT 1 FROM observations WHERE run_id = :map LIMIT 1"),
                           dict(map=map_id)):
            raise ValueError("Unknown reference recording")
        places = conn.scalars(text("""
            SELECT DISTINCT place FROM place_views WHERE run_id = :map ORDER BY place
        """), dict(map=map_id)).all()
        events = [dict(row) for row in conn.execute(text("""
            SELECT source, target, kind, evidence_run::text AS run_id, frame, details
            FROM map_evidence WHERE map_id = :map
            ORDER BY evidence_run, frame, kind, source, target
        """), dict(map=map_id)).mappings()]
    return dict(map_id=str(map_id), nodes=list(classify(places, events)), evidence=events)
