"""Expand verified landmark seeds into multi-view place hypotheses."""
from collections import defaultdict
from itertools import combinations
from math import dist

from sqlalchemy import text

from mapping.location_nodes import segment
from memory.retrieval.history import load_view
from vision.image_matching import match_orb


def index_places(engine, run_id):
    with engine.begin() as conn:
        frames = conn.execute(text("""
            SELECT frame, array_agg(track) FROM feature_observations
            WHERE run_id = :run GROUP BY frame ORDER BY frame
        """), dict(run=run_id))
        membership = segment(frames)
        if membership:
            conn.execute(text("""
                INSERT INTO place_views (run_id, frame, place)
                VALUES (:run, :frame, :place) ON CONFLICT DO NOTHING
            """), [dict(run=run_id, frame=f, place=p) for f, p in membership.items()])


def decide(candidates, overflow=False):
    """A strong single view can challenge a match but cannot confirm it."""
    ranked = sorted(candidates, key=lambda c: (-c["score"], c["place"]))
    status = "unknown"
    if overflow or (len(ranked) > 1 and ranked[1]["score"] >= 0.8 * ranked[0]["score"]):
        status = "ambiguous"
    elif ranked and ranked[0]["persistent"] >= 8:
        status = "recognized"
    return dict(status=status, candidates=ranked)


def verify_place(conn, run_id, place, frames, features):
    support = defaultdict(list)
    views = []
    for frame in frames:
        rows, old = load_view(conn, run_id, frame)
        if not rows:
            continue
        _, matches = match_orb(old, features)
        pairs = {(m.trainIdx, rows[m.queryIdx].track): old.points[m.queryIdx].pt
                 for m in matches if m.distance <= 48}
        if len(pairs) < max(8, 0.08 * min(len(rows), len(features.points))):
            continue
        views.append(dict(frame=frame, inliers=len(pairs)))
        for pair, xy in pairs.items():
            support[pair].append(xy)
    if not views:
        return None
    # Count a query keypoint only once, even if it matches all reference views.
    distinct = {i for i, _ in support}
    # Duplicate frames alone cannot establish a second viewpoint.
    repeated = {i for (i, _), positions in support.items()
                if any(dist(a, b) >= 1.0 for a, b in combinations(positions, 2))}
    score = (len(distinct) + len(repeated)) / (2 * len(features.points))
    return dict(place=place, views=views, matched=len(distinct),
                persistent=len(repeated), score=round(score, 5))


def recognize(engine, run_id, features, links):
    seeds = sorted({link["reference_track"] for link in links})
    if len(seeds) < 8:
        return decide([])
    with engine.connect() as conn:
        # Expand through all observations of a seed, including views whose
        # descriptors were too similar to warrant a separate vector entry.
        groups = conn.execute(text("""
            WITH votes AS (
                SELECT place, frame, count(*) AS n
                FROM place_views JOIN feature_observations USING (run_id, frame)
                WHERE run_id = :run AND track = ANY(:tracks)
                GROUP BY place, frame HAVING count(*) >= 8
            )
            SELECT place, (array_agg(frame ORDER BY n DESC, frame))[1:4]
            FROM votes GROUP BY place ORDER BY max(n) DESC, place LIMIT 9
        """), dict(run=run_id, tracks=seeds)).all()
        candidates = []
        for place, frames in groups[:8]:
            result = verify_place(conn, run_id, place, frames, features)
            if result:
                candidates.append(result)
    return decide(candidates, overflow=len(groups) > 8)
