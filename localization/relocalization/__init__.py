"""Rank saved multi-view hypotheses using the preceding observation."""
from sqlalchemy import text

from graph.path_search import related, validate


def rank(graph, current, previous=None, depth=2, exclude_run=None):
    if depth < 0:
        raise ValueError("Depth must be nonnegative")
    support = {}
    if previous and previous["status"] != "unknown":
        for prior in previous["candidates"]:
            for hit in related(graph, prior["place"], depth, exclude_run):
                value = prior["score"] * hit["score"]
                place = hit["place"]
                if place not in support or value > support[place]["score"]:
                    support[place] = dict(hit, score=value)

    ranked = []
    for candidate in current["candidates"]:
        place = candidate["place"]
        validate(graph, place)
        context = support.get(place)
        score = candidate["score"]
        if support:
            score = 0.8 * score + 0.2 * (context["score"] if context else 0)
        ranked.append(dict(candidate, context=context, rank_score=round(score, 6)))
    ranked.sort(key=lambda c: (-c["rank_score"], c["place"]))

    # Context can challenge a recognition but cannot turn uncertainty into a fix.
    status = current["status"]
    if status == "recognized":
        if not ranked:
            status = "unknown"
        elif (ranked[0]["place"] != current["candidates"][0]["place"]
              or (len(ranked) > 1 and ranked[1]["rank_score"] >= .8 * ranked[0]["rank_score"])):
            status = "ambiguous"
    return dict(status=status, place=ranked[0]["place"] if status == "recognized" else None,
                candidates=ranked)


def locate(engine, graph, visit, frame, depth=2):
    with engine.connect() as conn:
        rows = conn.execute(text("""
            SELECT frame, status, candidates FROM place_hypotheses
            WHERE reference_run = :map AND run_id = :visit AND frame BETWEEN :prior AND :frame
        """), dict(map=graph["map_id"], visit=visit, prior=frame-1, frame=frame))
        observations = {row.frame: row._mapping for row in rows}
    if frame not in observations:
        raise ValueError("No saved hypothesis for this map, visit and frame")
    return rank(graph, observations[frame], observations.get(frame-1), depth, visit)
