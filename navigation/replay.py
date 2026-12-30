"""Replay saved visual hypotheses against a fixed, previously built map."""
import argparse
import json
from contextlib import closing
from itertools import chain
from uuid import UUID

from sqlalchemy import text

from graph.map_graph import load
from localization.relocalization import rank
from memory.persistence.database import database
from navigation import plan
from navigation.control import Simulator, follow
from navigation.exploration import explore


def replay(engine, graph, visit, start=0, target=None, max_wait=5):
    """Read hypotheses in frame order without using later frames for localization."""
    with engine.connect() as conn:
        rows = conn.execution_options(stream_results=True).execute(text("""
            SELECT frame, status, candidates FROM place_hypotheses
            WHERE reference_run = :map AND run_id = :visit AND frame >= :start
            ORDER BY frame
        """), dict(map=graph["map_id"], visit=visit, start=start-1)).mappings()

        with closing(rows):
            def observations():
                prior = None
                for row in rows:
                    if row["frame"] >= start:
                        yield row["frame"], rank(graph, row, prior, exclude_run=visit)
                    prior = row

            frames = observations()
            first = next(frames, None)
            if first is None or first[0] != start:
                raise ValueError("No saved hypothesis for this map, visit and starting frame")
            proposal = explore(graph, first[1]) if target is None else plan(graph, first[1], target)
            simulator = Simulator()
            result = follow(graph, proposal, chain([first], frames), simulator, max_wait)
    return dict(map_id=graph["map_id"], visit=str(visit), proposal=proposal,
                commands=simulator.commands, **result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("map_id", type=UUID)
    parser.add_argument("visit", type=UUID)
    parser.add_argument("--start", type=int, default=0, help="First sampled visit frame")
    parser.add_argument("--target", type=int, help="Explicit destination instead of exploration")
    parser.add_argument("--max-wait", type=int, default=5, help="Unchanged samples before stop")
    args = parser.parse_args()
    engine = database()
    try:
        result = replay(engine, load(engine, args.map_id), args.visit,
                        args.start, args.target, args.max_wait)
        print(json.dumps(result, indent=2))
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
