import argparse
import json
from uuid import UUID

from graph.map_graph import load
from graph.path_search import related
from localization.relocalization import locate
from memory.persistence.database import database
from navigation import plan


def main():
    parser = argparse.ArgumentParser(description="Inspect a saved graph and plan verified routes")
    commands = parser.add_subparsers(dest="action", required=True)
    for name in ("related", "route", "locate"):
        cmd = commands.add_parser(name)
        cmd.add_argument("map_id", type=UUID)
        if name == "locate":
            cmd.add_argument("visit", type=UUID)
            cmd.add_argument("frame", type=int)
            cmd.add_argument("--target", type=int)
        else:
            cmd.add_argument("start", type=int)
        if name == "route":
            cmd.add_argument("target", type=int)
        else:
            cmd.add_argument("--depth", type=int, default=2)
    args = parser.parse_args()
    engine = database()
    try:
        graph = load(engine, args.map_id)
        if args.action == "related":
            result = related(graph, args.start, args.depth)
        elif args.action == "route":
            result = plan(graph, dict(status="recognized", place=args.start), args.target)
        else:
            result = locate(engine, graph, args.visit, args.frame, args.depth)
            if args.target is not None:
                result["route"] = plan(graph, result, args.target)
        print(json.dumps(result, indent=2))
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
