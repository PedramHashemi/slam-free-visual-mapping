import argparse
import json
from uuid import UUID

from graph.map_graph import build, confirm, load
from memory.persistence.database import database


def main():
    parser = argparse.ArgumentParser(description="Build or inspect a topological map")
    commands = parser.add_subparsers(dest="action", required=True)
    for name in ("build", "show", "confirm"):
        command = commands.add_parser(name)
        command.add_argument("map_id", type=UUID, help="Reference recording UUID")
        if name == "build":
            command.add_argument("--visit", type=UUID, help="Recognized query recording UUID")
        elif name == "confirm":
            command.add_argument("run_id", type=UUID, help="Evidence recording UUID")
            command.add_argument("frame", type=int, help="Arrival frame")
            command.add_argument("--note", required=True, help="Independent traversal evidence")
    args = parser.parse_args()
    engine = database()
    try:
        if args.action == "build":
            build(engine, args.map_id, args.visit)
        elif args.action == "confirm":
            confirm(engine, args.map_id, args.run_id, args.frame, args.note)
        print(json.dumps(load(engine, args.map_id), indent=2))
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
