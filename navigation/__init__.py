"""Offline route proposals. No robot commands are issued."""
from graph.path_search import route, validate


def plan(graph, location, target):
    validate(graph, target)
    if location["status"] != "recognized":
        return dict(status="location_uncertain", target=target, path=None)
    path = route(graph, location["place"], target)
    status = "no_verified_route" if path is None else "already_there" if len(path) == 1 else "planned"
    return dict(status=status, target=target, path=path)
