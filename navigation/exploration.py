"""Plan an inspection from a recognized location on a saved map."""
from collections import defaultdict

from graph.path_search import nearest_route, validate


def branches(graph):
    """Collapse repeat sightings, keeping the two directions independent."""
    counts = defaultdict(lambda: [0, 0])
    for event in graph["evidence"]:
        kind = event["kind"]
        if kind in ("inferred_adjacency", "verified_traversal"):
            key = event["source"], event["target"]
            counts[key][1 if kind == "verified_traversal" else 0] += 1
    return [dict(source=a, target=b, sightings=seen, confirmations=verified,
                 state="explored" if verified else "unverified")
            for (a, b), (seen, verified) in sorted(counts.items())]


def explore(graph, location):
    inventory = branches(graph)
    result = dict(branches=inventory, path=None, inspect=None)
    if location["status"] != "recognized":
        return dict(result, status="location_uncertain")
    start = location["place"]
    validate(graph, start)
    pending = [branch for branch in inventory if not branch["confirmations"]]
    if not pending:
        return dict(result, status="no_pending_branches")
    # Stop at the source of the branch. Its target is an observation goal only.
    path = nearest_route(graph, start, {branch["source"] for branch in pending})
    if path is None:
        return dict(result, status="no_reachable_branch")
    choice = next(branch for branch in pending if branch["source"] == path[-1])
    return dict(result, status="inspection_planned", path=path, inspect=choice)
