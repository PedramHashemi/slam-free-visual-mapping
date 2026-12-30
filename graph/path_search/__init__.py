"""Bounded visual retrieval and directed, verified-only route search."""
from collections import defaultdict, deque

WEIGHTS = {"verified_traversal": 0.9, "inferred_adjacency": 0.65, "visual_overlap": 0.5}


def validate(graph, *places):
    known = {node["place"] for node in graph["nodes"]}
    for place in places:
        if place not in known:
            raise ValueError(f"Unknown place {place} in map {graph['map_id']}")


def related(graph, start, depth=2, exclude_run=None):
    """Expand one hop at a time, retaining the strongest path per place."""
    validate(graph, start)
    if depth < 0:
        raise ValueError("Depth must be nonnegative")
    edges = defaultdict(dict)
    for event in graph["evidence"]:
        kind = event["kind"]
        if kind not in WEIGHTS or (exclude_run is not None
                                    and event["run_id"] == str(exclude_run)):
            continue
        a, b = event["source"], event["target"]
        if WEIGHTS[kind] > WEIGHTS.get(edges[a].get(b), 0):
            edges[a][b] = kind

    best = {start: dict(place=start, score=1.0, path=[start], kinds=[])}
    frontier = [start]
    for _ in range(depth):
        upcoming = {}
        for source in sorted(frontier):
            prior = best[source]
            for target, kind in sorted(edges[source].items()):
                score = prior["score"] * WEIGHTS[kind]
                # A weaker path with no fewer hops cannot improve any continuation.
                seen = upcoming.get(target, best.get(target))
                if seen and seen["score"] >= score:
                    continue
                upcoming[target] = dict(place=target, score=score,
                                        path=prior["path"] + [target],
                                        kinds=prior["kinds"] + [kind])
        if not upcoming:
            break
        best.update(upcoming)
        frontier = upcoming.keys()
    return sorted(best.values(), key=lambda row: (-row["score"], row["place"]))


def route(graph, start, target):
    """Return a minimum-hop directed route, or None if no verified path exists."""
    return nearest_route(graph, start, {target})


def nearest_route(graph, start, targets):
    """Find the nearest requested destination in one verified-edge BFS."""
    validate(graph, start, *targets)
    edges = defaultdict(set)
    for event in graph["evidence"]:
        if event["kind"] == "verified_traversal":
            edges[event["source"]].add(event["target"])
    parents = {start: None}
    queue = deque([start])
    while queue:
        node = queue.popleft()
        if node in targets:
            path = []
            while node is not None:
                path.append(node)
                node = parents[node]
            return path[::-1]
        for neighbor in sorted(edges[node]):
            if neighbor not in parents:
                parents[neighbor] = node
                queue.append(neighbor)
    return None
