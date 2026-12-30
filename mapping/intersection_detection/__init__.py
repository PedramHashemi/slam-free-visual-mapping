from collections import defaultdict


def classify(places, events):
    """Undirected degree describes observed branches only, never route permissions."""
    neighbors = defaultdict(set)
    turns = set()
    for event in events:
        a, b = event["source"], event["target"]
        if event["kind"] in ("inferred_adjacency", "verified_traversal"):
            neighbors[a].add(b)
            neighbors[b].add(a)
        elif event["kind"] == "turnaround":
            turns.add(a)
    for place in places:
        degree = len(neighbors[place])
        kind = "unknown"
        if degree >= 3:
            kind = "junction"
        elif degree == 2:
            kind = "corridor"
        elif degree == 1 and place in turns:
            kind = "dead_end"
        yield dict(place=place, candidate=kind, neighbors=sorted(neighbors[place]))
