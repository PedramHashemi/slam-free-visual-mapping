"""Metrics with explicit denominators and no credit for unobserved classes."""
from collections import Counter
from math import dist


def ratio(n, d):
    return round(n / d, 4) if d else None


def predictions(records):
    for record in records:
        place = record["place"]
        if place["status"] == "recognized":
            yield place["candidates"][0]["place"]
        else:
            yield place["status"]


def recognition(expected, actual):
    if not expected or len(expected) != len(actual):
        raise ValueError("Provide one expected label per sampled visit frame")
    known = sum(type(x) is int for x in expected)
    called = sum(type(x) is int for x in actual)
    correct = sum(type(x) is int and x == y for x, y in zip(expected, actual))
    return dict(frames=len(actual), known=known, recognized=called, correct_places=correct,
                false_recognitions=called - correct, precision=ratio(correct, called),
                recall=ratio(correct, known), unknown_rate=ratio(actual.count("unknown"), len(actual)),
                ambiguous_rate=ratio(actual.count("ambiguous"), len(actual)),
                exact_decisions=sum(x == y for x, y in zip(expected, actual)))


def tracking(records):
    counts = Counter(t["id"] for r in records for t in r["tracks"])
    return dict(tracks=len(counts), mean_observations=ratio(sum(counts.values()), len(counts)),
                longest=max(counts.values(), default=0),
                recovered=sum(r["recovered"] for r in records))


def translation_precision(records):
    # Synthetic reference pairs translate 3 px right. Only direct matches
    # within each pair have known motion, excluding wraparound pixels.
    total = correct = 0
    for first, second in zip(records[::3], records[1::3]):
        before = {t["id"]: t["xy"] for t in first["tracks"]}
        for track in second["tracks"]:
            if track["id"] in before:
                x, y = before[track["id"]]
                if x < 317:
                    total += 1
                    correct += dist((x + 3, y), track["xy"]) <= 3
    return dict(matches=total, correct=correct, precision=ratio(correct, total))


def edges(labels):
    return {(a, b) for a, b in zip(labels, labels[1:])
            if type(a) is int and type(b) is int and a != b}


def connectivity(labels, events):
    truth = edges(labels)
    observed = {(e["source"], e["target"]) for e in events if e["kind"] == "inferred_adjacency"}
    return dict(expected=len(truth), predicted=len(observed),
                precision=ratio(len(truth & observed), len(observed)),
                recall=ratio(len(truth & observed), len(truth)),
                missed=sorted(truth - observed), extra=sorted(observed - truth),
                loops=[e["details"]["path"] for e in events if e["kind"] == "loop"])
