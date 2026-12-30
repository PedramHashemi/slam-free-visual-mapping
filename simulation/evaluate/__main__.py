"""Benchmark a synthetic sequence or labeled image folders via the actual pipeline."""
import argparse
import json
from pathlib import Path
import resource
import sys
from time import perf_counter

import cv2

from graph.map_graph import build, load
from graph.path_search import route
from memory.landmarks.repository import Recording
from memory.observations import read_sequence
from memory.persistence.database import database
from simulation.evaluate.metrics import (connectivity, edges, predictions, ratio,
                                         recognition, tracking, translation_precision)
from simulation.evaluate.scenarios import generate
from vision.__main__ import run
from vision.feature_detection import OrbExtractor


def process(engine, folder, output, fps, limit, reference=None):
    recording = Recording(engine, reference)
    start = perf_counter()
    run(read_sequence(folder, fps), output, OrbExtractor(limit), recording=recording)
    elapsed = perf_counter() - start
    with (output / "frames.jsonl").open() as stream:
        rows = [json.loads(line) for line in stream]
    stats = dict(run_id=str(recording.run_id), frames=len(rows), tracking=tracking(rows),
                 mean_ms_per_frame=round(1000 * elapsed / len(rows), 2))
    return recording.run_id, rows, stats


def validate(labels):
    if not isinstance(labels, list) or not labels:
        raise ValueError("Expected a nonempty JSON array of labels")
    for value in labels:
        if not ((type(value) is int and value >= 0) or value in ("unknown", "ambiguous")):
            raise ValueError(f"Invalid place label {value!r}")


def evaluate(engine, output, fps, limit, recorded=None):
    if recorded:
        reference, visit, labels = recorded
        expected = json.loads(labels.read_text())
        validate(expected)
        cases = {"recorded": expected}
        if sum(1 for _ in read_sequence(visit, fps)) != len(expected):
            raise ValueError("Label count differs from the number of sampled frames")
    if limit <= 0:
        raise ValueError("Feature limit must be positive")
    output.mkdir(parents=True, exist_ok=False)
    if not recorded:
        cases = generate(output / "inputs")
        reference = output / "inputs" / "reference"
    report = dict(source="recorded" if recorded else "synthetic", fps=fps, features=limit,
                  opencv=cv2.__version__, cases={})
    ref, rows, report["reference"] = process(engine, reference, output / "reference", fps, limit)
    if not recorded:
        report["reference"]["translation"] = translation_precision(rows)
    del rows
    expected_all, actual_all = [], []
    for name, labels in cases.items():
        folder = visit if recorded else output / "inputs" / name
        run_id, rows, stats = process(engine, folder, output / name, fps, limit, ref)
        actual = list(predictions(rows))
        build(engine, ref, run_id)
        graph = load(engine, ref)
        events = [e for e in graph["evidence"] if e["run_id"] == str(run_id)]
        stats.update(expected=labels, actual=actual, recognition=recognition(labels, actual),
                     graph=connectivity(labels, events))
        report["cases"][name] = stats
        expected_all.extend(labels)
        actual_all.extend(actual)
        print(name, actual, flush=True)
    report["summary"] = recognition(expected_all, actual_all)
    report["reference_places"] = [node["place"] for node in graph["nodes"]]
    if not recorded:
        report["missing_reference_anchors"] = sorted(set(range(0, 24, 3)) - set(report["reference_places"]))
        report["planner"] = planner_checks(graph, cases["loop"], report["cases"]["loop"]["run_id"])
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report["peak_process_mib"] = round(peak / (1024**2 if sys.platform == "darwin" else 1024), 2)
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def planner_checks(graph, loop, visit):
    """Test planning against synthetic direction labels without writing confirmations."""
    truth = edges(loop)
    ids = {n["place"] for n in graph["nodes"]}
    observed = {(e["source"], e["target"]) for e in graph["evidence"]
                if e["kind"] == "inferred_adjacency" and e["run_id"] == visit}
    simulated = dict(graph, evidence=[dict(source=a, target=b, kind="verified_traversal")
                                       for a, b in truth & observed])
    passed = 0
    for i, start in enumerate(loop[:-1]):
        target = loop[(i + 2) % (len(loop) - 1)]
        if {start, target} <= ids:
            path = route(simulated, start, target)
            if path and edges(path) <= truth:
                passed += 1
    return dict(passed=passed, attempts=len(loop)-1, success_rate=ratio(passed, len(loop)-1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--features", type=int, default=180)
    parser.add_argument("--recorded", nargs=3, type=Path, metavar=("REFERENCE", "VISIT", "LABELS"))
    parser.add_argument("--source-fps", type=float)
    args = parser.parse_args()
    if bool(args.recorded) != (args.source_fps is not None):
        parser.error("--recorded and --source-fps must be supplied together")
    try:
        report = evaluate(database(), args.output, args.source_fps if args.recorded else 3,
                          args.features, args.recorded)
        print(json.dumps(report["summary"], indent=2))
    except (ValueError, OSError, cv2.error) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
