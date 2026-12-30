import argparse
import json
from pathlib import Path
from uuid import UUID

import cv2

from memory.observations import read_sequence
from tracking.persistent_landmarks import Tracker
from vision.feature_detection import OrbExtractor
from vision.image_matching import match_orb


def run(observations, output, extract, match=match_orb, *, recording=None, max_gap=3):
    output.mkdir(parents=True, exist_ok=False)
    tracker = Tracker(max_gap, match)
    previous = None
    with (output / "frames.jsonl").open("w") as log:
        for index, frame in enumerate(observations):
            features = extract(frame.image)
            candidates, matches = 0, []
            if previous is not None:
                candidates, matches = match(previous, features)
                preview = cv2.drawMatches(
                    last_image, previous.points, frame.image, features.points,
                    sorted(matches, key=lambda m: m.distance)[:80], None,
                    matchColor=(60, 230, 60), flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
                )
                path = output / f"{index:06d}.jpg"
                if not cv2.imwrite(str(path), preview):
                    raise OSError(f"Cannot write {path}")
            lost = len(tracker.active) - len(matches)
            tracks = tracker.update(features, matches, recording.archive if recording else None)
            record = dict(
                source=str(frame.path), seconds=frame.timestamp,
                features=len(tracks), candidates=candidates, inliers=len(matches),
                started=len(tracks) - len(tracker.evidence), lost=lost,
                recovered=tracker.recovered, ambiguous=len(tracker.ambiguous),
                longest_active=max((age for _, age in tracks), default=0),
                tracks=[dict(id=identity, age=age, xy=point.pt)
                        for (identity, age), point in zip(tracks, features.points)],
            )
            for i, evidence in tracker.evidence.items():
                record["tracks"][i].update(vars(evidence))
            for i, alternatives in tracker.ambiguous.items():
                record["tracks"][i]["alternatives"] = alternatives
            if recording is not None:
                links = recording.reference_links(features, tracks)
                place = recording.save(index, frame, features, tracks, tracker.evidence, links)
                if place is not None:
                    record["place"] = place
                record["reference_links"] = links
                record["archive_recovered"] = tracker.archived
                record["run_id"] = str(recording.run_id)
            print(json.dumps(record), file=log)
            previous, last_image = features, frame.image


def main():
    parser = argparse.ArgumentParser(description="Track features in a recorded sequence")
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path, help="New directory for diagnostics")
    parser.add_argument("--source-fps", required=True, type=float)
    parser.add_argument("--sample-fps", default=3, type=float)
    parser.add_argument("--features", default=1000, type=int)
    parser.add_argument("--max-gap", type=int, default=3,
                        help="Missed samples retained in RAM (0 disables RAM recovery)")
    parser.add_argument("--persist", action="store_true", help="Save tracks to PostgreSQL")
    parser.add_argument("--reference-run", type=UUID,
                        help="Recognize places and landmarks from this saved recording")
    args = parser.parse_args()
    if args.reference_run and not args.persist:
        parser.error("--reference-run requires --persist")
    recording = None
    if args.persist:
        from memory.landmarks.repository import Recording
        from memory.persistence.database import database

        try:
            recording = Recording(database(), args.reference_run)
        except ValueError as error:
            parser.error(str(error))
        print(f"Recording ID {recording.run_id}")
    try:
        run(read_sequence(args.folder, args.source_fps, args.sample_fps),
            args.output, OrbExtractor(args.features), recording=recording,
            max_gap=args.max_gap)
    except (ValueError, OSError, cv2.error) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
