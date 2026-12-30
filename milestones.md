# Visual mapping milestones

Run these examples in order from the repository root in one shell. Each
generator and pipeline invocation needs a fresh output directory. For another
walkthrough, change the output paths throughout or use a fresh checkout.
The examples use synthetic textures. They test software behavior without
establishing physical layout, distance, safety or robot navigation accuracy.

## Setup

Python 3.12 was used for validation. Docker with Compose is needed for
milestones 2–7. The local credentials in Compose are for development only.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## 1. Offline visual tracking

**What works.** Read lexicographically ordered JPEG or PNG frames, derive
timestamps from constant source FPS, sample at 3 FPS by default and select
up to 1,000 grid-distributed ORB features. Mutual Hamming ratio matching and
RANSAC reject inconsistent correspondences. Track IDs and ages, counts of
starts and losses, and match diagnostics are exported.

**Run and test**

```sh
python -m simulation runs/scroll
python -m vision runs/scroll runs/scroll-log --source-fps 10
python -m unittest -v tests.test_pipeline
```

Expect seven records in `runs/scroll-log/frames.jsonl` and six JPEG previews.
Use `--sample-fps` and `--features` to change the defaults. Tests cover sampling,
bad input, outliers, translation and occlusion. The similarity transform may
fail under strong perspective changes or parallax.

## 2. Persistent landmarks and re-identification

**What works.** Track identities can survive occlusion. Recovery checks recent
frames in memory and older views in PostgreSQL when using `--persist`.
Measurements preserve keypoints, descriptors, track history, source frames,
Hamming distances and heuristic confidence. Each frame commits atomically.
A pgvector HNSW index covers up to three distinct descriptors per landmark.
Search deduplicates results by track. Co-visibility counts shared frames.
Cross-recording links retain separate IDs and conflicting hypotheses.
Migrations 001–003 provide storage and backfill existing measurements.

**Run and test.** Apply all migrations, including later milestones. Generate a
reference sequence with five textures and a second visit in a different order.
The commands capture the printed recording ID from the log for later use.

```sh
docker compose up -d --wait db
alembic upgrade head
python -m simulation.walk runs/walk
python -m vision runs/walk/reference runs/walk/ref-log --source-fps 3 --features 120 --persist
REF=$(python -c 'import json; print(json.loads(open("runs/walk/ref-log/frames.jsonl").readline())["run_id"])')
python -m memory.retrieval "$REF" 0 0 --limit 3
MAPPING_TEST_DB=1 python -m unittest -v tests.test_tracking tests.test_memory
```

Expect a zero-distance match for the saved descriptor. `--max-gap` defaults
to three missed samples for in-memory recovery. A value of zero disables
that window only. Tests exercise disappearance, long gaps, ambiguity,
descriptor diversity, scrambled geometry, rollback and database reload.
The database stores source paths. Keep original images available separately.
Approximate retrieval can miss valid matches.

## 3. Multi-view place recognition

**What works.** The reference traversal is segmented by track overlap with
each group's first frame. A place ID combines the reference UUID and starting
frame. Verified landmark links seed retrieval of co-visible views. Geometric
verification ranks competing places, retaining their scores, views, inlier
counts and persistent matches. Migration 004 stores membership in `place_views`
and per-frame decisions in `place_hypotheses`.

**Run and test**

```sh
python -m vision runs/walk/visit runs/walk/visit-log --source-fps 3 --features 120 --persist --reference-run "$REF"
VISIT=$(python -c 'import json; print(json.loads(open("runs/walk/visit-log/frames.jsonl").readline())["run_id"])')
python - <<'PY'
import json
with open("runs/walk/visit-log/frames.jsonl") as stream:
    for row in map(json.loads, stream):
        result = row["place"]
        print(result["status"], [c["place"] for c in result["candidates"]])
PY
MAPPING_TEST_DB=1 python -m unittest -v tests.test_places tests.test_memory
```

Expect seven recognized frames with leading IDs `0 → 2 → 4 → 2 → 7 → 10 → 0`.
Insufficient evidence produces `unknown`. Close competitors or shortlist
overflow produce `ambiguous`. Tests include duplicate frames, unrelated
images, disconnected identical visits and reloading saved decisions.
Scores are uncalibrated. A recognized place can still be wrong.

## 4. Persistent topological graph

**What works.** Migration 005 adds directed evidence in `map_evidence`.
The reference UUID identifies the map. Nodes use the existing place IDs.
Each evidence record identifies its source, target, type, recording and
frame. Rebuilding with the same observations preserves existing evidence.
Add other visits by running `build` with their UUIDs against the same reference.

**Run and test**

```sh
python -m graph.map_graph build "$REF" --visit "$VISIT" > runs/walk/map.json
python -m graph.map_graph show "$REF" > runs/walk/reloaded.json
diff runs/walk/map.json runs/walk/reloaded.json
MAPPING_TEST_DB=1 python -m unittest -v tests.test_graph tests.test_memory
```

Expect an empty diff. Inspect the JSON for five nodes and their evidence.
The synthetic visit has a turnaround at 4 and a candidate loop
`0 → 2 → 7 → 10 → 0` after removing the excursion to 4.

| Candidate | Demo IDs | Evidence |
| --- | --- | --- |
| Corridor | 0, 7, 10 | Two distinct observed neighbors |
| Junction | 2 | At least three distinct neighbors |
| Dead end | 4 | One neighbor and an observed turnaround |
| Unknown | None in this walk | Insufficient branch evidence |

These labels describe observed graph structure. A voluntary U-turn can look
like a dead end. A recording endpoint alone stays unknown. The reference
alone can be built with `python -m graph.map_graph build "$REF"`. Separated
places with at least eight shared tracks receive a revisit hypothesis.
No place IDs are merged. Unknown or ambiguous query frames break the path.
Repeated visits, turnarounds and loops are evidence events, never permissions
to traverse an edge.

**Traversal evidence.** Visual overlap is symmetric and contributes no
branches. Consecutive place changes imply directed adjacency only. The graph
stores both endpoint scores for query transitions. Reference transitions have
null scores. An operator can record an independently confirmed traversal by
giving the evidence run and arrival frame of an existing transition. This
example is optional and applies only to the synthetic fixture.

```sh
python -m graph.map_graph confirm "$REF" "$VISIT" 2 --note "Synthetic fixture only, B to C"
```

This adds a single directed verification from 2 to 4. The reverse direction
remains unverified. Only record a real confirmation when independent evidence
exists. The tool records the operator's assertion and cannot verify safety.
Tests check gaps, false loops from backtracking, overlap without adjacency,
idempotent builds, reload and one-way confirmation.

## 5. Graph retrieval, localization and route planning

**What works.** The navigation CLI reads the saved map and visit hypotheses
from milestones 3–4. It needs no additional migration. Results are printed
as JSON and do not change the stored recognition decisions.

- `related` searches outward from a place to a maximum depth (default 2).
  It includes the starting place and keeps the strongest path per destination.
  Each step multiplies the score by 0.9 for verified traversal, 0.65 for
  inferred adjacency or 0.5 for visual overlap. Paths include the edge types
  that explain each ranking. These are retrieval hints only.
- `locate` ranks the current frame's visual candidates using bounded search
  from the preceding frame's candidates. It excludes edges from the query
  recording itself. With context, scores combine 80% current visual evidence
  and 20% strongest prior support. Missing or unknown prior frames reset
  context. The weights are heuristics. A changed winner or runner-up within
  80% of the leading score triggers ambiguity. Context alone cannot confirm
  an unknown or ambiguous location.
- `route` accepts a known starting place. Breadth-first search finds a
  minimum-hop route along verified directed traversals, with deterministic
  ties by place ID. The planner never infers a reverse edge. The optional
  `--target` on `locate` uses the recognized starting place automatically.

**Run.** Continue with the synthetic walkthrough in the same shell. If you
reopened the shell, activate the environment and restore the IDs first.

```sh
source .venv/bin/activate
docker compose up -d --wait db
REF=$(python -c 'import json; print(json.loads(open("runs/walk/ref-log/frames.jsonl").readline())["run_id"])')
VISIT=$(python -c 'import json; print(json.loads(open("runs/walk/visit-log/frames.jsonl").readline())["run_id"])')
python -m navigation related "$REF" 0 --depth 2
python -m navigation locate "$REF" "$VISIT" 1 --target 4
python -m navigation route "$REF" 0 4
```

Expect places 0, 2, 4 and 7 in the search results. Visit frame 1 localizes
to 2. On a fresh map, both route requests return `no_verified_route`.
If you ran the optional milestone 4 confirmation, the first route is already
available from 2 to 4.

**Optional synthetic demonstration.** These commands persist two operator
assertions. Use only the synthetic IDs from the walkthrough. Running the
same confirmation twice leaves the existing record intact.

```sh
python -m graph.map_graph confirm "$REF" "$VISIT" 1 --note "Synthetic fixture only, A to B"
python -m graph.map_graph confirm "$REF" "$VISIT" 2 --note "Synthetic fixture only, B to C"
python -m navigation locate "$REF" "$VISIT" 0 --target 4
python -m navigation route "$REF" 4 0
```

The forward result is `planned` with path `[0, 2, 4]`. The reverse result
remains `no_verified_route`. A target equal to the start yields
`already_there`. An uncertain starting observation yields `location_uncertain`
and a null path. An invalid place or frame produces a CLI error.

**Test**

```sh
python -m unittest -v tests.test_navigation
MAPPING_TEST_DB=1 python -m unittest -v tests.test_memory.MemoryTests.test_walk_graph_reload_and_directed_confirmation
```

Tests cover cycles, hop limits, stronger alternative paths, conflicting
location evidence, one-way confirmations, unavailable routes and reload.
The integration test uses its own synthetic recordings. Planning is offline,
uses place IDs and optimizes hop count. It does not evaluate current obstacles,
metric distances or semantic object locations, or issue robot commands.

## 6. Offline evaluation

**Status.** The synthetic suite and labeled image folder runner are implemented.
The folder interface was tested with synthetic images. Real-world validation
awaits the recordings and annotations listed in [todo.md](todo.md).

**Run and test** from the repository root with the virtual environment active.
These runs persist reference and visit recordings in the development database.
Use a fresh output directory for each invocation.

```sh
docker compose up -d --wait db
alembic upgrade head
python -m simulation.evaluate runs/eval6-180
python -m simulation.evaluate runs/eval6-500 --features 500
python -m unittest -v tests.test_evaluation
MAPPING_TEST_DB=1 python -m unittest -v tests.test_memory.MemoryTests.test_labeled_folder_evaluation
```

Each output directory contains generated inputs, per-recording JSONL logs and
JPEG previews, and a `report.json` with run IDs, labels, predictions, graph
errors, track statistics, processing times and peak Python process memory.
The benchmark uses 180 features by default. The regular vision CLI still
defaults to 1,000. The generator uses seed 606 and 320 × 240 grayscale images.
The eight reference anchors have two views each, separated from the next
pair by a blank frame. The second view shifts three pixels to the right.

### Observed synthetic results

Both budgets produced the same place decisions on 26 query frames. These
are scripted image tests with perspective wall textures. Reverse traversal
reverses the order of views while preserving camera orientation. Full 3D
motion, physical obstacles and real camera noise remain untested.

| Scenario | Expected | Observed |
| --- | --- | --- |
| Loop | 0 → 3 → 6 → 9 → 0 | All five correct, loop detected |
| Reverse | 9 → 6 → 3 → 0 | All four correct |
| Identical corridors | Two ambiguous views | Both ambiguous |
| Repeated wallpaper with different panels | 18 and 21 | Both correct |
| Low texture | Two unknown views | Both unknown |
| Illumination changes | Three views of 0 | All three correct |
| Moving foreground patch | Three views of 3 | All three unknown |
| Partial and full occlusion | 6, 6, unknown, 6 | All four decisions correct |
| Unseen corridor | Unknown | Unknown |

Precision was 17/17 and recall was 17/20. Seven queries were unknown and
two ambiguous. Overall, 23/26 decisions matched their labels. The moving
patch left too few verified correspondences for a place hypothesis at both
budgets. No reference anchor was missing. Missing anchors can indicate
segmentation problems and are not by themselves proof of a false merge.

| Local measurement | 180 features | 500 features |
| --- | ---: | ---: |
| Correct reference matches within 3 px | 857/857 | 2,542/2,542 |
| Mean reference observations per track | 1.658 | 1.704 |
| Mean query processing time per frame | 138 ms | 406 ms |
| Peak Python process memory | 92.59 MiB | 95.23 MiB |
| Synthetic two-hop route checks | 4/4 | 4/4 |

Timing covers image reads, tracking, recognition, database writes and diagnostics
inside the pipeline. It excludes graph building and report generation. Peak
resident memory excludes the database. These are individual local runs with
OpenCV 5.1.0, different database sizes and some concurrent test activity.
They do not establish throughput guarantees.

**Metric definitions.** Precision divides correct place IDs by all predicted
IDs. Recall divides correct IDs by all known-place labels. Exact decisions
also count correct abstentions. Undefined ratios are JSON null. Graph metrics
compare distinct directed visit transitions against adjacent known labels,
skipping repeats and breaking paths at unknown or ambiguous frames. All four
loop edges and three reverse edges matched. Planner checks use only the
intersection of observed loop edges and synthetic ground truth in memory.
They never mark database edges as verified. Match precision uses the known
reference translation. False recognitions are counted separately from place
merges. The system keeps disconnected place IDs separate.

### Labeled recording interface

Prepare two folders of lexicographically ordered JPEG or PNG frames at the
same constant source FPS. The runner samples each at 3 FPS, starting at time
zero. Provide one JSON array entry per sampled visit frame. Use a zero-based
reference place start frame for a known view, `"unknown"` for no identifiable
place, or `"ambiguous"` for indistinguishable places. Review the reference
segmentation and annotate independently of the visit predictions. This
example assumes prepared 30 FPS folders and four sampled visit frames.

```json
[0, 3, "unknown", "ambiguous"]
```

```sh
python -m simulation.evaluate runs/field-eval --source-fps 30 --recorded \
  /path/to/reference /path/to/visit /path/to/labels.json
```

Replace the example paths and rate. A mismatched label count is rejected.
No known translation or verified route is assumed for recorded input. The
runner omits those synthetic-only checks. Video decoding and variable-rate
resampling require preparation before this step.

## 7. Visual exploration and simulated control

**What works.** Replay saved visual hypotheses against an existing map.
The default mode proposes an inspection point. An explicit target instead
requests a route. The JSON result includes the proposal, waypoint and stop
commands, a frame-by-frame trace and a final status. No migration is needed.

- `navigation.exploration` counts sightings and confirmations separately for
  each direction. A branch is explored when that direction has an operator
  confirmation. Visual overlap alone never creates a branch. Coverage is
  derived from stored evidence, so it survives restarts.
- A breadth-first search over verified directions selects a nearest reachable
  source of an unverified outgoing branch. The search visits neighbors in
  numeric order. At the selected source the lowest pending target ID is
  offered for inspection. The simulator stops at the source. It never issues
  a waypoint across the pending edge.
- `navigation.control.Controller` defines `waypoint(source, target)` and
  `stop(reason)`. The supplied simulator only records commands. The follower
  checks every hop before issuing the first waypoint. Each recognized next
  place advances one hop. Repeated frames at the same place do not resend
  commands. `waypoint_index` records the last accepted path index.
- Replay stops on arrival, required inspection, uncertain location, a skipped
  or repeated frame number, an unexpected place, exhausted observations or
  five unchanged samples by default. Change the sample threshold with
  `--max-wait`. An exception during following requests a stop and propagates.
  Start a new replay to resume. No replay writes confirmations.

**Run.** Use the synthetic reference and visit from milestones 2–4.
If needed, restore the IDs from the existing log folders.

```sh
source .venv/bin/activate
docker compose up -d --wait db
REF=$(python -c 'import json; print(json.loads(open("runs/walk/ref-log/frames.jsonl").readline())["run_id"])')
VISIT=$(python -c 'import json; print(json.loads(open("runs/walk/visit-log/frames.jsonl").readline())["run_id"])')
python -m navigation.replay "$REF" "$VISIT"
python -m navigation.replay "$REF" "$VISIT" --target 4
python -m navigation.replay "$REF" "$VISIT" --start 2 --target 0
```

With no confirmed traversals, the first command stops at 0 to inspect the
candidate branch to 2. The target commands return `no_verified_route`.
After the two optional **synthetic-only** confirmations in milestone 5,
rerun the same commands. The integration test checks the following results.

| Request | Expected commands | Final status |
| --- | --- | --- |
| Explore from frame 0 | 0 → 2, stop to inspect 2 → 7 | `inspection_required` |
| Target 4 from frame 0 | 0 → 2, 2 → 4, stop | `arrived` |
| Target 0 from frame 2 | Stop at 4 | `no_verified_route` |

**Test**

```sh
python -m unittest -v tests.test_exploration tests.test_navigation
MAPPING_TEST_DB=1 python -m unittest -v tests.test_memory.MemoryTests.test_walk_graph_reload_and_directed_confirmation
```

The tests also cover unreachable branches, reverse directions, duplicate
sightings, interrupted input, stalled progress and rejection of a route with
an unverified later hop. Database replay leaves the map unchanged.

**Limits.** The map is a fixed snapshot and can include evidence from the
whole visit. The observations come from a prerecorded sequence independent
of the commands. Arrival means the saved observations matched the plan.
The explorer cannot detect unseen openings or certify that exploration is
complete. There is no live camera feedback, obstacle detection, motor driver
or physical emergency stop. Real-world validation remains pending in
[todo.md](todo.md).

## Full validation

Use a migrated development database. Integration tests create their own
recordings and clean them up. The walkthrough recordings remain available.

```sh
MAPPING_TEST_DB=1 python -m unittest -v
docker compose stop db
```

At milestone 7, all 40 tests passed locally with PostgreSQL enabled. The
walkthrough produced five nodes and identical JSON after reload. Running
`python -m unittest -v` without the environment flag skips database tests.
Real-world recordings and physical navigation remain unvalidated.
