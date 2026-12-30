# SLAM-free visual mapping

Track visual landmarks in recorded images and recognize provisional places
against a saved traversal. The pipeline needs only images and their recording
rate. Build a persistent topological graph from saved observations and visits.

See [Milestones 1–7](milestones.md) for achievements, runnable examples,
expected outputs and tests, including the synthetic junction and loop walk.

## Visual memory architecture

Solid arrows show the working offline pipeline. Dashed arrows show planned
components and the optional FAISS index.

```mermaid
flowchart TD
    camera[Recorded camera frames] --> features[ORB feature extraction]
    features --> working[Working memory<br/>NumPy + OpenCV]
    working --> tracking[Feature tracking]
    working -->|--reference-run| recognition[Multi-view place recognition]
    tracking -->|--persist| memory[Visual memory API]
    recognition --> memory
    retrieval[Landmark search CLI] --> memory
    memory --> db[(PostgreSQL + pgvector<br/>Persistent visual memory)]
    memory -.-> faiss[(FAISS<br/>Optional search index)]
    db --> graphmap[Topological graph]
    graphmap --> planning[Verified route planning]
    graphmap --> localization[Graph-assisted localization]
    recognition --> localization
    localization --> planning
    graphmap --> exploration[Branch inspection planning]
    exploration --> replay[Offline waypoint replay]
    planning --> replay
    localization --> replay
```

PostgreSQL stores the full observation history. pgvector indexes up to three distinct
views per track for similarity search. If retrieval becomes a bottleneck, a FAISS
index could be rebuilt from the stored descriptors.

## Run from the repository root

Tested with Python 3.12. Use a fresh output directory for each run.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python -m simulation runs/demo
python -m vision runs/demo runs/result --source-fps 10
```

The demo scrolls a synthetic texture by two pixels per source frame.
For a recording, replace `runs/demo` with a folder of zero-padded JPEG or PNG
frames in lexicographic order and supply the actual constant frame rate.
Timestamps start at zero. Sampling takes the first available frame at or after
each requested time, without duplicates. Defaults are `--sample-fps 3` and
`--features 1000`. Keep diagnostic images outside the input folder.

## Pipeline and outputs

- `memory.observations.read_sequence` streams grayscale observations with paths
  and timestamps. Variable frame intervals and missing frames are unsupported.
- `vision.__main__.run` accepts an extractor returning `Features` and a matcher
  returning a candidate count and a list of one-to-one OpenCV DMatch inliers.
  Replace both together for other descriptor types. ORB favors coverage across
  an 8 by 6 grid. Mutual Hamming ratio matches undergo RANSAC verification
  with a similarity transform, a three-pixel threshold and a minimum consensus
  of eight matches and 40 percent of candidates.
- `frames.jsonl` contains one record per sampled frame. Candidates and inliers
  refer to the preceding frame pair. Tracks include run-local IDs, age in
  sampled frames and pixel coordinates. Started and lost count track changes.
  Age counts successful observations, excluding gaps. A recovered track
  keeps its ID. The lost count records disappearances from the previous frame.
- Numbered JPEGs show up to 80 verified matches in green, starting at
  `000001.jpg` for the first pair.

Parallax, perspective changes and low texture can break the motion model.
Repeated patterns and moving objects may produce false consensus. Tracks
provide no proof of place identity, metric position or traversability.
The tests cover synthetic inputs only.

## Recovering landmarks after occlusion

By default, the tracker can recover a feature after up to three missed sampled
frames in RAM. Set `--max-gap 0` to disable this in-memory recovery. Larger windows retain
more descriptors in memory and require more frame comparisons.

Consecutive matches take priority. For unmatched features, the tracker compares
the current view against each eligible historical view using the same mutual
descriptor checks and geometric verification. It considers dormant IDs within
48 Hamming bits. Conflicting assignments receive fresh IDs and their candidate
IDs appear in `alternatives` in the JSON log. Each frame reports `recovered`
and `ambiguous` separately. Ambiguous features also count as newly started.

Matched tracks include the supporting `source_frame`, Hamming `distance` and
a heuristic `confidence` score. The score rewards repeated observations and
penalizes descriptor differences and gaps. It is an uncalibrated ranking
signal. Identical scenes can still cause false associations.

Run `alembic upgrade head` before using persistence with an older database.
Migration 002 adds source frames and confidence to new measurements. Older
rows retain null values for these fields. The Python helper
`memory.landmarks.repository.covisible(engine, run_id, track)` returns other
tracks ranked by the number of shared frames.

## Persistent ORB memory

With Docker Desktop running and the environment activated, use the synthetic
input created above or substitute a real recording.

```sh
docker compose up -d --wait db
alembic upgrade head
MAPPING_TEST_DB=1 python -m unittest -v
python -m vision runs/demo runs/memory-demo --source-fps 10 --persist
```

Copy the printed recording UUID into RUN_ID below. Frame and track numbers
start at zero. This example queries the first feature of the synthetic demo.

```sh
python -m memory.retrieval RUN_ID 0 0 --limit 5
docker compose stop db
```

The named volume survives restarts. Compose uses a loopback-only development
database on port 55432 with public development credentials. For another
database set MAPPING_DATABASE_URL to a postgresql+psycopg:// URL before
migration and use. It needs pgvector 0.8+ and permission to enable the vector
extension. Run the opt-in integration test on a development database only.
It inserts and removes its own recording.

Without --persist the pipeline runs without a database. With persistence,
each frame commits independently. A failed frame rolls back while earlier
frames remain. Each invocation starts a new UUID. Identify a landmark by
(run_id, track) and a measurement by (run_id, frame, track). Source images
stay on disk. The database records absolute source paths and elapsed seconds,
keypoint positions, sizes, angles, packed ORB descriptors and Hamming distances
for accepted matches. The first measurement has no match distance.

### Long-term recovery and reference recordings

Migration 003 backfills existing frames in chronological order. Each track
keeps its first indexed view and up to two additional descriptors at least
16 Hamming bits from every previously selected view. The complete measurement
history remains available. The search CLI ranks unique tracks by their closest
retrieved descriptor. A query may return its own track.

With `--persist`, the tracker also searches older frames of the current
recording for unresolved features beyond the RAM window. A unique verified
match to a dormant track restores its ID and observation count. In the JSON
log, `archive_recovered` is the subset of `recovered` found this way.
Without persistence, recovery ends at the RAM window.

To compare a new session with a saved one, start the database and replace
`RUN_ID` with the UUID printed by the earlier run. For example, replay the
synthetic input into a fresh output directory.

```sh
docker compose up -d --wait db
python -m vision runs/demo runs/revisit --source-fps 10 --persist --reference-run RUN_ID
```

The new recording keeps independent track IDs. Each frame's `reference_links`
in the JSON log and the database table `landmark_links` record the supporting
reference frame, track, Hamming distance and ambiguity flag. Multiple valid
assignments for either endpoint in a frame are marked ambiguous. No link
merges recordings or establishes that two places are identical.

Both searches probe up to 64 current descriptors. Each probe votes for frames
among its 12 nearest indexed views within 48 bits. Up to six frames with at
least three distinct votes undergo full mutual ORB matching and RANSAC.
Approximate search, limited viewpoint coverage and the motion model can miss
a revisit. Repeated layouts may still produce convincing false matches.

## Multi-view place recognition

Run `alembic upgrade head` to install migration 004. The `--reference-run`
command above also evaluates each sampled query frame against the selected
recording. Inspect `place` in the output directory's `frames.jsonl` or read
`place_hypotheses` in PostgreSQL. To summarize a replay, run

```sh
python - <<'PY'
import json
with open("runs/revisit/frames.jsonl") as stream:
    for row in map(json.loads, stream):
        result = row["place"]
        print(row["seconds"], result["status"], result["candidates"])
PY
```

A provisional place is identified by the reference UUID and its starting
frame number. When a recording is selected as a reference, `place_views`
groups consecutive frames sharing at least eight tracks and 25% of the
smaller feature set with the group's first frame. Gaps split groups. These
boundaries describe visual continuity and may split a single physical space.

Verified reference links seed a search through co-visible tracks. The recognizer
checks up to four frames per candidate with mutual ORB matching and RANSAC.
Each accepted view needs eight inliers covering at least 8% of the smaller
feature set. Each candidate records supporting frames, inliers, distinct
matched query features and persistent correspondences. A persistent match
requires the same query feature and reference track in two views with at
least one pixel of reference displacement. This guards against duplicate
images. Pixel displacement alone cannot establish camera motion.

The score averages the matched and persistent fractions of query features.
It ranks candidates and is not a calibrated probability.

- **recognized** requires at least eight persistent matches for the leading
  candidate and a clear lead. The first candidate is the selected hypothesis.
- **ambiguous** means the runner-up reached at least 80% of the leading score
  or more than eight candidate groups passed the shortlist filter.
- **unknown** means the remaining evidence was insufficient. A single
  matching image can appear in the candidates without confirming a place.

Results are per frame. The system preserves competing hypotheses without
merging disconnected visits or inferring safe traversal. Tests use synthetic
imagery. Thresholds have yet to be validated on real environments.

## Offline localization and route planning

After building a graph, use the reference and visit UUIDs from the
[milestone 5 walkthrough](milestones.md#5-graph-retrieval-localization-and-route-planning).

```sh
python -m navigation related "$REF" 0 --depth 2
python -m navigation locate "$REF" "$VISIT" 1 --target 4
python -m navigation route "$REF" 0 4
```

Related places can have visual or inferred connections. Route proposals use
only directed traversals that an operator has confirmed. The planner issues
no control commands and cannot check current conditions.

## Evaluation

With the development database running and migrations applied, run
`python -m simulation.evaluate runs/eval` to generate nine synthetic cases,
run the pipeline and write `runs/eval/report.json`. Use a new directory each time.

See [milestone 6](milestones.md#6-offline-evaluation) for the labeled image
folder interface, results and limitations. The [recording checklist](todo.md)
lists what to provide for real-world validation in stages.

## Visual exploration and simulated control

Use `python -m navigation.replay "$REF" "$VISIT"` to select the nearest
reachable inspection point or add `--target 4` to follow a verified route.
The simulator consumes saved visual observations and prints a JSON command
log. It stops before any unverified connection. See the
[milestone 7 walkthrough](milestones.md#7-visual-exploration-and-simulated-control)
for setup, expected stops and integration tests. Physical control is pending.
