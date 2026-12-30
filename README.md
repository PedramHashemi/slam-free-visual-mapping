# SLAM-free visual mapping

The first milestone tracks visual features in recorded images. It needs only
images and their recording rate. Mapping, graph search, localization
and navigation packages are placeholders for later milestones.

## Visual memory architecture

Solid arrows show the working offline pipeline. Dashed arrows show planned
components and the optional FAISS index.

```mermaid
flowchart TD
    camera[Recorded camera frames] --> features[ORB feature extraction]
    features --> working[Working memory<br/>NumPy + OpenCV]
    working --> tracking[Feature tracking]
    working -.-> recognition[Place recognition]
    tracking -->|--persist| memory[Visual memory API]
    recognition -.-> memory
    retrieval[Landmark search CLI] --> memory
    memory --> db[(PostgreSQL + pgvector<br/>Persistent visual memory)]
    memory -.-> faiss[(FAISS<br/>Optional search index)]
    db -.-> graphmap[Topological graph]
```

PostgreSQL stores the full observation history. pgvector indexes one descriptor
per track for similarity search. If retrieval becomes a bottleneck, a FAISS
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
  IDs expire immediately on a missed match. There is no re-identification yet.
- Numbered JPEGs show up to 80 verified matches in green, starting at
  `000001.jpg` for the first pair.

Parallax, perspective changes and low texture can break the motion model.
Repeated patterns and moving objects may produce false consensus. Tracks
provide no proof of place identity, metric position or traversability.
The tests cover synthetic inputs only.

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
migration and use. It needs pgvector 0.7+ and permission to enable the vector
extension. Run the opt-in integration test on a development database only.
It inserts and removes its own recording.

Without --persist the pipeline runs without a database. With persistence,
each frame commits independently. A failed frame rolls back while earlier
frames remain. Each invocation starts a new UUID. Identify a landmark by
(run_id, track) and a measurement by (run_id, frame, track). Source images
stay on disk. The database records absolute source paths and elapsed seconds,
keypoint positions, sizes, angles, packed ORB descriptors and Hamming distances
for accepted matches. The first measurement has no match distance.

Recording.save writes a landmark and its first descriptor together. An HNSW
index covers these first descriptors only. PgVectorStore.search accepts 32
packed bytes and returns approximate nearest candidates across all recordings,
including possible self-matches. Smaller Hamming distances mean fewer different
bits. Search results do not automatically reconnect lost tracks or merge places.
