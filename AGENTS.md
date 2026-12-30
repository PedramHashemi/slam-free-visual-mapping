# SLAM-Free Visual Mapping

## Mission
Build a general-purpose, purely visual mapping, localization and navigation architecture for robots exploring previously unknown labyrinths. Houses are only one example; support corridors, junctions, tunnels, rooms, loops and dead ends without assuming a particular environment layout.

## Non-negotiable design principles
- Camera imagery is the sole required environmental input for the baseline. No required odometry, IMU, GPS, LiDAR or other ranging sensors. Optional sensors may later improve the baseline through independent interfaces.
- Build persistent visual memory and a topological graph rather than requiring conventional metric SLAM, global pose optimization or a dense 3D reconstruction.
- Visual motion estimation and local geometric verification are permitted. Do not claim exact metric localization or guaranteed recognition in visually indistinguishable environments.
- Retain uncertainty, competing hypotheses and observation history. Never merge places solely because they look alike.

## Core architecture
1. Observation ingestion: accept sequential timestamped images from a camera or recorded dataset. Start with a configurable sampling rate of 3 images per second.
2. Feature extraction and matching: aim for approximately 1,000 spatially distributed features per image pair where available. Match consecutive observations A→B and maintain persistent feature identities across frames. Record appearance, disappearance, reappearance and matching confidence. Reject outliers using geometric consistency, descriptor quality and temporal persistence. A large feature count alone does not eliminate systematic errors.
3. Persistent visual memory: store image observations, feature descriptors, track identities, co-visibility and observation provenance. Support re-identification after features disappear. Downweight dynamic objects, reflections and repetitive textures. Keep feature identities distinct from semantic object identities.
4. Multi-view place recognition: represent places using multiple viewpoints, persistent features, visual appearance and optional semantic landmarks (objects, colors, shapes and relative spatial relationships). Rooms are an optional place type, not a mandatory abstraction. Retrieve candidates using visual similarity and verify using feature correspondences, geometry and traversal context.
5. Topological mapping: represent places, corridors, junctions, openings and dead ends as graph entities. Keep visual overlap, inferred physical adjacency and verified traversal as distinct relationships. Adjacent places need not share visible features. Maintain directed traversal evidence and uncertainty. Support revisits and loop recognition without requiring metric SLAM.
6. Recursive localization and retrieval: starting from current visual observations and candidate places, search related graph nodes through shared landmarks and traversal relationships. Use bounded graph traversal with visited sets and confidence scoring. Maintain multiple location hypotheses when evidence is ambiguous. Support finding a target place or semantic object, then locating a graph route to it. Object-to-place associations may change; retain history.
7. Exploration and navigation: track explored and unexplored branches, plan routes over verified traversable edges, and use visual observations to recognize progress along a route. Separate route planning from low-level robot control. Never assume a visually inferred edge is safe to traverse.
8. Persistence: save and reload observations, tracks, place hypotheses, graph edges and their evidence. Preserve stable IDs and version storage schemas.

## Suggested implementation (provisional, not fixed requirements)
- Python, OpenCV, NumPy, NetworkX and SQLite/local image storage for an initial lightweight baseline.
- Start with ORB or SIFT and robust geometric verification; provide replaceable feature extraction and matching interfaces for SuperPoint + LightGlue.
- Optional future retrieval models: DINOv2 or SigLIP; optional semantic detection: YOLO or a vision-language model. Avoid requiring semantic categories or pretrained models for the initial baseline.
- Consider vector indexing or a graph database only when justified by scale.

## Suggested repository structure
```
vision/         # ingestion, features, matching, geometry
tracking/       # persistent feature identities
memory/         # observations, descriptors, persistence
mapping/        # place hypotheses and topological map construction
localization/   # candidate retrieval and verification
graph/          # typed edges and recursive retrieval
navigation/     # exploration and graph route planning
simulation/     # synthetic and recorded labyrinth scenarios
tests/          # unit and integration tests
```

## Implementation milestones
1. Establish package, CLI, configuration, tests and documented interfaces. Ingest recorded image sequences and extract/match features. Export diagnostic visualizations and tracking statistics.
2. Maintain persistent feature tracks and storage across observations; test disappearance, reappearance, outliers and reload.
3. Implement multi-view place recognition with candidate retrieval and geometric verification. Explicitly support unknown and ambiguous results.
4. Build a persistent topological graph from visual and traversal evidence. Detect candidate revisits, junctions and dead ends; do not assume detection is always possible.
5. Implement recursive graph retrieval, localization hypotheses and route planning. Keep semantic object retrieval optional.
6. Evaluate in simulated and recorded labyrinths: loops, repeated textures, identical corridors, low texture, changing illumination, dynamic objects, occlusion and reverse traversal.
7. Add visual exploration and robot-control interfaces after offline validation. Optional sensor fusion is a later milestone, never a baseline dependency.

## Evaluation and acceptance
Track match precision where ground truth exists, feature-track longevity, place-recognition precision/recall, false place merges, unknown/ambiguous rates, graph connectivity accuracy, route success, processing latency and memory usage. Use reproducible tests and clearly separate simulated results from real-world validation. Treat visually indistinguishable places as an observability limitation, not a problem that can always be solved by more features.

## Instructions for Codex
Inspect the repository before making changes. Preserve existing work. Start with a runnable offline MVP and automated tests, not the entire roadmap at once. Document assumptions, architecture decisions, limitations, setup and execution commands. Prefer modular interfaces, deterministic tests and small reviewable changes. Do not fabricate benchmark results or claim successful physical robot navigation without evidence. Ask before changing the core visual-only or SLAM-free requirements. Suggested libraries, storage choices and directory names are provisional engineering defaults.

## Milestone records
Update `milestones.md` with every milestone and subsequent changes to it.
Record what works, how to run it from the repository root, how to test it,
expected outputs, limitations and the scope of actual validation. Keep earlier
milestones reproducible as commands and migrations evolve.
