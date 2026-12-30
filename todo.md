# Recorded walkthrough checklist

Milestone 6 has a synthetic baseline. Real-world evaluation is pending.
You can provide the items below one stage at a time. Start with stage 1.
Keep private imagery outside version control. Git ignores both `datasets/` and `runs/`.
Save the first video as `datasets/real/environment_01/reference/walkthrough.mp4`
and later visits in `datasets/real/environment_01/visits/`. Share only recordings you have permission to use.

## 1. First walkthrough

- [ ] Share the path to one reference recording. A short continuous walk
  through a corridor and a turn is enough to start. A video is fine as input
  for preparation. The evaluator itself reads JPEG or PNG folders.
- [ ] Give the recording frame rate if known. Mention any cuts, pauses,
  variable frame rate or frames already skipped.
- [ ] Describe the route in a sentence. Simple names such as entrance,
  junction and end of hall are enough. Keep several slightly different views
  of each important place if possible.

With just this recording we can inspect image quality, run tracking, build
the reference map and send back numbered samples for review. No manual frame
extraction, UUIDs, floor plan, GPS, depth data or camera calibration are needed.

## 2. A second visit

- [ ] Share another recording of some of the same places and its frame rate.
  It can be shorter than the first recording.
- [ ] Indicate the start, route order, travel direction and any new areas.
  If possible, include a stretch with roughly the same camera orientation
  as the reference so there is a baseline for matching.

We can run recognition without labels. Scoring accuracy needs stage 3.

## 3. Ground truth for scoring

- [ ] Review the sampled reference frames and identify which show the same
  physical place. Flag separate locations that look alike.
- [ ] Mark approximate visit timestamps or frame ranges with the corresponding
  reference places. Identify unfamiliar views and genuinely indistinguishable
  alternatives. Leave uncertain annotations for review. Missing labels should
  not be scored as unknown.
- [ ] For graph or route evaluation, identify which connections were actually
  traversed and in which direction. Mention any real turnarounds, dead ends,
  loops or unvisited branches. Visual similarity alone cannot confirm them.

We will prepare aligned image folders and a JSON label array, check sampling,
and compare predictions with your annotations. A timestamped note such as
“0–4 s entrance, 5–9 s corridor, 10–12 s new area” is a useful starting point.

## 4. Optional stress cases, whenever available

- [ ] A loop returning to the starting area.
- [ ] Similar-looking corridors, repeated doors or nearly blank walls.
- [ ] The same route under different lighting.
- [ ] Moving foreground objects or temporary camera occlusion.
- [ ] Reverse travel. Note whether the camera faces the direction of travel
  or keeps its original orientation.

One clip can cover several cases. The [milestone 6 guide](milestones.md#6-offline-evaluation)
describes the prepared input format, commands, metrics and current limitations.
