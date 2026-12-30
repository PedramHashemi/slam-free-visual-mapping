from collections import defaultdict, deque
from dataclasses import dataclass

from vision.image_matching import match_orb


@dataclass(frozen=True)
class Evidence:
    source_frame: int
    distance: int
    confidence: float


class Tracker:
    """Keep recent co-visible groups intact for independent geometric checks."""

    def __init__(self, max_gap=3, match=match_orb):
        if max_gap < 0:
            raise ValueError("Maximum gap must be nonnegative")
        self.history = deque(maxlen=max_gap + 1)
        self.match = match
        self.active = []
        self.next_id = 0
        self.index = -1

    def _evidence(self, source, distance, age):
        # A ranking heuristic, not a probability. Penalize long gaps and
        # weak descriptors, and reward repeated observations.
        gap = self.index - source - 1
        score = (1 - distance / 256) * age / (age + 1) / (1 + gap * 0.1)
        return Evidence(source, int(distance), round(score, 4))

    def update(self, features, matches, archive=None):
        self.index += 1
        self.evidence = {}
        self.ambiguous = {}
        tracks = [None] * len(features.points)
        for m in matches:
            identity, age = self.active[m.queryIdx]
            tracks[m.trainIdx] = (identity, age + 1)
            self.evidence[m.trainIdx] = self._evidence(self.index - 1, m.distance, age + 1)

        self.recovered = 0
        if None in tracks and len(self.history) > 1:
            self._recover(features, tracks)
        self.archived = 0
        cutoff = self.index - self.history.maxlen
        if archive is not None and cutoff > 0 and None in tracks:
            hits = archive(features, cutoff)
            occupied = {t[0] for t in tracks if t is not None}
            destinations = defaultdict(set)
            for i, options in hits.items():
                for hit in options:
                    destinations[hit.track].add(i)
            for i, options in hits.items():
                if not options or tracks[i] is not None or i in self.ambiguous:
                    continue
                hit = options[0]
                if (len(options) > 1 or len(destinations[hit.track]) > 1
                        or hit.track in occupied):
                    self.ambiguous[i] = sorted(h.track for h in options)
                    continue
                tracks[i] = (hit.track, hit.age + 1)
                self.evidence[i] = self._evidence(hit.frame, hit.distance, hit.age + 1)
                self.recovered += 1
                self.archived += 1
        for i, track in enumerate(tracks):
            if track is None:
                tracks[i] = (self.next_id, 1)
                self.next_id += 1
        self.active = tracks
        self.history.append((self.index, features, tracks))
        return tracks

    def _recover(self, features, tracks):
        # Only dormant tracks are eligible. Use all points for geometry,
        # including current tracks that can anchor a partial occlusion.
        active = {identity for identity, _ in self.active}
        ages = {}
        proposals = defaultdict(dict)
        destinations = defaultdict(set)
        for source, old, historical in reversed(list(self.history)[:-1]):
            for identity, age in historical:
                ages.setdefault(identity, age)
            _, verified = self.match(old, features)
            for m in verified:
                identity, _ = historical[m.queryIdx]
                i = m.trainIdx
                if tracks[i] is not None or identity in active or m.distance > 48:
                    continue
                evidence = self._evidence(source, m.distance, ages[identity] + 1)
                prior = proposals[i].get(identity)
                if prior is None or evidence.confidence > prior.confidence:
                    proposals[i][identity] = evidence
                destinations[identity].add(i)

        for i, options in proposals.items():
            identity = next(iter(options))
            if len(options) != 1 or len(destinations[identity]) != 1:
                self.ambiguous[i] = sorted(options)
                continue
            tracks[i] = (identity, ages[identity] + 1)
            self.evidence[i] = options[identity]
            self.recovered += 1
