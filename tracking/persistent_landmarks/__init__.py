class Tracker:
    """Track IDs survive consecutive verified matches only."""

    def __init__(self):
        self.active = []
        self.next_id = 0

    def update(self, count, matches):
        tracks = [None] * count
        for match in matches:
            identity, age = self.active[match.queryIdx]
            tracks[match.trainIdx] = (identity, age + 1)
        for index, track in enumerate(tracks):
            if track is None:
                tracks[index] = (self.next_id, 1)
                self.next_id += 1
        self.active = tracks
        return tracks
