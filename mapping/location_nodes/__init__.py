"""Provisional place boundaries in a sampled reference traversal."""


def segment(frames):
    """Map each usable frame to the first frame of its contiguous place."""
    membership = {}
    anchor = set()
    previous = None
    for frame, tracks in frames:
        current = set(tracks)
        if len(current) < 8:
            continue
        overlap = len(anchor & current)
        if (previous is None or frame != previous + 1
                or overlap < max(8, 0.25 * min(len(anchor), len(current)))):
            start = frame
            anchor = current
        membership[frame] = start
        previous = frame
    return membership
