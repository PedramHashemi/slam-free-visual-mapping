"""Extract directed transition and return evidence from ordered observations."""


def transitions(samples):
    """Samples are (frame, place, recognition score). Missing frames break paths."""
    previous = None
    path = []
    positions = {}
    seen = {}
    for frame, place, score in samples:
        if previous is None or frame != previous[0] + 1:
            path = [place]
            positions = {place: 0}
            seen = {place: frame}
            before_source = None
        elif previous[1] != place:
            start, source, prior_score = previous
            yield source, place, "inferred_adjacency", frame, dict(
                from_frame=start, scores=[prior_score, score])
            if place in seen:
                yield place, place, "revisit", frame, dict(previous_arrival=seen[place])
            if place == before_source:
                yield source, place, "turnaround", frame, dict(path=[place, source, place])
            # Erase completed excursions so A-B-C-B-A cannot form a loop.
            if place in positions:
                cut = positions[place]
                if len(path) - cut >= 3:
                    yield place, place, "loop", frame, dict(path=path[cut:] + [place])
                while len(path) > cut + 1:
                    del positions[path.pop()]
            else:
                positions[place] = len(path)
                path.append(place)
            seen[place] = frame
            before_source = source
        previous = frame, place, score
