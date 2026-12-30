"""Observation-driven waypoint interface for offline replay."""
from dataclasses import dataclass, field
from typing import Protocol

from graph.path_search import validate


class Controller(Protocol):
    def waypoint(self, source: int, target: int) -> None: ...
    def stop(self, reason: str) -> None: ...


@dataclass
class Simulator:
    commands: list = field(default_factory=list)

    def waypoint(self, source, target):
        self.commands.append(dict(action="waypoint", source=source, target=target))

    def stop(self, reason):
        self.commands.append(dict(action="stop", reason=reason))


def follow(graph, proposal, observations, controller: Controller, max_wait=5):
    """Issue a waypoint once per verified hop. Only visual evidence advances it."""
    path = proposal["path"]
    trace = []
    reason = "interrupted"
    try:
        if max_wait < 1:
            raise ValueError("max_wait must be positive")
        if not path:
            reason = proposal["status"]
            return dict(status=reason, trace=trace)
        validate(graph, *path)
        verified = {(e["source"], e["target"]) for e in graph["evidence"]
                    if e["kind"] == "verified_traversal"}
        if any(edge not in verified for edge in zip(path, path[1:])):
            reason = "unverified_path"
            return dict(status=reason, trace=trace)

        index = 0
        previous = None
        wait = 0
        for frame, location in observations:
            place = location["place"]
            trace.append(dict(frame=frame, status=location["status"], place=place,
                              waypoint_index=index))
            if previous is not None and frame != previous + 1:
                reason = "frame_gap"
                break
            if location["status"] != "recognized":
                reason = "location_uncertain"
                break
            if previous is not None and place == path[index]:
                wait += 1
                if wait >= max_wait:
                    reason = "stalled"
                    break
                previous = frame
                continue
            if previous is not None:
                index += 1
            if place != path[index]:
                reason = "off_route"
                break
            trace[-1]["waypoint_index"] = index
            if index == len(path) - 1:
                reason = "inspection_required" if proposal.get("inspect") else "arrived"
                break
            controller.waypoint(place, path[index + 1])
            previous = frame
            wait = 0
        else:
            reason = "observations_exhausted"
        return dict(status=reason, trace=trace)
    finally:
        controller.stop(reason)
