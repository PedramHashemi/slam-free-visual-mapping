from dataclasses import dataclass
from typing import Protocol
from uuid import UUID


@dataclass(frozen=True)
class Candidate:
    run_id: UUID
    track: int
    distance: int


class VectorStore(Protocol):
    def search(self, descriptor: bytes, top_k: int = 10) -> list[Candidate]: ...
