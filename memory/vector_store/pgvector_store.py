from sqlalchemy import text

from memory.vector_store.base import Candidate


def orb_bits(descriptor: bytes) -> str:
    if len(descriptor) != 32:
        raise ValueError("Expected a 32-byte ORB descriptor")
    return format(int.from_bytes(descriptor, "big"), "0256b")


class PgVectorStore:
    def __init__(self, engine):
        self.engine = engine

    def search(self, descriptor: bytes, top_k: int = 10) -> list[Candidate]:
        if not 1 <= top_k <= 1000:
            raise ValueError("top_k must be between 1 and 1000")
        query = text("""
            SELECT run_id, track, min(distance) AS best FROM (
                SELECT run_id, track, descriptor <~> CAST(:bits AS bit(256)) AS distance
                FROM landmark_views ORDER BY distance LIMIT :pool
            ) candidates GROUP BY run_id, track ORDER BY best, run_id, track LIMIT :k
        """)
        pool = min(top_k * 3, 1000)
        with self.engine.begin() as conn:
            conn.execute(text("SELECT set_config('hnsw.ef_search', :ef, true)"),
                         {"ef": str(max(40, pool))})
            rows = conn.execute(query, {"bits": orb_bits(descriptor), "k": top_k, "pool": pool})
            return [Candidate(run, track, int(distance)) for run, track, distance in rows]
