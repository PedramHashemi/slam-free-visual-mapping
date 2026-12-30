import argparse
from uuid import UUID

from sqlalchemy import text

from memory.persistence.database import database
from memory.vector_store.pgvector_store import PgVectorStore


def main():
    parser = argparse.ArgumentParser(description="Find landmarks similar to a saved feature")
    parser.add_argument("run", type=UUID)
    parser.add_argument("frame", type=int)
    parser.add_argument("track", type=int)
    parser.add_argument("--limit", type=int, default=10)
    args = parser.parse_args()
    engine = database()
    with engine.connect() as conn:
        raw = conn.scalar(text("""
            SELECT descriptor FROM feature_observations
            WHERE run_id = :run AND frame = :frame AND track = :track
        """), vars(args))
    if raw is None:
        parser.error("No feature at that run, frame and track")
    if not 1 <= args.limit <= 1000:
        parser.error("Limit must be between 1 and 1000")
    print("run_id                                track  hamming_distance")
    for hit in PgVectorStore(engine).search(raw, args.limit):
        print(f"{hit.run_id}  {hit.track:5}  {hit.distance}")


if __name__ == "__main__":
    main()
