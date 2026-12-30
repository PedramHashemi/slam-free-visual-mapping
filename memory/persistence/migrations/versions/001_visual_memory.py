"""Store every measurement and index the first descriptor of each track."""
from alembic import op

revision = "001"
down_revision = None


def upgrade():
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.execute("""
        CREATE TABLE observations (
            run_id uuid NOT NULL,
            frame integer NOT NULL,
            seconds double precision NOT NULL,
            source text NOT NULL,
            PRIMARY KEY (run_id, frame)
        )
    """)
    op.execute("""
        CREATE TABLE landmarks (
            run_id uuid NOT NULL,
            track bigint NOT NULL,
            first_frame integer NOT NULL,
            descriptor bit(256) NOT NULL,
            PRIMARY KEY (run_id, track),
            FOREIGN KEY (run_id, first_frame) REFERENCES observations
        )
    """)
    op.execute("""
        CREATE INDEX landmark_hamming ON landmarks
        USING hnsw (descriptor bit_hamming_ops)
    """)
    op.execute("""
        CREATE TABLE feature_observations (
            run_id uuid NOT NULL,
            frame integer NOT NULL,
            track bigint NOT NULL,
            x real NOT NULL, y real NOT NULL,
            size real NOT NULL, angle real NOT NULL,
            descriptor bytea NOT NULL CHECK (octet_length(descriptor) = 32),
            match_distance integer CHECK (match_distance BETWEEN 0 AND 256),
            PRIMARY KEY (run_id, frame, track),
            FOREIGN KEY (run_id, frame) REFERENCES observations,
            FOREIGN KEY (run_id, track) REFERENCES landmarks
        )
    """)
    op.execute("CREATE INDEX track_history ON feature_observations (run_id, track, frame)")


def downgrade():
    for table in ("feature_observations", "landmarks", "observations"):
        op.drop_table(table)
