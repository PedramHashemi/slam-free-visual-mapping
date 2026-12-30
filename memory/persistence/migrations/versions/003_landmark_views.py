"""Index diverse views and retain evidence linking separate recordings."""
from alembic import op

revision = "003"
down_revision = "002"


def upgrade():
    op.execute("""
        CREATE TABLE landmark_views (
            run_id uuid NOT NULL, frame integer NOT NULL, track bigint NOT NULL,
            descriptor bit(256) NOT NULL,
            PRIMARY KEY (run_id, track, frame),
            FOREIGN KEY (run_id, frame, track) REFERENCES feature_observations
                ON DELETE CASCADE
        )
    """)
    # Replay old frames through the same selection rule as new frames.
    op.execute("""
        CREATE FUNCTION index_landmark_views(r uuid, f integer) RETURNS void
        LANGUAGE SQL AS $$
            INSERT INTO landmark_views
            SELECT r, f, m.track, ('x' || encode(m.descriptor, 'hex'))::bit(256)
            FROM feature_observations m
            CROSS JOIN LATERAL (
                SELECT count(*) AS n, min(v.descriptor <~>
                    ('x' || encode(m.descriptor, 'hex'))::bit(256)) AS nearest
                FROM landmark_views v WHERE v.run_id = r AND v.track = m.track
            ) prior
            WHERE m.run_id = r AND m.frame = f
              AND (prior.n = 0 OR (prior.n < 3 AND prior.nearest >= 16))
        $$
    """)
    op.execute("""
        DO $$ DECLARE o record;
        BEGIN
            FOR o IN SELECT run_id, frame FROM observations ORDER BY run_id, frame LOOP
                PERFORM index_landmark_views(o.run_id, o.frame);
            END LOOP;
        END $$
    """)
    op.execute("CREATE INDEX view_hamming ON landmark_views USING hnsw (descriptor bit_hamming_ops)")
    op.execute("DROP INDEX landmark_hamming")
    op.execute("""
        CREATE TABLE landmark_links (
            run_id uuid NOT NULL, frame integer NOT NULL, track bigint NOT NULL,
            reference_run uuid NOT NULL, reference_frame integer NOT NULL,
            reference_track bigint NOT NULL, distance integer NOT NULL,
            ambiguous boolean NOT NULL,
            PRIMARY KEY (run_id, frame, track, reference_run, reference_track),
            CHECK (run_id <> reference_run),
            FOREIGN KEY (run_id, frame, track) REFERENCES feature_observations ON DELETE CASCADE,
            FOREIGN KEY (reference_run, reference_frame, reference_track)
                REFERENCES feature_observations ON DELETE CASCADE
        )
    """)


def downgrade():
    op.drop_table("landmark_links")
    op.execute("DROP FUNCTION index_landmark_views(uuid, integer)")
    op.drop_table("landmark_views")
    op.execute("CREATE INDEX landmark_hamming ON landmarks USING hnsw (descriptor bit_hamming_ops)")
