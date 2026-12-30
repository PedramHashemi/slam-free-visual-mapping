"""Preserve the historical viewpoint used for a match."""
from alembic import op

revision = "002"
down_revision = "001"


def upgrade():
    op.execute("""
        ALTER TABLE feature_observations
        ADD COLUMN source_frame integer CHECK (source_frame < frame),
        ADD COLUMN confidence real CHECK (confidence BETWEEN 0 AND 1),
        ADD CONSTRAINT match_source FOREIGN KEY (run_id, source_frame, track)
            REFERENCES feature_observations (run_id, frame, track)
    """)


def downgrade():
    op.execute("""
        ALTER TABLE feature_observations DROP COLUMN source_frame, DROP COLUMN confidence
    """)
