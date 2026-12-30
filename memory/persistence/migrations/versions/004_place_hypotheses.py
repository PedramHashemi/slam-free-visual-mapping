"""Keep reference membership and the evidence for every recognition decision."""
from alembic import op

revision = "004"
down_revision = "003"


def upgrade():
    op.execute("""
        CREATE TABLE place_views (
            run_id uuid NOT NULL, frame integer NOT NULL, place integer NOT NULL,
            PRIMARY KEY (run_id, frame),
            FOREIGN KEY (run_id, frame) REFERENCES observations ON DELETE CASCADE,
            FOREIGN KEY (run_id, place) REFERENCES observations ON DELETE CASCADE
        )
    """)
    op.execute("""
        CREATE TABLE place_hypotheses (
            run_id uuid NOT NULL, frame integer NOT NULL, reference_run uuid NOT NULL,
            status text NOT NULL CHECK (status IN ('unknown','ambiguous','recognized')),
            candidates jsonb NOT NULL,
            PRIMARY KEY (run_id, frame),
            FOREIGN KEY (run_id, frame) REFERENCES observations ON DELETE CASCADE
        )
    """)


def downgrade():
    op.drop_table("place_hypotheses")
    op.drop_table("place_views")
