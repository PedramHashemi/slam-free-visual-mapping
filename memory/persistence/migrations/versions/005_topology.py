"""Directed graph evidence, scoped to a reference recording."""
from alembic import op

revision = "005"
down_revision = "004"


def upgrade():
    op.execute("""
        CREATE TABLE map_evidence (
            map_id uuid NOT NULL, source integer NOT NULL, target integer NOT NULL,
            kind text NOT NULL CHECK (kind IN ('visual_overlap','inferred_adjacency',
                'verified_traversal','revisit','loop','turnaround')),
            evidence_run uuid NOT NULL, frame integer NOT NULL, details jsonb NOT NULL,
            PRIMARY KEY (map_id, source, target, kind, evidence_run, frame),
            FOREIGN KEY (map_id, source) REFERENCES place_views ON DELETE CASCADE,
            FOREIGN KEY (map_id, target) REFERENCES place_views ON DELETE CASCADE,
            FOREIGN KEY (evidence_run, frame) REFERENCES observations ON DELETE CASCADE
        )
    """)
    op.execute("CREATE INDEX map_evidence_run ON map_evidence (evidence_run, frame)")


def downgrade():
    op.drop_table("map_evidence")
