"""Create the MySQL schema matching SQLite schema version 6."""

from datetime import datetime, timezone

from alembic import op
from sqlalchemy import insert

from bond_trade_extractor.mysql_db import metadata, schema_version_table

revision = "0001_mysql_schema_v6"
down_revision = None
branch_labels = None
depends_on = None


def upgrade():
    bind = op.get_bind()
    metadata.create_all(bind=bind)
    bind.execute(
        insert(schema_version_table).values(
            version=6,
            applied_at=datetime.now(timezone.utc).isoformat(),
        )
    )


def downgrade():
    metadata.drop_all(bind=op.get_bind())
