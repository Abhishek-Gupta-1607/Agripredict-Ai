"""Initial AgriPredict AI database schema (12 core entities).

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-11-28
"""

from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa


revision: str = "0001_initial_schema"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # Delegate DDL generation cleanly to SQLAlchemy metadata for cross-dialect compatibility
    from backend.app.db.session import Base
    from backend.app.models import entities  # noqa: F401

    bind = op.get_bind()
    Base.metadata.create_all(bind=bind)


def downgrade() -> None:
    from backend.app.db.session import Base
    from backend.app.models import entities  # noqa: F401

    bind = op.get_bind()
    Base.metadata.drop_all(bind=bind)
