"""Add quality_alerts and pinned_items tables.

Revision ID: 0002_alerts_and_pinned
Revises: 0001_initial_schema
Create Date: 2027-01-02
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0002_alerts_and_pinned"
down_revision: Union[str, None] = "0001_initial_schema"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "quality_alerts",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("dataset_id", sa.String(length=36), nullable=False),
        sa.Column("owner_id", sa.String(length=36), nullable=False),
        sa.Column("status", sa.String(length=16), nullable=False, server_default="pass"),
        sa.Column("health_score", sa.Float(), nullable=False, server_default="100.0"),
        sa.Column("prev_health_score", sa.Float(), nullable=True),
        sa.Column("delta_health", sa.Float(), nullable=False, server_default="0.0"),
        sa.Column("missing_percent", sa.Float(), nullable=False, server_default="0.0"),
        sa.Column("duplicate_percent", sa.Float(), nullable=False, server_default="0.0"),
        sa.Column("regression", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("alerts_json", sa.Text(), nullable=False, server_default="[]"),
        sa.Column("checked_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["dataset_id"], ["datasets.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["owner_id"], ["users.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_quality_alerts_dataset_id", "quality_alerts", ["dataset_id"], unique=False)
    op.create_index("ix_quality_alerts_owner_id", "quality_alerts", ["owner_id"], unique=False)

    op.create_table(
        "pinned_items",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("workspace_id", sa.String(length=36), nullable=False),
        sa.Column("owner_id", sa.String(length=36), nullable=False),
        sa.Column("title", sa.String(length=255), nullable=False),
        sa.Column("item_type", sa.String(length=20), nullable=False, server_default="chart"),
        sa.Column("chart_json", sa.Text(), nullable=True),
        sa.Column("table_json", sa.Text(), nullable=True),
        sa.Column("value_text", sa.String(length=120), nullable=True),
        sa.Column("sub_text", sa.String(length=255), nullable=True),
        sa.Column("source_chat_id", sa.String(length=36), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["owner_id"], ["users.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["workspace_id"], ["workspaces.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_pinned_items_workspace_id", "pinned_items", ["workspace_id"], unique=False)
    op.create_index("ix_pinned_items_owner_id", "pinned_items", ["owner_id"], unique=False)


def downgrade() -> None:
    op.drop_index("ix_pinned_items_owner_id", table_name="pinned_items")
    op.drop_index("ix_pinned_items_workspace_id", table_name="pinned_items")
    op.drop_table("pinned_items")

    op.drop_index("ix_quality_alerts_owner_id", table_name="quality_alerts")
    op.drop_index("ix_quality_alerts_dataset_id", table_name="quality_alerts")
    op.drop_table("quality_alerts")
