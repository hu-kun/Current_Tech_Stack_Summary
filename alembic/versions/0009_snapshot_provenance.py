"""snapshot provenance and fixture identity

Revision ID: 0009
Revises: 0008
Create Date: 2026-12-26
"""
from __future__ import annotations

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "0009"
down_revision: Union[str, Sequence[str], None] = "0008"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "analysis_snapshots",
        sa.Column(
            "provenance",
            sa.Text(),
            nullable=False,
            server_default="collected",
        ),
    )
    op.add_column(
        "analysis_snapshots",
        sa.Column("fixture_id", sa.Text(), nullable=True),
    )
    op.create_check_constraint(
        op.f("ck_analysis_snapshots_provenance_valid"),
        "analysis_snapshots",
        "provenance IN ('collected', 'synthetic_demo')",
    )


def downgrade() -> None:
    op.drop_constraint(
        op.f("ck_analysis_snapshots_provenance_valid"),
        "analysis_snapshots",
        type_="check",
    )
    op.drop_column("analysis_snapshots", "fixture_id")
    op.drop_column("analysis_snapshots", "provenance")
