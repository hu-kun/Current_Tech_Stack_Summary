"""extraction cache identity includes model

Revision ID: 0004
Revises: 0003
Create Date: 2026-12-23

"""
from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op


# revision identifiers, used by Alembic.
revision: str = "0004"
down_revision: Union[str, Sequence[str], None] = "0003"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.drop_constraint(
        "uq_posting_extractions_description_version",
        "posting_extractions",
        type_="unique",
    )
    op.create_unique_constraint(
        "uq_posting_extractions_description_version_model",
        "posting_extractions",
        ["description_hash", "extraction_version", "model"],
    )


def downgrade() -> None:
    # Refuse to silently discard extractions instead of deleting rows when more
    # than one model has been cached for the same description and version.
    collision_pairs = op.get_bind().execute(
        sa.text(
            """
            SELECT count(*) FROM (
                SELECT description_hash, extraction_version
                FROM posting_extractions
                GROUP BY description_hash, extraction_version
                HAVING count(*) > 1
            ) AS collisions
            """
        )
    ).scalar_one()
    if collision_pairs:
        raise RuntimeError(
            "refusing to downgrade revision 0004: "
            f"{collision_pairs} description/version pair(s) have extractions from "
            "multiple models. Delete the extra posting_extractions rows (with "
            "their extraction_skills) or keep revision 0004 before downgrading."
        )
    op.drop_constraint(
        "uq_posting_extractions_description_version_model",
        "posting_extractions",
        type_="unique",
    )
    op.create_unique_constraint(
        "uq_posting_extractions_description_version",
        "posting_extractions",
        ["description_hash", "extraction_version"],
    )
