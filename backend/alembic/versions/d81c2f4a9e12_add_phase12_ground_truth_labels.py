"""add_phase12_ground_truth_labels

Revision ID: d81c2f4a9e12
Revises: b7edf3be3573
Create Date: 2026-12-18 19:26:00.000000
"""

from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "d81c2f4a9e12"
down_revision: Union[str, None] = "b7edf3be3573"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column("transactions", sa.Column("actual_is_fraud", sa.Boolean(), nullable=True))
    op.add_column("transactions", sa.Column("labeled_at", sa.DateTime(timezone=True), nullable=True))
    op.add_column("transactions", sa.Column("label_source", sa.String(length=64), nullable=True))
    op.create_index(
        "ix_transactions_actual_is_fraud",
        "transactions",
        ["actual_is_fraud"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_transactions_actual_is_fraud", table_name="transactions")
    op.drop_column("transactions", "label_source")
    op.drop_column("transactions", "labeled_at")
    op.drop_column("transactions", "actual_is_fraud")
