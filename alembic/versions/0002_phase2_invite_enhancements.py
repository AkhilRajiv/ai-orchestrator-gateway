"""Phase 2 incremental migration: tenant-scoped invite role & revocation support.

Adds ``tenant_id``, ``role``, and ``revoked_at`` to the existing V2 ``invite_tokens``
table without modifying or recreating ``0001`` or legacy tables.

Revision ID: 0002_phase2_invite_enhancements
Revises: 0001_initial_v2_schema
Create Date: 2026-12-23
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0002_phase2_invite_enhancements"
down_revision: str | None = "0001_initial_v2_schema"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "invite_tokens",
        sa.Column(
            "tenant_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("tenants.id", ondelete="CASCADE"),
            nullable=True,
        ),
    )
    op.add_column(
        "invite_tokens",
        sa.Column("role", sa.Text(), nullable=False, server_default=sa.text("'member'")),
    )
    op.add_column(
        "invite_tokens",
        sa.Column("revoked_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_check_constraint(
        "ck_invite_tokens_invite_role",
        "invite_tokens",
        "role IN ('owner', 'admin', 'member')",
    )
    op.create_index("ix_invite_tokens_tenant_id", "invite_tokens", ["tenant_id"])


def downgrade() -> None:
    op.drop_index("ix_invite_tokens_tenant_id", table_name="invite_tokens")
    op.drop_constraint("ck_invite_tokens_invite_role", "invite_tokens", type_="check")
    op.drop_column("invite_tokens", "revoked_at")
    op.drop_column("invite_tokens", "role")
    op.drop_column("invite_tokens", "tenant_id")
