"""add chat_sessions table for session ownership (batch 12 session ACL, ADR-009)

Revision ID: 7f3a9c1d2e4b
Revises: b7e2c9d4a1f5
Create Date: 2026-12-10
"""
from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision = "7f3a9c1d2e4b"
down_revision = "b7e2c9d4a1f5"
branch_labels = None
depends_on = None

def upgrade() -> None:
    op.create_table(
        "chat_sessions",
        sa.Column("session_id", sa.Text(), primary_key=True),
        sa.Column("owner", sa.Text(), nullable=False),
        sa.Column("created_at", sa.TIMESTAMP(), server_default=sa.text("NOW()")),
    )

def downgrade() -> None:
    op.drop_table("chat_sessions")
