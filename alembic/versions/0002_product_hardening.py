"""Product hardening schema changes.

Revision ID: 0002_product_hardening
Revises: 0001_initial
Create Date: 2026-11-25
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0002_product_hardening"
down_revision: str | None = "0001_initial"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("messages", sa.Column("status", sa.String(length=20), server_default="complete", nullable=False))
    op.add_column("messages", sa.Column("error_message", sa.Text(), nullable=True))
    op.create_index("ix_documents_user_status", "documents", ["user_id", "status"])
    op.create_index("ix_messages_conversation_created", "messages", ["conversation_id", "created_at"])
    op.alter_column("api_keys", "key_hash", existing_type=sa.String(length=255), type_=sa.String(length=64))
    op.create_index("ix_api_keys_key_hash", "api_keys", ["key_hash"], unique=True)


def downgrade() -> None:
    op.drop_index("ix_api_keys_key_hash", table_name="api_keys")
    op.alter_column("api_keys", "key_hash", existing_type=sa.String(length=64), type_=sa.String(length=255))
    op.drop_index("ix_messages_conversation_created", table_name="messages")
    op.drop_index("ix_documents_user_status", table_name="documents")
    op.drop_column("messages", "error_message")
    op.drop_column("messages", "status")
