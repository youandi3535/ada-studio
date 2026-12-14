"""conversation_logs 테이블 삭제 — 팀 대화 수집 기능 제거

Revision ID: 0006_drop_conversation_logs
Revises: 0005_oauth_login
Create Date: 2026-12-14

002 는 고치지 않는다. 이미 0005 까지 올라간 DB 에서는 002 가 다시 실행되지 않아 표가 남기 때문이다.
downgrade 는 002 와 같은 정의로 빈 표를 다시 만든다(데이터는 돌아오지 않는다).
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0006_drop_conversation_logs"
down_revision: str | None = "0005_oauth_login"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # api(alembic 1.13.1)와 worker(1.18.4) 버전이 달라 drop_table(if_exists=) 대신 SQL 을 쓴다.
    op.execute("DROP TABLE IF EXISTS conversation_logs")


def downgrade() -> None:
    op.create_table(
        "conversation_logs",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("team_member", sa.String(128), nullable=True),
        sa.Column("question", sa.Text, nullable=False),
        sa.Column("answer", sa.Text, nullable=False),
        sa.Column("session_id", sa.String(64), nullable=True),
        sa.Column("project", sa.String(255), nullable=True),
        sa.Column("source", sa.String(32), server_default="claude_code"),
        sa.Column("processed", sa.Boolean, server_default="false", nullable=False),
        sa.Column(
            "kb_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("self_learning_kb.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
    )
    op.create_index("ix_conversation_logs_session_id", "conversation_logs", ["session_id"])
    op.create_index("ix_conversation_logs_processed", "conversation_logs", ["processed"])
    op.create_index("ix_conversation_logs_created_at", "conversation_logs", ["created_at"])
