"""catch-up: 追平迁移链与真实 schema 的漂移

补齐三处只存在于 init_tables 的变更：
1. documents.embed_provider      —— ADR-020 嵌入空间戳（防云端/本地向量混用）
2. chunks.tsv + idx_chunks_tsv   —— 应用层 jieba 分词的全文检索向量与 GIN 索引
3. chunks.extra 类型统一为 JSONB —— 基线用 sa.JSON 建成了 json，与声明的 JSONB 不一致

全部用带 IF NOT EXISTS 守卫的裸 SQL：同一份迁移要在「缺列的全新库（CI）」
和「已有列的存量库（本地）」上都安全——本次 CI（持续集成）连红事故的直接教训。
Revision ID: e7f1a2b3c4d5
"""
from alembic import op

revision = "e7f1a2b3c4d5"
down_revision = "7f3a9c1d2e4b"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TABLE documents ADD COLUMN IF NOT EXISTS "
               "embed_provider TEXT NOT NULL DEFAULT 'cloud'")
    op.execute("ALTER TABLE chunks ADD COLUMN IF NOT EXISTS tsv tsvector")
    op.execute("CREATE INDEX IF NOT EXISTS idx_chunks_tsv ON chunks USING GIN (tsv)")
    op.execute("ALTER TABLE chunks ALTER COLUMN extra TYPE JSONB USING extra::jsonb")


def downgrade() -> None:
    op.execute("ALTER TABLE chunks ALTER COLUMN extra TYPE JSON USING extra::json")
    op.execute("DROP INDEX IF EXISTS idx_chunks_tsv")
    op.execute("ALTER TABLE chunks DROP COLUMN IF EXISTS tsv")
    op.execute("ALTER TABLE documents DROP COLUMN IF EXISTS embed_provider")
