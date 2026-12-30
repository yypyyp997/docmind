"""DocMind MCP server。

通过 stdio 暴露 search_docs、ask_docs、list_documents 和 get_stats 四个工具。
工具调用时才导入项目模块，异常转换为结构化的 error 返回值。
"""
import sys
from pathlib import Path

# 项目根加入 sys.path（storage/retrieval 层的 import 依赖它）
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv
# 独立进程入口：显式加载 .env 作为启动引导（settings 的 env_file 是绝对路径，本行属冗余防御，
# 但 MCP 客户端以任意 cwd 启动本脚本，保留以隔离 cwd 差异——删除前须验证全部 MCP 工具链路）
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("docmind")

@mcp.tool()
def search_docs(query: str, top_k: int = 3, doc_name: str = "") -> list[dict] | dict:
    """语义检索文档知识库（混合召回 + 精排两阶段）。返回最相关的 chunk 列表
    （含章节路径、内容与精排分）；失败时返回 {"error": "..."} 结构化错误。

    Args:
        query: 自然语言查询，如"深蹲安全注意事项"
        top_k: 返回条数，默认 3
        doc_name: 可选，限定在某个文档内检索（留空检索全部）
    """
    try:
        from config.settings import settings
        from retrieval.searcher import search_with_rerank
        # 一 ACL：MCP 客户端是本机第一方调用（等同主钥匙持有者），
        # restricted 满档 = 全量不过滤（None）——行为与前一致，
        # 信任决策显式化在注释里（若未来引入 MCP 专用受限钥匙，在这里改）
        return search_with_rerank(query, recall_k=settings.RECALL_K,
                                  top_n=top_k, doc_name=doc_name or None,
                                  allowed_groups=None)
    except Exception as e:
        return {"error": f"检索失败: {e}"}

@mcp.tool()
def ask_docs(question: str, doc_name: str = "", top_k: int = 3) -> dict:
    """端到端文档问答：检索 + 生成，返回带引用溯源的答案。

    成功 → {"answer", "sources"}；生成失败 → {"error", "sources"}
    （检索结果仍可用）；调用异常 → {"error"}。

    Args:
        question: 用户问题，如"P0 级故障要求多少分钟内响应"
        doc_name: 可选，限定在某个文档内问答（留空检索全部）
        top_k: 检索条数，默认 3
    """
    try:
        from agent.graph import ask
        # 一 ACL：同 search_docs——MCP 第一方满档全量（不过滤）
        result = ask(question, doc_name=doc_name, top_k=top_k,
                     allowed_groups=None)
    except Exception as e:
        return {"error": f"问答失败: {e}"}
    sources = result.get("sources", [])
    if result.get("llm_error"):
        return {"error": f"生成失败: {result['llm_error']}", "sources": sources}
    return {"answer": result.get("answer", ""), "sources": sources}

@mcp.tool()
def list_documents() -> list[dict]:
    """列出知识库中全部已入库文档（名称、块数、入库时间）。"""
    from storage.document_store import list_documents
    return list_documents()

@mcp.tool()
def get_stats() -> dict:
    """知识库统计：文档总数、Chunk 总数。"""
    from storage.db import get_connection
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*), COALESCE(SUM(total_chunks),0) FROM documents")
            docs, chunk_total = cur.fetchone()
    return {"documents": docs, "chunks": chunk_total}

if __name__ == "__main__":
    mcp.run()          # 默认 stdio 传输
