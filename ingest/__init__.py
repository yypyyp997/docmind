"""文档解析层。

导出 Block、ParsingError 和 get_parser；各格式解析器位于同目录，
具体路由由 ingest.factory 根据扩展名决定。
"""
from ingest.base import Block, Parser, ParsingError
from ingest.factory import get_parser

__all__ = ["Block", "Parser", "ParsingError", "get_parser"]
