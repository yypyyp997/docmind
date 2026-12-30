"""切分层。

导出 Chunk 和 split_blocks，将解析后的 Block 按标题结构组织成入库单元。
"""
from chunking.splitter import Chunk, split_blocks

__all__ = ["Chunk", "split_blocks"]
