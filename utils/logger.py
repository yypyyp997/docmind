"""DocMind 结构化日志：setup_logging 统一配置，console/json 双格式 + request_id 全链路。

设计：
- get_logger(name)：业务模块统一入口（logger 名自动带 docmind. 前缀）
- setup_logging()：根 logger 配置；控制台按 LOG_FORMAT（console 人类可读 / json 生产），
  文件永远 JSONL（采集系统直接可解析，与控制台格式解耦）——任何 LOG_FORMAT 下都落盘
- request_id 全链路（批次二）：api 中间件把请求 ID 写进 contextvars，
  RequestIdFilter 注入每条日志记录；JSON 行自带 request_id 字段，控制台行带 [rid]
- JSON 格式：ts / level / logger / msg / request_id / 额外字段——Loki/ELK 直接可解析
- 幂等：重复调用不重复挂 handler
"""
import contextvars
import json
import logging
import sys
from datetime import datetime, timezone
from logging.handlers import TimedRotatingFileHandler
from pathlib import Path

from config.settings import settings

_CONFIGURED = False

request_id_var: contextvars.ContextVar[str] = contextvars.ContextVar(
    "request_id", default="-")


class RequestIdFilter(logging.Filter):
    """把 contextvars 里的 request_id 注入每条日志记录（无请求上下文时 '-'）。

    挂在所有 handler 上：JSON 行平铺进顶层，控制台行走 %(request_id)s 占位符。
    """

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_var.get()
        return True


class JsonFormatter(logging.Formatter):
    """JSON 结构化格式器：一行一条 JSON，extra 字段平铺进顶层。"""

    RESERVED = {
        "name", "msg", "args", "levelname", "levelno", "pathname", "filename",
        "module", "exc_info", "exc_text", "stack_info", "lineno", "funcName",
        "created", "msecs", "relativeCreated", "thread", "threadName",
        "processName", "process", "taskName", "message",
    }

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        # logger.info("xxx", extra={"path": ..., "latency_ms": ...}) 的 extra 平铺；
        # request_id 由 RequestIdFilter 写入 record.__dict__，同样在这里平铺出去
        for key, value in record.__dict__.items():
            if key not in self.RESERVED and not key.startswith("_"):
                payload[key] = value
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def setup_logging() -> None:
    """全局日志配置（幂等）。控制台按 LOG_FORMAT 切换；文件永远 JSONL。"""
    global _CONFIGURED
    if _CONFIGURED:
        return

    level = getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO)
    root = logging.getLogger()

    console_handler = logging.StreamHandler(sys.stdout)
    if settings.LOG_FORMAT.lower() == "json":
        console_handler.setFormatter(JsonFormatter())
    else:
        console_handler.setFormatter(logging.Formatter(
            "%(asctime)s %(levelname)-7s [%(request_id)s] %(name)s | %(message)s",
            datefmt="%H:%M:%S",
        ))

    # 落盘：jsonl 文件（永远 JSON 行——采集系统直接可解析，与控制台格式解耦），按天轮转。
    # 批次二修正：此段原本缩进在 console 分支内，LOG_FORMAT=json 时文件 handler
    # 根本不会挂上（落盘失效）——现在两种模式下都挂载，落实「文件永远 JSONL」的原设计意图
    Path(settings.LOG_DIR).mkdir(parents=True, exist_ok=True)
    file_handler = TimedRotatingFileHandler(
        Path(settings.LOG_DIR) / settings.LOG_FILE_JSONL,
        when="midnight", backupCount=settings.LOG_ROTATION_BACKUP_COUNT,
        encoding="utf-8",
    )
    file_handler.setFormatter(JsonFormatter())

    for handler in (console_handler, file_handler):
        handler.addFilter(RequestIdFilter())

    root.handlers = [console_handler, file_handler]  # 清掉默认 handler，避免双份输出
    root.setLevel(level)

    # 三方库降噪：INFO 太吵，压到 WARNING
    for noisy in ("httpx", "httpcore", "openai", "dashscope", "urllib3", "psycopg"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """业务模块日志入口。get_logger(__name__) → logger 名 docmind.xxx"""
    if not name.startswith("docmind."):
        name = f"docmind.{name}"
    setup_logging()
    return logging.getLogger(name)
