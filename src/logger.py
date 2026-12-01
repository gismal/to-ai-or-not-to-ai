"""
Structured JSON logging; every line carries the current request's ID
"""

import contextvars
import json
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path

from src.config import settings

# Thanks to contextvars, each async task assigned to its own value
# N/A for lines logged outside a request
request_id_ctx: contextvars.ContextVar[str] = contextvars.ContextVar(
    "request_id", default="N/A"
)


class JSONFormatter(logging.Formatter):
    """
    One JSON object per line, so Render's log search and any log tool can filter by level or request_id.
    """

    def format(self, record: logging.LogRecord) -> str:
        log: dict = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "request_id": request_id_ctx.get(),
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            log["exception"] = self.formatException(record.exc_info)
        return json.dumps(log)


def _build_logger() -> logging.Logger:
    """
    One JSON line per log entry on stdout, where Render and docker logs collect them
    """
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JSONFormatter())
    handlers: list[logging.Handler] = [handler]

    if settings.DEBUG:
        log_dir = Path("logs")
        log_dir.mkdir(exist_ok=True)
        file_handler = logging.FileHandler(log_dir / "app.log")
        file_handler.setFormatter(JSONFormatter())
        handlers.append(file_handler)

    log = logging.getLogger("mlops_detector")

    # Keep INFO and above. Heads-up: settings.DEBUG doesn't make this chattier,
    # it only adds a copy of the logs in logs/app.log.
    log.setLevel(logging.INFO)

    # Replace, don't append. getLogger() hands back the same logger every time,
    # so appending would mean every line shows up twice, like an echo nobody asked for.
    log.handlers = handlers

    # Our handler already printed it. Don't let the message climb up to the root
    # logger too, or uvicorn prints it again in plain text.
    log.propagate = False

    return log


logger = _build_logger()
