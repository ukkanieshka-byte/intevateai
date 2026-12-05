from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
import logging
import threading


class SentinelLogHandler(logging.Handler):
    """Thread-safe bounded log handler that captures WARNING+ and key INFO logs."""

    _IGNORED_PREFIXES = ("sentinelai", "httpx", "httpcore", "uvicorn.access")

    def __init__(self, level: int = logging.INFO, max_entries: int = 500) -> None:
        super().__init__(level=level)
        self._buffer: deque[dict] = deque(maxlen=max_entries)
        self._lock = threading.Lock()

    def emit(self, record: logging.LogRecord) -> None:
        try:
            if record.name.startswith(self._IGNORED_PREFIXES):
                return
            if record.levelno < self.level:
                return

            ts = datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat()
            message = self.format(record)
            entry = {
                "ts": ts,
                "level": record.levelname,
                "logger": record.name,
                "message": message,
            }
            with self._lock:
                self._buffer.append(entry)
        except Exception:
            # Never allow logging issues to disrupt the host application.
            return

    def drain(self) -> list[dict]:
        """Return and clear all currently buffered log entries."""
        with self._lock:
            entries = list(self._buffer)
            self._buffer.clear()
            return entries

    def peek(self) -> list[dict]:
        """Inspect buffered log entries without clearing them."""
        with self._lock:
            return list(self._buffer)