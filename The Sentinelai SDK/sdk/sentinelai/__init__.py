from __future__ import annotations

import logging
import threading
from typing import Any, Callable

from .agent import ActionAgent, ActionRegistry
from .client import SentinelClient
from .collector import MetricsCollector, attach_fastapi_middleware
from .logs import SentinelLogHandler

__all__ = [
    "init",
    "fastapi_middleware",
    "install_log_handler",
    "action",
    "get_latest_window",
    "trigger_action",
]

_lock = threading.Lock()
_registry = ActionRegistry()
_collector: MetricsCollector | None = None
_client: SentinelClient | None = None
_agent: ActionAgent | None = None
_log_handler: SentinelLogHandler | None = None
_enabled: bool = True


def init(
    service: str,
    server_url: str | None = None,
    api_key: str | None = None,
    component: str | None = None,
    window_s: float = 5.0,
    poll_s: float = 2.0,
    enabled: bool = True,
) -> None:
    """Initialize SentinelAI metrics collection, log shipping, and action polling."""
    global _collector, _client, _agent, _enabled

    with _lock:
        if _agent is not None:
            _agent.stop()
            _agent = None
        if _collector is not None:
            _collector.stop()
            _collector = None
        if _client is not None:
            _client.close()
            _client = None

        _enabled = enabled
        if not enabled:
            return

        client = SentinelClient(
            service=service,
            server_url=server_url,
            api_key=api_key,
        )

        def _on_window(window_snapshot: dict[str, Any]) -> None:
            logs = _log_handler.drain() if _log_handler is not None else []
            client.send_batch(windows=[window_snapshot], logs=logs)

        collector = MetricsCollector(
            service=service,
            component=component,
            window_s=window_s,
            on_window=_on_window,
        )
        agent = ActionAgent(
            service=service,
            client=client,
            registry=_registry,
            poll_s=poll_s,
            enabled=enabled,
        )

        _client = client
        _collector = collector
        _agent = agent

        collector.start()
        agent.start()


def fastapi_middleware(app: Any) -> Any:
    """Attach SentinelAI request metrics and /health middleware to a FastAPI app."""
    return attach_fastapi_middleware(app, lambda: _collector if _enabled else None)


def install_log_handler(level: int = logging.INFO) -> SentinelLogHandler:
    """Install the SentinelAI log handler on the root logger (idempotent)."""
    global _log_handler

    with _lock:
        if _log_handler is None:
            _log_handler = SentinelLogHandler(level=level)
        else:
            _log_handler.setLevel(level)

        root_logger = logging.getLogger()
        if _log_handler not in root_logger.handlers:
            root_logger.addHandler(_log_handler)
        if root_logger.level == logging.NOTSET or root_logger.level > level:
            root_logger.setLevel(level)

        return _log_handler


def action(name: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Register a function as an allow-listed SentinelAI recovery action."""
    return _registry.decorator(name)


def get_latest_window() -> dict[str, Any] | None:
    """Return the latest aggregated metric window snapshot for local testing."""
    with _lock:
        collector = _collector
    if collector is None:
        return None
    return collector.get_latest_window()


def trigger_action(name: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    """Execute an allow-listed @action locally for standalone testing."""
    return _registry.execute(name, params)