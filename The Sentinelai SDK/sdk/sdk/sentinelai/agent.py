from __future__ import annotations

from datetime import datetime, timezone
import threading
import time
from typing import Any, Callable

from .client import SentinelClient


class ActionRegistry:
    """Allow-listed registry for @sentinelai.action recovery functions."""

    def __init__(self) -> None:
        self._actions: dict[str, Callable[..., Any]] = {}
        self._lock = threading.Lock()

    def register(self, name: str, fn: Callable[..., Any]) -> Callable[..., Any]:
        if not name or not isinstance(name, str):
            raise ValueError("Action name must be a non-empty string")
        with self._lock:
            self._actions[name] = fn
        return fn

    def decorator(self, name: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def wrapper(fn: Callable[..., Any]) -> Callable[..., Any]:
            return self.register(name, fn)

        return wrapper

    def execute(self, name: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        ts = datetime.now(timezone.utc).isoformat()
        with self._lock:
            fn = self._actions.get(name)

        if fn is None:
            return {
                "ok": False,
                "action": name,
                "error": f"Action '{name}' is not registered in allow-list",
                "ts": ts,
            }

        start = time.perf_counter()
        try:
            result = fn(**params) if params else fn()
            duration_ms = round((time.perf_counter() - start) * 1000.0, 3)
            return {
                "ok": True,
                "action": name,
                "result": result,
                "duration_ms": duration_ms,
                "ts": ts,
            }
        except Exception as exc:
            duration_ms = round((time.perf_counter() - start) * 1000.0, 3)
            return {
                "ok": False,
                "action": name,
                "error": f"{type(exc).__name__}: {exc}",
                "duration_ms": duration_ms,
                "ts": ts,
            }


class ActionAgent:
    """Polls Sentinel server for approved commands and runs allow-listed actions."""

    def __init__(
        self,
        service: str,
        client: SentinelClient,
        registry: ActionRegistry,
        poll_s: float = 2.0,
        enabled: bool = True,
    ) -> None:
        self.service = service
        self.client = client
        self.registry = registry
        self.poll_s = float(poll_s)
        self.enabled = enabled

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def poll_once(self) -> None:
        data = self.client.get_json(
            "/api/agent/commands",
            params={"service": self.service},
        )
        if not data:
            return

        commands = data if isinstance(data, list) else data.get("commands", [])
        if not isinstance(commands, list):
            return

        for cmd in commands:
            if not isinstance(cmd, dict):
                continue
            cmd_id = cmd.get("id")
            action_name = cmd.get("action") or cmd.get("name")
            raw_params = cmd.get("params")
            params = raw_params if isinstance(raw_params, dict) else None

            if not action_name:
                continue

            outcome = self.registry.execute(str(action_name), params)
            if cmd_id is not None:
                self.client.post_json(f"/api/agent/commands/{cmd_id}/result", outcome)

    def _run_loop(self) -> None:
        while not self._stop_event.wait(self.poll_s):
            try:
                self.poll_once()
            except Exception:
                # Never allow polling failures to crash the background thread.
                continue

    def start(self) -> None:
        if not (self.enabled and self.client.server_url):
            return
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop,
            name="sentinelai-agent",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None