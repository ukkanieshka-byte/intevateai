from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import statistics
import threading
import time
from typing import Any, Callable

import psutil


@dataclass(slots=True)
class MetricWindow:
    service: str
    component: str | None
    ts: str
    window_s: float
    req_count: int
    error_count: int
    p50_ms: float
    p95_ms: float
    cpu_pct: float
    mem_pct: float
    health_ok: bool
    top_process: dict[str, Any] | None


def _compute_percentiles(durations: list[float]) -> tuple[float, float]:
    if not durations:
        return 0.0, 0.0
    if len(durations) == 1:
        val = round(durations[0], 3)
        return val, val
    p50 = round(statistics.median(durations), 3)
    p95 = round(statistics.quantiles(durations, n=100)[94], 3)
    return p50, p95


def _read_system_stats() -> tuple[float, float, dict[str, Any] | None]:
    cpu_pct = 0.0
    mem_pct = 0.0
    top_process: dict[str, Any] | None = None

    try:
        cpu_pct = round(float(psutil.cpu_percent(interval=None)), 2)
        mem_pct = round(float(psutil.virtual_memory().percent), 2)
    except Exception:
        pass

    try:
        best_cpu = -1.0
        for proc in psutil.process_iter(["pid", "name", "cpu_percent"]):
            try:
                info = proc.info
                pid = info.get("pid")
                proc_cpu = info.get("cpu_percent")
                if not pid or pid <= 0 or proc_cpu is None:
                    continue
                if proc_cpu > best_cpu:
                    best_cpu = float(proc_cpu)
                    top_process = {
                        "name": info.get("name") or "unknown",
                        "pid": int(pid),
                        "cpu_pct": round(best_cpu, 2),
                    }
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                continue
    except Exception:
        top_process = None

    return cpu_pct, mem_pct, top_process


class MetricsCollector:
    """Collects request latencies, error counts, health status, and psutil stats."""

    def __init__(
        self,
        service: str,
        component: str | None = None,
        window_s: float = 5.0,
        on_window: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.service = service
        self.component = component
        self.window_s = float(window_s)
        self._on_window = on_window

        self._lock = threading.Lock()
        self._durations_ms: list[float] = []
        self._error_count = 0
        self._health_ok = True
        self._latest_window: dict[str, Any] | None = None

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        # Warm up psutil CPU counters so the first window reports real values.
        try:
            psutil.cpu_percent(interval=None)
            for proc in psutil.process_iter(["cpu_percent"]):
                try:
                    proc.cpu_percent(interval=None)
                except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                    continue
        except Exception:
            pass

    def record_request(self, duration_ms: float, is_error: bool = False) -> None:
        with self._lock:
            self._durations_ms.append(round(float(duration_ms), 3))
            if is_error:
                self._error_count += 1

    def set_health(self, ok: bool) -> None:
        with self._lock:
            self._health_ok = bool(ok)

    def _build_snapshot(self, reset: bool = True) -> dict[str, Any]:
        with self._lock:
            durations = list(self._durations_ms)
            error_count = self._error_count
            health_ok = self._health_ok
            if reset:
                self._durations_ms.clear()
                self._error_count = 0

        p50_ms, p95_ms = _compute_percentiles(durations)
        cpu_pct, mem_pct, top_process = _read_system_stats()

        window = MetricWindow(
            service=self.service,
            component=self.component,
            ts=datetime.now(timezone.utc).isoformat(),
            window_s=self.window_s,
            req_count=len(durations),
            error_count=error_count,
            p50_ms=p50_ms,
            p95_ms=p95_ms,
            cpu_pct=cpu_pct,
            mem_pct=mem_pct,
            health_ok=health_ok,
            top_process=top_process,
        )
        snapshot = asdict(window)
        if reset:
            with self._lock:
                self._latest_window = snapshot
        return snapshot

    def flush_window(self) -> dict[str, Any]:
        snapshot = self._build_snapshot(reset=True)
        if self._on_window is not None:
            try:
                self._on_window(snapshot)
            except Exception:
                pass
        return snapshot

    def get_latest_window(self) -> dict[str, Any]:
        with self._lock:
            if self._latest_window is not None:
                return dict(self._latest_window)
        return self._build_snapshot(reset=False)

    def _run_loop(self) -> None:
        while not self._stop_event.wait(self.window_s):
            self.flush_window()

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop,
            name="sentinelai-collector",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None


def attach_fastapi_middleware(
    app: Any,
    get_collector: Callable[[], MetricsCollector | None],
) -> Any:
    """Register HTTP timing, error, and /health tracking on a FastAPI/Starlette app."""

    @app.middleware("http")
    async def sentinel_middleware(request: Any, call_next: Callable[[Any], Any]) -> Any:
        collector = get_collector()
        if collector is None:
            return await call_next(request)

        start = time.perf_counter()
        is_health = getattr(request.url, "path", "") == "/health"

        try:
            response = await call_next(request)
        except Exception:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            collector.record_request(elapsed_ms, is_error=True)
            if is_health:
                collector.set_health(False)
            raise

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        status_code = getattr(response, "status_code", 200)
        collector.record_request(elapsed_ms, is_error=(status_code >= 500))
        if is_health:
            collector.set_health(200 <= status_code < 400)
        return response

    return app