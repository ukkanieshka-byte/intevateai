from __future__ import annotations

from datetime import datetime, timezone
import threading
import httpx


class SentinelClient:
    """Resilient HTTP client for sending telemetry and polling agent commands."""

    def __init__(
        self,
        service: str,
        server_url: str | None = None,
        api_key: str | None = None,
        timeout_s: float = 3.0,
    ) -> None:
        self.service = service
        self.server_url = server_url.rstrip("/") if server_url else None
        self.api_key = api_key
        self.timeout_s = timeout_s
        self._lock = threading.Lock()
        self._http: httpx.Client | None = None
        self.last_status = (
            "standalone mode (no server_url configured)"
            if not self.server_url
            else "initialized"
        )

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["X-Sentinel-Key"] = self.api_key
        return headers

    def _get_http(self) -> httpx.Client:
        with self._lock:
            if self._http is None:
                self._http = httpx.Client(
                    timeout=self.timeout_s,
                    headers=self._headers(),
                )
            return self._http

    def _set_status(self, message: str) -> None:
        ts = datetime.now(timezone.utc).isoformat()
        with self._lock:
            self.last_status = f"{ts} | {message}"

    def send_batch(self, windows: list[dict], logs: list[dict]) -> bool:
        """Send batched metric windows and log entries without ever raising."""
        if not self.server_url:
            self._set_status("skipped send (no server_url configured)")
            return False

        if not windows and not logs:
            return True

        payload = {
            "service": self.service,
            "windows": windows,
            "logs": logs,
        }
        return self.post_json("/api/ingest", payload)

    def get_json(self, path: str, params: dict | None = None) -> dict | list | None:
        """Perform a GET request and return parsed JSON, or None on any failure."""
        if not self.server_url:
            self._set_status(f"skipped GET {path} (no server_url configured)")
            return None

        try:
            response = self._get_http().get(f"{self.server_url}{path}", params=params)
            response.raise_for_status()
            self._set_status(f"GET {path} ok ({response.status_code})")
            return response.json()
        except Exception as exc:
            self._set_status(f"GET {path} failed: {type(exc).__name__}: {exc}")
            return None

    def post_json(self, path: str, payload: dict) -> bool:
        """Perform a POST request with JSON body, swallowing all network errors."""
        if not self.server_url:
            self._set_status(f"skipped POST {path} (no server_url configured)")
            return False

        try:
            response = self._get_http().post(f"{self.server_url}{path}", json=payload)
            response.raise_for_status()
            self._set_status(f"POST {path} ok ({response.status_code})")
            return True
        except Exception as exc:
            self._set_status(f"POST {path} failed: {type(exc).__name__}: {exc}")
            return False

    def close(self) -> None:
        with self._lock:
            if self._http is not None:
                try:
                    self._http.close()
                except Exception:
                    pass
                self._http = None