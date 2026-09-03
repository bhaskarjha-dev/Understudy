"""Lightweight HTTP /healthz and /readyz probe server for C7 container compliance."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class HealthState:
    """Thread-safe container readiness and liveness state."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.alive = True
        self.ready = False
        self.details: dict[str, object] = {"simulation_only": True}

    def set_ready(self, ready: bool, **details: object) -> None:
        with self._lock:
            self.ready = ready
            self.details.update(details)

    def snapshot(self) -> tuple[bool, bool, dict[str, object]]:
        with self._lock:
            return self.alive, self.ready, dict(self.details)


def start_health_server(port: int, state: HealthState) -> ThreadingHTTPServer:
    """Start non-blocking daemon HTTP server exposing /healthz and /readyz."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            _ = (format, args)

        def do_GET(self) -> None:
            alive, ready, details = state.snapshot()
            if self.path == "/healthz":
                code = 200 if alive else 503
                body = json.dumps({"status": "ok" if alive else "down", **details}).encode("utf-8")
            elif self.path == "/readyz":
                code = 200 if ready else 503
                body = json.dumps({"status": "ready" if ready else "starting", **details}).encode(
                    "utf-8"
                )
            else:
                code = 404
                body = b'{"error":"not_found"}'
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True, name="healthz-http")
    thread.start()
    return server
