"""Loopback-only dashboard. All controls are authenticated same-origin POSTs."""

from __future__ import annotations

import hmac
import secrets
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .common import MEASURING, Blocked, Invalid, canonical, lock, require
from .report import render, snapshot
from .store import Journal


def prepare_status(server):
    """Serialize a timing-safe fallback while it is still legal to touch the database."""
    with Journal(server.root, readonly=True) as j:
        j.db.execute("BEGIN")
        data = snapshot(j)
    held = data | {"timing": True}
    server.latest = {"/api/status": canonical(held).encode(), "/": render(held, token=server.token)}
    return data


class Handler(BaseHTTPRequestHandler):
    server_version = "MetalSwarm/1"

    def log_message(self, *args):
        pass

    def respond(self, code, content=b"", mime="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; connect-src 'self'; "
            "script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
            "base-uri 'none'; frame-ancestors 'none'; form-action 'none'",
        )
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def approved(self, mutate=False):
        if self.client_address[0] != "127.0.0.1" or self.headers.get_all("Host") != [self.server.hostname]:
            return False
        origin = "http://" + self.server.hostname
        if self.headers.get("Origin", origin) != origin:
            return False
        if not mutate:
            return True
        return (
            self.headers.get_all("Origin") == [origin]
            and self.headers.get("Content-Length", "0") == "0"
            and self.headers.get("Transfer-Encoding") is None
            and hmac.compare_digest(
                self.headers.get("X-MetalSwarm", "").encode(), self.server.token.encode()
            )
        )

    def do_GET(self):
        if not self.approved():
            return self.respond(403)
        if self.path not in ("/", "/api/status"):
            return self.respond(404)
        try:
            with lock(MEASURING):
                data = prepare_status(self.server)
                response = (
                    render(data, token=self.server.token) if self.path == "/" else canonical(data).encode()
                )
        except Blocked:
            ready = getattr(self.server, "latest", None)
            if not ready:
                return self.respond(503)
            response = ready[self.path]
        return self.respond(200, response, "text/html" if self.path == "/" else "application/json")

    def do_POST(self):
        if not self.approved(True):
            return self.respond(403)
        if self.path not in ("/api/pause", "/api/resume", "/api/stop"):
            return self.respond(404)
        try:
            with lock(MEASURING, wait=True), Journal(self.server.root) as j:
                j.request(self.path.split("/")[-1])
        except Invalid as exc:
            return self.respond(409, canonical({"error": str(exc)}).encode())
        self.respond(200, b'{"received":true}')


class LocalServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, root, port):
        require(type(port) is int and 1024 <= port <= 65535, "invalid dashboard port")
        self.root = Path(root)
        self.latest = None
        self.hostname = f"127.0.0.1:{port}"
        self.token = secrets.token_urlsafe(32)
        with lock(MEASURING, wait=True):
            prepare_status(self)
        super().__init__(("127.0.0.1", port), Handler)

    def get_request(self):
        conn, addr = super().get_request()
        conn.settimeout(5)
        return conn, addr

    def start(self):
        threading.Thread(target=self.serve_forever, name="local-status", daemon=True).start()
        return "http://" + self.hostname + "/"

    def close(self):
        self.shutdown()
        self.server_close()
