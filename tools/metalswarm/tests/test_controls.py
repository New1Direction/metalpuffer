"""Exercise the actual HTTP parser and responses in memory, without opening a port."""

import json
import subprocess
import sys
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

from tools.metalswarm.common import MEASURING, REPO, Invalid, lock
from tools.metalswarm.report import done, render, report, snapshot
from tools.metalswarm.server import Handler
from tools.metalswarm.store import Journal


class Exchange:
    def __init__(self, data):
        self.data = data
        self.output = bytearray()

    def makefile(self, *args, **kwargs):
        return BytesIO(self.data)

    def sendall(self, data):
        self.output.extend(data)


class Controls(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.server = SimpleNamespace(root=self.root, hostname="127.0.0.1:8765", token="unit-test-token")
        self.j = Journal(self.root, create=True)
        self.addCleanup(self.j.close)

    def request(
        self, route="/", method="GET", host="127.0.0.1:8765", origin=None, token=None, addr="127.0.0.1"
    ):
        data = f"{method} {route} HTTP/1.1\r\nHost: {host}\r\n"
        if origin:
            data += f"Origin: {origin}\r\n"
        if token:
            data += f"X-MetalSwarm: {token}\r\n"
        wire = Exchange((data + "\r\n").encode())
        Handler(wire, (addr, 32123), self.server)
        headers, body = bytes(wire.output).split(b"\r\n\r\n", 1)
        return int(headers.split()[1]), body

    def test_get_and_static(self):
        code, html = self.request()
        self.assertEqual(code, 200)
        self.assertIn(b"unit-test-token", html)
        code, body = self.request("/api/status")
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(body)["agents"]["credited"], 0)
        self.assertNotIn(b"unit-test-token", body)
        self.assertNotIn(b"unit-test-token", render(snapshot(self.j)))

    def test_csrf_and_rebinding(self):
        for kw in (
            dict(host="attacker.example"),
            dict(addr="192.0.2.1"),
            dict(origin="https://attacker.example"),
        ):
            self.assertEqual(self.request(**kw)[0], 403)
        self.assertEqual(self.request("/api/pause", "POST")[0], 403)
        self.assertEqual(self.request("/api/pause", "GET")[0], 404)
        self.assertEqual(self.request("/api/resume", "POST", token=self.server.token)[0], 403)
        self.assertEqual(
            self.request("/api/stop", "POST", origin="http://127.0.0.1:8765", token="bad")[0], 403
        )
        self.assertEqual(self.j.get("requested"), "run")

    def test_no_snapshot_during_measurements(self):
        from unittest.mock import patch

        self.assertEqual(self.request()[0], 200)
        with (
            lock(MEASURING),
            patch("tools.metalswarm.server.snapshot", side_effect=AssertionError("timing race")),
        ):
            code, payload = self.request("/api/status")
            self.assertEqual(code, 200)
            self.assertTrue(json.loads(payload)["timing"])
            self.assertNotIn(b"unit-test-token", payload)
            self.assertEqual(self.request()[0], 200)

    def test_control_roundtrip(self):
        kw = dict(method="POST", origin="http://127.0.0.1:8765", token=self.server.token)
        for command, desired in (("pause", "pause"), ("resume", "run"), ("stop", "stop")):
            self.assertEqual(self.request("/api/" + command, **kw)[0], 200)
            self.assertEqual(self.j.get("requested"), desired)
        self.assertEqual(self.request("/api/resume", **kw)[0], 409)
        self.assertEqual(self.request("/api/exec", **kw)[0], 404)

    def test_no_html_or_csv_execution(self):
        tag = "</script><script>window.marker=13</script>"
        self.j.set("blocker", tag)
        self.j.log("audit", {"label": tag}, actor="=cmd")
        f = report(self.j)
        self.assertNotIn(tag, (self.root / "dashboard.html").read_text())
        self.assertIn("'=cmd", (f.parent / "events.csv").read_text())
        self.assertEqual(len((f.parent / "final-pairs.csv").read_text().splitlines()), 1)
        with self.assertRaises(Invalid):
            done(self.j)

    def test_validation_does_not_launch(self):
        args = [
            sys.executable,
            "-B",
            "-m",
            "tools.metalswarm",
            "start",
            "--agents",
            "32",
            "--hours",
            "24",
            "--root",
            str(self.root / "never"),
            "--validate-only",
        ]
        result = subprocess.run(args, cwd=REPO, text=True, capture_output=True, timeout=15, check=True)
        self.assertFalse(json.loads(result.stdout)["launched"])
        self.assertFalse((self.root / "never").exists())
        for index, value in ((6, "4"), (8, "1")):
            alternate = args.copy()
            alternate[index] = value
            result = subprocess.run(alternate, cwd=REPO, text=True, capture_output=True, timeout=15)
            self.assertEqual(result.returncode, 2)
