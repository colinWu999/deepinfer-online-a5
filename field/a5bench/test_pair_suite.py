# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

if __package__:
    from . import pair_suite as ps
else:
    import pair_suite as ps


class Proxy(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def answer(self, data, kind="application/json", identity=None):
        self.send_response(200)
        if identity is not None:
            self.send_header("X-DeepInfer-Deployment", identity)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/ready":
            self.server.probes += 1
            identity = (
                "a" if self.server.probes == 1 or not self.server.restart else "b"
            )
            self.answer(b'{"status":"ready"}', identity=identity * 64)
        elif self.path == "/v1/models":
            self.answer(json.dumps({"data": [{"id": ps.b.MODEL}]}).encode())
        else:
            self.answer(
                "\n".join(
                    f'deepinfer_rank{{field="inflight",rank="{rank}",role="{role}"}} 0.0'
                    for role in self.server.roles
                    for rank in range(8)
                ).encode(),
                "text/plain",
            )

    def do_POST(self):
        row = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.paths.append(self.path)
        if self.path == "/v1/completions":
            n = len(row["prompt"])
            cached = ps.SHARED if row["prompt"][0] == 4001 else 0
            delta = {"text": "demo"}
        else:
            n = 10
            cached = 4
            delta = {"delta": {"content": "dummy answer\n#### 321"}}
        usage = {
            "prompt_tokens": n,
            "completion_tokens": 2,
            "total_tokens": n + 2,
            "prompt_tokens_details": {"cached_tokens": cached},
        }
        if self.server.partial_cache and n == ps.N:
            if cached:
                usage["prompt_tokens_details"]["cached_tokens"] = 65536
            else:
                del usage["prompt_tokens_details"]
        data = [
            {"choices": [{"index": 0, **delta, "finish_reason": "stop"}]},
            {"choices": [], "usage": usage},
        ]
        self.answer(
            b"".join(b"data: " + json.dumps(x).encode() + b"\n\n" for x in data)
            + b"data: [DONE]\n\n",
            "text/event-stream",
        )


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.host = ThreadingHTTPServer(("127.0.0.1", 0), Proxy)
        cls.thread = threading.Thread(target=cls.host.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.host.shutdown()
        cls.thread.join()
        cls.host.server_close()

    def setUp(self):
        self.host.roles = ["prefill", "decode"]
        self.host.paths = []
        self.host.partial_cache = False
        self.host.probes = 0
        self.host.restart = False
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.output = root / "paired"
        self.file = root / "test.jsonl"
        self.file.write_text(
            '{"question":"dummy private question","answer":"#### 321"}\n' * 1319,
            encoding="utf-8",
        )
        self.cfg = root / "pair.json"

    def call(self, code=0, *, long=False, **extra):
        config = {
            "profile": "long" if long else "safe",
            "transport": "hccl",
            "secret": "private-secret",
            "api_port": self.host.server_port,
            "dp": 8,
            **extra,
        }
        self.cfg.write_text(json.dumps(config), encoding="utf-8")
        argv = [
            "--file",
            str(self.file),
            "--config",
            str(self.cfg),
            "--output-dir",
            str(self.output),
            "--speed-limit",
            "3",
            "--accuracy-limit",
            "4",
            "--warmup",
            "1",
            "--concurrency",
            "2",
            "--accuracy-concurrency",
            "2",
        ]
        if long:
            argv += [
                "--include-98k",
                "--long-requests",
                "2",
                "--long-concurrency",
                "2",
                "--long-warmup",
                "8",
            ]
        with contextlib.ExitStack() as stack:
            stack.enter_context(
                patch.object(ps.b, "GSM_SHA256", ps.b.sha(self.file.read_bytes()))
            )
            stack.enter_context(
                patch.object(os, "environ", dict(os.environ, DEEPINFER_API_KEY="private-key"))
            )
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
            self.assertEqual(ps.main(argv), code)
        if code == 2:
            self.assertFalse(self.output.exists())
            return
        raw = (self.output / "report.json").read_text(encoding="utf-8")
        md = (self.output / "report.md").read_text(encoding="utf-8")
        for value in [
            "private-secret",
            "private-key",
            "dummy private question",
            "dummy answer",
            "#### 321",
        ]:
            self.assertNotIn(value, raw + md)
        return json.loads(raw), md

    def test_real_only(self):
        report, md = self.call()
        self.assertEqual(len(report["cases"]), 2)
        self.assertEqual(self.host.paths, ["/v1/chat/completions"] * 9)
        self.assertIn("40.000%", md)
        self.assertIn("TTFT P90", md)
        s = report["cases"][1]["summary"]
        self.assertEqual(s["accuracy"], 1)
        self.assertAlmostEqual(s["total_tps_per_device"] * s["seconds"], 4 * 12 / 16)

    def test_long(self):
        r, md = self.call(long=True)
        self.assertEqual(len(r["cases"]), 4)
        self.assertIn("96.939%", md)
        low, high = r["cases"][-2:]
        self.assertEqual(low["summary"]["cache_hit_fraction"], 0)
        self.assertAlmostEqual(high["summary"]["cache_hit_fraction"], 95 / 98)
        self.assertEqual(high["summary"]["prompt_tokens"], 2 * 100352)
        self.assertEqual(high["summary"]["cached_tokens"], 2 * 97280)
        self.assertEqual(high["summary"]["completion_tokens"], 4)
        self.assertEqual(high["summary"]["multi_token_requests"], 2)
        self.assertTrue(high["summary"]["cache_all_at_target"])
        self.assertTrue(low["summary"]["cache_all_at_target"])
        self.assertEqual(high["summary"]["cache_matched_requests"], 2)
        self.assertEqual(self.host.paths.count("/v1/completions"), 20)

    def test_warmup_shortfall_and_missing_usage(self):
        self.host.partial_cache = True
        r, md = self.call(long=True)
        low, high = (case["summary"] for case in r["cases"][-2:])
        self.assertIsNone(low["cache_hit_fraction"])
        self.assertIsNone(low["cache_all_at_target"])
        self.assertFalse(high["cache_all_at_target"])
        self.assertEqual(high["cache_matched_requests"], 0)
        self.assertAlmostEqual(high["cache_hit_fraction"], 65536 / 100352)
        self.assertIn("偏离目标", md)

    def test_restart_rejected(self):
        self.host.restart = True
        r, _ = self.call(1)
        self.assertEqual(r["error"], "peer_restarted")
        self.assertEqual(len(r["cases"]), 1)

    def test_wrong_topology(self):
        self.host.roles = ["normal"]
        r, _ = self.call(1)
        self.assertFalse(self.host.paths)
        self.assertFalse(r["ok"])

    def test_missing_decoder(self):
        self.host.roles = ["prefill"]
        self.call(1)
        self.assertFalse(self.host.paths)

    def test_configuration_guards(self):
        self.call(2, long=True, profile="safe")
        self.call(2, fixture=True)
        self.call(2, dp=4)
        self.assertFalse(self.host.paths)

    def test_shared_boundary(self):
        a = argparse.Namespace(seed=43, model=ps.b.MODEL, long_tokens=4)
        for shared in [0, ps.SHARED]:
            x, y = [
                json.loads(ps.synthetic_body(a, shared, i))["prompt"] for i in range(2)
            ]
            self.assertEqual(len(x), ps.N)
            self.assertEqual(x[:shared], y[:shared])
            self.assertNotEqual(x[shared], y[shared])


if __name__ == "__main__":
    unittest.main()
