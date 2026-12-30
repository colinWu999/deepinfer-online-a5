# SPDX-License-Identifier: Apache-2.0
"""Standard library tests with invented fixtures. No dataset, GPU, driver or credentials needed."""

from __future__ import annotations

import argparse
import ast
import contextlib
import io
import json
import os
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

if __package__:
    from . import real_bench as b
else:
    import real_bench as b


def frame(obj):
    return b"data: " + json.dumps(obj).encode() + b"\r\n\r\n"


def reply(content="fake-private-output\n#### C", reason="stop", cached=6):
    result = b": ping\n\n"
    for fields, last in [
        ({"role": "assistant"}, None),
        ({"content": content}, None),
        ({}, reason),
    ]:
        result += frame(
            {"choices": [{"index": 0, "finish_reason": last, "delta": fields}]}
        )
    usage = {"prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16}
    if cached is not None:
        usage["prompt_tokens_details"] = {"cached_tokens": cached}
    return result + frame({"choices": [], "usage": usage}) + b"data: [DONE]\r\n\r\n"


class Server(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.seen.append((self.path, self.headers.get("Authorization"), data))
        if self.server.code != 200:
            self.send_response(self.server.code)
            self.end_headers()
            self.wfile.write(b"private-error")
            return
        s = reply(reason=self.server.reason)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Content-Length", str(len(s)))
        self.end_headers()
        self.wfile.write(s)


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.host = ThreadingHTTPServer(("127.0.0.1", 0), Server)
        cls.thread = threading.Thread(target=cls.host.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.host.shutdown()
        cls.thread.join()
        cls.host.server_close()

    def setUp(self):
        self.host.code = 200
        self.host.reason = "stop"
        self.host.seen = []
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = Path(tmp.name) / "private.jsonl"
        self.out = Path(tmp.name) / "results.json"
        self.data.write_text(
            "".join(
                json.dumps(
                    {
                        "question": f"fake-private-question {i}",
                        "choices": ["dummy1", "dummy2", "dummy3", "dummy4"],
                        "answer": 2,
                    }
                )
                + "\n"
                for i in range(5)
            ),
            encoding="utf-8",
        )
        self.args = argparse.Namespace(
            timeout=60,
            max_tokens=32,
            model=b.MODEL,
            devices=8,
            mode="accuracy",
            token_based=True,
        )

    def command(self, mode="accuracy", extra=None, expected=0):
        output = io.StringIO()
        args = [
            "run",
            "--dataset",
            "gpqa",
            "--file",
            str(self.data),
            "--port",
            str(self.host.server_port),
            "--limit",
            "3",
            "--mode",
            mode,
            "--concurrency",
            "2",
            "--warmup",
            "2",
            "--output",
            str(self.out),
            "--token-based",
        ] + (extra or [])
        with contextlib.ExitStack() as stack:
            stack.enter_context(
                patch.object(os, "environ", dict(os.environ, DEEPINFER_API_KEY="dummy-secret"))
            )
            stack.enter_context(contextlib.redirect_stdout(output))
            stack.enter_context(contextlib.redirect_stderr(output))
            self.assertEqual(expected, b.main(args))
        raw = self.out.read_text(encoding="utf-8") if self.out.exists() else "{}"
        for secret in [
            "fake-private-output",
            "fake-private-question",
            "dummy-secret",
            "private-error",
            "dummy3",
            "####",
            str(self.data),
        ]:
            self.assertNotIn(secret, raw + output.getvalue())
        return json.loads(raw)

    def test_end_to_end(self):
        result = self.command()
        self.assertTrue(result["ok"])
        self.assertEqual(len(result["warmup"]), 2)
        self.assertEqual(len(self.host.seen), 5)
        for path, auth, row in self.host.seen:
            self.assertEqual(path, b.ENDPOINT)
            self.assertEqual(auth, "Bearer dummy-secret")
            self.assertTrue(row["stream_options"]["include_usage"])
            self.assertEqual(row["thinking"], {"type": "disabled"})
            self.assertEqual(row["max_tokens"], 1024)
            self.assertEqual(row["temperature"], 0)
            self.assertNotIn("answer", row)
        self.assertEqual([r["source_line"] for r in result["requests"]], [1, 2, 3])
        s = result["summary"]
        self.assertEqual(s["accuracy"], 1)
        self.assertEqual(s["extraction_rate"], 1)
        self.assertEqual(s["cache_hit_fraction"], 0.5)
        self.assertEqual(s["prompt_tokens"], 36)
        self.assertEqual(s["completion_tokens"], 12)
        self.assertEqual(s["ttft_samples"], 3)
        self.assertGreaterEqual(s["ttft_p90_ms"], s["ttft_p50_ms"])
        self.assertAlmostEqual(s["total_tps_per_device"] * s["seconds"] * 8, 48)
        self.assertAlmostEqual(s["uncached_input_tps"] * s["seconds"], 18)
        self.assertEqual(s["estimated_tpot_samples"], 3)
        self.assertEqual(s["correct"], 3)

    def test_short_speed_no_accuracy(self):
        self.host.reason = "length"
        result = self.command(mode="speed")
        self.assertEqual(result["summary"]["truncated"], 3)
        self.assertNotIn("accuracy", result["summary"])
        self.assertNotIn("correct", result["requests"][0])
        self.assertEqual(self.host.seen[0][2]["max_tokens"], 32)

    def test_truncated_answers_do_not_score(self):
        self.host.reason = "length"
        report = self.command()
        self.assertEqual(report["summary"]["correct"], 0)
        self.assertEqual(report["summary"]["extracted"], 0)

    def test_refuses_redirect_and_aborts_failed_warmup(self):
        self.host.code = 307
        report = self.command(expected=1)
        self.assertTrue(report["warmup_failed"])
        self.assertFalse(report["requests"])
        self.assertEqual(len(self.host.seen), 2)

    def test_errors_count_without_leak(self):
        self.host.code = 429
        report = self.command(extra=["--warmup", "0"], expected=1)
        self.assertEqual(report["summary"]["accuracy"], 0)
        self.assertEqual(report["summary"]["errors"], {"http_429": 3})
        self.assertIsNone(report["summary"]["cache_hit_fraction"])

    def test_bad_sse(self):
        for data in [
            reply()[:-18],
            reply(cached=13),
            reply(reason="invalid"),
            frame({"error": "private"}),
            reply().replace(b'"total_tokens": 16', b'"total_tokens": 17'),
        ]:
            with self.assertRaises(b.Failure):
                b.parse(io.BytesIO(data), self.args, time.perf_counter())

    def test_unknown_cache(self):
        row, text = b.parse(
            io.BytesIO(reply("", cached=None)), self.args, time.perf_counter()
        )
        self.assertIsNone(row["ttft_ms"])
        self.assertEqual(text, "")
        self.assertIsNone(row["cached_tokens"])
        s = b.summarize(
            [dict(row, ok=True, extracted=False, correct=False, duration_ms=1)],
            1,
            self.args,
        )
        self.assertIsNone(s["cache_hit_fraction"])
        self.assertIsNone(s["uncached_input_tps"])
        self.assertEqual(s["empty_outputs"], 1)

    def test_quantiles(self):
        self.assertEqual(b.quantile([1, 2, 5, 7], 0.5), 3.5)
        self.assertAlmostEqual(b.quantile([1, 2, 5, 7], 0.9), 6.4)

    def test_native_gpqa_choice_shuffle(self):
        native = {
            "Question": "illustrative",
            "Correct Answer": "right",
            "Incorrect Answer 1": "w1",
            "Incorrect Answer 2": "w2",
            "Incorrect Answer 3": "w3",
        }
        s = b.gpqa(native, 4, 42)
        self.assertEqual(s, b.gpqa(native, 4, 42))
        self.assertIn(f"{s.gold}. right", s.prompt)
        with self.assertRaises(b.Failure):
            b.gpqa({**native, "Incorrect Answer 1": "right"}, 4, 42)

    def test_gsm_numeric(self):
        self.assertEqual(b.final_answer("gsm8k", "steps 20\n#### -1,240.00"), -1240)
        for s in ["there were 44 people", "#### 1/2", "#### 1,2", "#### 12\n5"]:
            self.assertIsNone(b.final_answer("gsm8k", s))
        self.assertEqual(b.final_answer("gpqa", "text\n#### b"), "B")
        self.assertIsNone(b.final_answer("gpqa", "A or C"))

    def test_order_and_guards(self):
        a = argparse.Namespace(
            file=self.data, dataset="gpqa", seed=123, limit=0, shuffle=True
        )
        x = b.load_samples(a)
        self.assertEqual(x, b.load_samples(a))
        self.assertEqual(len(x[0]), 5)
        a.limit = 6
        with self.assertRaises(b.Failure):
            b.load_samples(a)
        a.dataset = "gsm8k"
        with self.assertRaises(b.Failure):
            b.load_samples(a)

    def test_fetch_hash_without_network(self):
        fake = patch("urllib.request.urlopen", return_value=io.BytesIO(b"bad"))
        with fake, self.assertRaises(b.Failure):
            b.download(self.out)
        self.assertFalse(self.out.exists())
        with contextlib.ExitStack() as stack:
            stack.enter_context(
                patch("urllib.request.urlopen", return_value=io.BytesIO(b"ok"))
            )
            stack.enter_context(patch.object(b, "GSM_SHA256", b.sha(b"ok")))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            b.download(self.out)
        self.assertEqual(self.out.read_bytes(), b"ok")

    def test_py39_parse(self):
        ast.parse(Path(b.__file__).read_text(encoding="utf-8"), feature_version=(3, 9))


if __name__ == "__main__":
    unittest.main()
