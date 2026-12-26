"""Exercise the full CLI against a loopback SSE service with scripted responses."""

import io
import json
import os
import runpy
import tempfile
import threading
import unittest
from argparse import Namespace
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from runtime import ROOT
from runtime.adapter import ChatCompletions
from queries import CASES

COUNT = """
import json, os
with open(os.environ['OTB_DATA']) as data:
    n = sum(1 for row in data) - 1
print(json.dumps({'metrics': {'n': n}}))
"""


def action(member, messages):
    if member == "reviewer":
        return {} if len(messages) == 2 else {"issues": []}
    if member == "judge":
        # Exercise the correction turn in the independent judge session.
        if len(messages) == 2:
            return {"supported": True}
        return {"supported": True, "closure": {}, "mechanism": "undetermined"}
    if len(messages) == 2:
        return "incomplete JSON"
    artifacts = {}
    for msg in messages[1::2]:
        artifacts.update(json.loads(msg["content"])["artifacts"])
    if "sample" not in artifacts:
        return dict(
            tool="experiment", args=dict(name="sample", script=COUNT, inputs=[])
        )
    rid = artifacts["sample"]["receipt"]
    paper = dict(
        manuscript_markdown=f"The sample includes [[{rid}:n]] rows [arxiv:2108.04884].",
    )
    if "review" not in artifacts:
        return dict(tool="review", args=paper)
    return dict(tool="submit", args=dict(**paper, responses={}))


class Loopback(ThreadingHTTPServer):
    # Admission for the whole batch, including concurrent review and correction turns.
    request_queue_size = 2 * len(CASES)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        roles = [m["role"] for m in body["messages"]]
        if roles != ["system", "user"] + ["assistant", "user"] * (len(roles) // 2 - 1):
            self.send_error(400, "Expected alternating user and assistant turns")
            return
        answer = action(self.headers["X-OTB-Member"], body["messages"])
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        part = dict(
            choices=[
                dict(
                    delta={
                        "content": answer
                        if isinstance(answer, str)
                        else json.dumps(answer)
                    }
                )
            ]
        )
        self.wfile.write(f"data: {json.dumps(part)}\n\ndata: [DONE]\n\n".encode())


class Services(unittest.IsolatedAsyncioTestCase):
    async def test_separate_services_and_credentials(self):
        from runtime.__main__ import validate_formal

        args = Namespace(opencode=True, live=False, collaboration="mas", trace=["requests"])
        env = dict(OTB_BASE_URL="http://localhost:8000/v1", OTB_MODEL="research",
                   OTB_METADATA="1", OTB_API_KEY="private", OTB_ABORT_URL="http://localhost:8000/abort")
        with patch.dict(os.environ, env, clear=True):
            with self.assertRaisesRegex(ValueError, "OTB_JUDGE_MODEL"):
                validate_formal(args)
            validate_formal(Namespace(**vars(args), allow_same_judge=True))
            with patch.dict(os.environ, OTB_JUDGE_MODEL="research", OTB_JUDGE_BASE_URL="http://127.0.0.1:8000/v1/"):
                with self.assertRaisesRegex(ValueError, "allow-same-judge"):
                    validate_formal(args)
            with patch.dict(os.environ, OTB_JUDGE_MODEL="other"):
                validate_formal(args)
            with patch.dict(os.environ, OTB_JUDGE_BASE_URL="http://localhost:8030/v1"):
                validate_formal(args)
            for role in ("reviewer", "judge"):
                service = ChatCompletions.from_env(role)
                self.addAsyncCleanup(service.client.aclose)
                self.assertEqual(service.model, "research")
                self.assertEqual(service.client.base_url.port, 8000)
            with self.assertRaisesRegex(ValueError, "trace"):
                validate_formal(Namespace(**{**vars(args), "trace": None}))
            with self.assertRaisesRegex(ValueError, "mas"):
                validate_formal(Namespace(**{**vars(args), "collaboration": "single"}))
            os.environ.update(OTB_REVIEWER_BASE_URL="http://127.0.0.1:8000/another",
                              OTB_REVIEWER_MODEL="review", OTB_JUDGE_MODEL="judge",
                              OTB_JUDGE_BASE_URL="http://localhost:8020/v1")
            validate_formal(args)
            os.environ["OTB_REVIEWER_BASE_URL"] = "http://localhost:8010/v1"
            validate_formal(args)
            for role, port in [("reviewer", 8010), ("judge", 8020)]:
                service = ChatCompletions.from_env(role)
                self.addAsyncCleanup(service.client.aclose)
                self.assertEqual(service.client.base_url.port, port)
                self.assertEqual(service.model, os.environ["OTB_" + role.upper() + "_MODEL"])
                self.assertNotIn("Authorization", service.client.headers)
                self.assertIsNone(service.abort_url)


class LiveCLI(unittest.TestCase):
    def test_formal_exit_follows_scientific_status_with_missing_or_serial_trace(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        run = root / "runs" / "trial"
        run.mkdir(parents=True)
        (run / "events.jsonl").write_text("")
        env = dict(OTB_BASE_URL="http://localhost:8000/v1", OTB_MODEL="team",
                   OTB_JUDGE_MODEL="judge", OTB_METADATA="1")
        argv = ["runtime", "--live", "--formal", "--case", "B13-V1", "--trace", "requests.jsonl"]
        for status, missing in [("accepted", False), ("accepted", True), ("timeout", False)]:
            record = dict(id=run.name, instance="B13-V1", mode="agent", track="controlled",
                          audit="sample", data_scale="short", status=status,
                          collaboration=dict(policy="mas", required=2))
            with (
                self.subTest(status=status, missing=missing),
                patch("runtime.ROOT", root), patch("runtime.report.ROOT", root),
                patch("runtime.library.Library"), patch("runtime.batch.run_batch", return_value=[record]),
                patch("runtime.workload.from_trace") as trace,
                patch.dict(os.environ, env, clear=True), patch("sys.argv", argv),
                redirect_stdout(io.StringIO()),
            ):
                if missing:
                    trace.side_effect = ValueError("no requests")
                else:
                    trace.return_value = dict(collaboration=dict(peak_sessions=1, overlap_s=0),
                                              preflight_input_share=None)
                if status == "timeout":
                    with self.assertRaises(SystemExit) as exc:
                        runpy.run_module("runtime", run_name="__main__")
                    self.assertNotEqual(exc.exception.code, 0)
                else:
                    runpy.run_module("runtime", run_name="__main__")
                saved = json.loads((run / "summary.json").read_text())
                self.assertEqual(saved["status"], status)
                self.assertNotIn("workload_gate", saved)
                self.assertEqual("workload_error" in saved, missing)
                self.assertEqual(saved["collaboration"].get("overlap_s"), None if missing else 0)

    def test_default_validation_skips_judge_and_replay(self):
        with patch("runtime.assessment.replay") as replay:
            records, runs = self.run_live("--case", "A01")
            replay.assert_not_awaited()
        record, = records
        self.assertEqual(record["audit"], "quick")
        self.assertEqual(record["status"], "validated")
        self.assertNotIn("judge", record["models"])
        self.assertEqual(record["usage"]["calls"], {"team": 4, "review": 2, "judge": 0})
        result = json.loads((runs / record["id"] / "assessment.json").read_text())
        self.assertIsNone(result["accepted"])
        self.assertEqual(result["integrity"]["reruns"], {})
        report = (runs / (record["id"] + ".md")).read_text()
        self.assertIn("轻量校验", report)
        self.assertNotIn("累计有效交付", report)

    def test_telemetry_error_preserves_the_batch_and_later_observations(self):
        samples = dict(scope="service", samples=0, metrics={})
        readings = [ValueError("missing online window"), OSError("log unavailable")]
        readings.extend([samples] * (len(CASES) - len(readings)))
        with patch("runtime.telemetry.read_telemetry", side_effect=readings):
            records, runs = self.run_live("--case", "all", "--telemetry", "sample.log")
        self.assertEqual([r["instance"] for r in records], list(CASES))
        self.assertTrue(all(r["status"] == "validated" for r in records))
        for r, message in zip(records[:2], ["missing online window", "log unavailable"], strict=True):
            summary = json.loads((runs / r["id"] / "summary.json").read_text())
            self.assertEqual(summary["telemetry_error"], message)
            self.assertNotIn("telemetry", summary)
        self.assertEqual(json.loads((runs / records[-1]["id"] / "telemetry.json").read_text()), samples)
        self.assertIn("服务采样不可用", (runs / "README.md").read_text())

    def test_repeated_case_uses_independent_projects(self):
        records, _ = self.run_live("--case", "A01", "--case", "A01", "--evaluation-timeout", "30")
        self.assertEqual([r["instance"] for r in records], ["A01", "A01"])
        self.assertNotEqual(records[0]["id"], records[1]["id"])
        self.assertTrue(all(r["evaluation_timeout_s"] == 30 and r["deadline_s"] is None for r in records))

    def run_live(self, *flags):
        # Put the generated runs and signing key in a separate temporary project.
        path = Path(self.enterContext(tempfile.TemporaryDirectory(dir=ROOT)))
        with Loopback(("127.0.0.1", 0), Handler) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            env = dict(
                OTB_BASE_URL=f"http://127.0.0.1:{server.server_port}/v1",
                OTB_MODEL="scripted",
                # Old per-role settings must not divert the in-scene review.
                OTB_REVIEWER_BASE_URL="http://127.0.0.1:1/v1",
                OTB_REVIEWER_MODEL="unused",
                OTB_METADATA="1",
                OTB_STREAM="1",
                OTB_JSON="1",
                OTB_API_KEY="",
                OTB_ABORT_URL="",
            )
            argv = [
                "runtime",
                "--live", *flags,
                "--collaboration", "single",
                "--cpu-threads", "2",
                "--memory-gib", "9",
            ]
            try:
                with (
                    patch("runtime.project.ROOT", path),
                    # Keep worker assets at their real location even when this test runs alone.
                    patch("runtime.sandbox.ROOT", ROOT),
                    patch("runtime.ROOT", path),
                    patch("runtime.report.ROOT", path),
                    patch.dict(os.environ, env),
                    patch("sys.argv", argv),
                    redirect_stdout(io.StringIO()) as output,
                ):
                    runpy.run_module("runtime", run_name="__main__")
            finally:
                server.shutdown()
                thread.join()
            records = [json.loads(line) for line in output.getvalue().splitlines()]
            return records, path / "runs"

    def test_all_instances_over_loopback(self):
        records, runs = self.run_live("--case", "all", "--full-audit", "--audit-slots", "2")
        self.assertIn("终审与全量复跑", (runs / "README.md").read_text())
        self.assertEqual([r["instance"] for r in records], list(CASES))
        for r in records:
            self.assertEqual(r["sandbox"]["online"]["memory_gib"], 9)
            self.assertEqual(r["sandbox"]["offline"], dict(r["sandbox"]["online"], slots=2))
            self.assertEqual(r["status"], "accepted")
            self.assertEqual(r["mode"], "agent")
            self.assertTrue(r["uses_team_url"]["reviewer"])
            self.assertEqual(r["models"]["reviewer"], r["models"]["team"])
            self.assertEqual(
                r["usage"]["calls"], {"team": 4, "review": 2, "judge": 2}
            )
            self.assertEqual(r["usage"]["experiments"], 1)
            self.assertIsNone(r["deadline_s"])
            events = (runs / r["id"] / "events.jsonl").read_text()
            calls = [
                e
                for e in map(json.loads, events.splitlines())
                if e["event"] == "inference_end"
            ]
            self.assertEqual(len(calls), 7)
            self.assertEqual(events.count('"event": "inference_start"'), 8)
            self.assertTrue(all("ttft_s" in e["usage"] for e in calls))
