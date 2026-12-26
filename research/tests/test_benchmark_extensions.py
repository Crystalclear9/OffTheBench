"""Tests for benchmark extensions: MAS role separation, static baseline, prefix/sleep metrics, and replay."""

import asyncio
import http.client
import json
import os
import subprocess
import tempfile
import threading
import unittest
from argparse import Namespace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch
from urllib.parse import quote

from runtime import ROOT
from runtime.opencode import OpenCode
from runtime.report import system_report
from runtime.project import Project
from runtime.sandbox import temp_root
from runtime.team import Team
from runtime.telemetry import samples
from runtime.workload import analyze, topology_metrics
from queries import CASES, CORE_CASES
from scripts.replay import replay_run, run_replay, turn_dependencies


class StubPool:
    async def run(self, script, data, inputs, files=None):
        return dict(
            status="completed",
            stdout=json.dumps({"metrics": {"n": 10}}),
            stderr="",
            export=None,
            elapsed_s=0.01,
            queue_s=0.0,
            exit_code=0,
        )


class StubLibrary:
    def info(self, paper_id):
        if paper_id == "2108.04884":
            return {"id": paper_id, "title": "Folktables", "citation": "[arxiv:2108.04884]"}
        raise KeyError(paper_id)


class BenchmarkExtensions(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=ROOT)
        self.addCleanup(self.tmp.cleanup)
        self.patch = patch("runtime.project.ROOT", Path(self.tmp.name))
        self.patch.start()
        self.addCleanup(self.patch.stop)
        self.p = Project("A01", StubLibrary(), StubPool(), key=b"k" * 32)
        self.addCleanup(self.p.close)

    def test_core_subset(self):
        self.assertEqual(len(CORE_CASES), 18)
        self.assertEqual(len(set(CORE_CASES)), 18)
        self.assertTrue(all(case in CASES for case in CORE_CASES))
        for prefix in ("A", "B", "C"):
            subset = [c for c in CORE_CASES if c.startswith(prefix)]
            self.assertEqual(len(subset), 6)

    async def test_mas_blocks_lead_experiments_and_subagent_delegation(self):
        team = OpenCode(self.p, None)
        team.shared, team.final, team.collaboration = set(), None, "mas"
        with self.assertRaisesRegex(PermissionError, "MAS mode"):
            await team.act("lead", "experiment", dict(name="e", script="pass", inputs=[]))
        # Single and auto modes still allow lead experiments.
        for mode in ("single", "auto"):
            team.collaboration = mode
            res = await team.act("lead", "experiment", dict(name=f"e_{mode}", script="pass", inputs=[]))
            self.assertEqual(res["status"], "completed")
        team.collaboration = "mas"
        self.p.spawn_member("child", "general", "work", [])
        with self.assertRaisesRegex(PermissionError, "Only the lead"):
            await team.dispatch("child", "child", "task_start", dict(resume=False, description="nested"))
        # Rejected subagent task_start must not leave an unclosed task event.
        events = [json.loads(l) for l in (self.p.run / "events.jsonl").read_text().splitlines()]
        self.assertFalse(any(e["event"] == "opencode_task_start" for e in events))

    async def test_static_collaboration_enforces_fixed_topology(self):
        team = OpenCode(self.p, None)
        team.shared, team.final, team.collaboration, team.static_tasks = set(), None, "static", 0
        await team.dispatch("lead", "root", "task_start", dict(resume=False, description="lit"))
        await team.dispatch("lead", "root", "task_start", dict(resume=False, description="exp"))
        with self.assertRaisesRegex(PermissionError, "fixed team of 2"):
            await team.dispatch("lead", "root", "task_start", dict(resume=False, description="third"))
        with self.assertRaisesRegex(PermissionError, "resume"):
            await team.dispatch("lead", "root", "task_start", dict(resume=True, task_id="ses_1", description="again"))
        # Team (live) static mode enforces the same limits.
        live = Team(self.p, None)
        live.collaboration = "static"
        self.p.spawn_member("m1", "lit", "g", [])
        self.p.spawn_member("m2", "exp", "g", [])
        with self.assertRaisesRegex(PermissionError, "fixed team of 2"):
            await live.act("lead", "spawn_member", dict(name="m3", role="r", goal="g", reads=[]))
        with self.assertRaisesRegex(PermissionError, "reopen"):
            await live.act("lead", "reopen_member", dict(name="m1", context="more"))

    def test_otb_tmpdir_creates_and_returns_directory(self):
        custom = Path(self.tmp.name) / "custom_tmp"
        with patch.dict(os.environ, {"OTB_TMPDIR": str(custom)}):
            self.assertEqual(temp_root(), str(custom))
            self.assertTrue(custom.is_dir())
        with patch.dict(os.environ, {"OTB_TMPDIR": ""}):
            self.assertIsNone(temp_root())

    def test_literature_returns_exclude_parallel_readers_and_pagination(self):
        events = [
            dict(event="tool_end", member="analyst", status="completed", at=1),
            dict(event="library", member="reader", action="read", at=2),
            dict(event="library", member="analyst", action="search", at=3),
            dict(event="library", member="analyst", action="read", at=4),
            dict(event="review_complete", member="reviewer", at=5),
            dict(event="library", member="lead", action="info", at=6),
            dict(event="inference_start", member="lead", purpose="compaction"),
            dict(event="compact", member="lead"),
        ]
        topo = topology_metrics(events)
        self.assertEqual(topo["compactions"], 1)
        self.assertEqual(topo["literature_round_trips"]["returns"], 2)
        self.assertEqual(topo["literature_round_trips"]["calls_after_first_experiment"], 4)

    def test_topology_reuse_sleep_and_telemetry_extensions(self):
        base = 1_700_000_000
        events = [
            dict(event="start", member="lead", at=0, time_ns=base * 10**9),
            dict(event="opencode_turn", member="lead", session="s0", turn_id="t0", agent="build", at=1),
            dict(event="opencode_turn", member="c1", session="s1", turn_id="t1", agent="general", at=2),
            dict(event="opencode_turn", member="c2", session="s2", turn_id="t2", agent="general", at=2),
            dict(event="tool_end", member="c1", status="completed", at=5, time_ns=(base + 5) * 10**9),
            dict(event="library", member="c2", action="read", params={"paper_id": "2108.04884"}, at=6),
            dict(event="review_complete", member="reviewer", issues=[{"id": "R1"}], at=10),
            dict(event="invalidate", member="lead", name="exp1", affected=["exp1", "paper.draft"], at=11),
            dict(event="opencode_task_start", member="lead", session="s0", call="k", resume=True, task_id="c1", at=12),
            dict(event="opencode_turn", member="c1", session="s1", turn_id="t3", agent="general", at=13),
            dict(event="research_end", member="lead", research_s=20, time_ns=(base + 20) * 10**9),
        ]
        rows = [
            dict(attempt_id="a0", turn_id="t0", session="s0", status=200, done=True,
                 started_ms=(base + 1) * 1000, elapsed_s=1.0, ttft_s=0.1,
                 system_hash="sysL", block_hashes=["b0", "b1"],
                 usage=dict(prompt_tokens=100, completion_tokens=10, prompt_tokens_details={"cached_tokens": 0})),
            dict(attempt_id="a1", turn_id="t1", session="s1", status=200, done=True,
                 started_ms=(base + 2) * 1000, elapsed_s=2.0, ttft_s=0.1,
                 system_hash="sysC", block_hashes=["s", "b1", "b2", "b3"],
                 usage=dict(prompt_tokens=400, completion_tokens=20, prompt_tokens_details={"cached_tokens": 0})),
            dict(attempt_id="a2", turn_id="t2", session="s2", status=200, done=True,
                 started_ms=(base + 2) * 1000, elapsed_s=2.0, ttft_s=0.1,
                 system_hash="sysC", block_hashes=["s", "b1", "x2", "x3"],
                 usage=dict(prompt_tokens=300, completion_tokens=20, prompt_tokens_details={"cached_tokens": 100})),
            dict(attempt_id="a3", turn_id="t3", session="s1", status=200, done=True,
                 started_ms=(base + 13) * 1000, elapsed_s=2.0, ttft_s=0.5,
                 system_hash="sysC", block_hashes=["s", "b1", "b2", "b3", "b4"],
                 usage=dict(prompt_tokens=500, completion_tokens=20, prompt_tokens_details={"cached_tokens": 200})),
        ]
        lineage = {"exp1": {"depth": 0}, "derived": {"depth": 2}}
        result = analyze(events, rows, lineage=lineage)
        topo = result["topology"]
        self.assertEqual(topo["dag_nodes"], 2)
        self.assertEqual(topo["max_depth"], 2)
        self.assertEqual(topo["invalidations"], 1)
        self.assertEqual(topo["invalidated_nodes"], 2)
        self.assertEqual(topo["rework_type"], "upstream_invalidation")
        self.assertEqual(topo["literature_round_trips"]["papers_after_first_experiment"], 1)

        reuse = result["reuse"]
        self.assertEqual(reuse["prefix_reuse"]["max_shared_system_sessions"], 2)
        self.assertAlmostEqual(reuse["prefix_reuse"]["mean_intra_prefix_share"], 0.8)
        self.assertGreater(reuse["prefix_reuse"]["mean_cross_prefix_share"], 0.0)
        sr = reuse["sleep_resume"]
        self.assertEqual(sr["delegated_sessions"], 2)
        self.assertEqual(sr["resumed_sessions"], 1)
        self.assertEqual(sr["sleeping_never_resumed"], 1)
        ev, = sr["events"]
        self.assertEqual(ev["sleep_s"], 9.0)
        self.assertEqual(ev["expected_reusable_share"], 0.8)
        self.assertEqual(ev["actual_cached_share"], 0.4)
        self.assertEqual(ev["estimated_evicted_tokens"], 200)
        ws = reuse["working_set"]
        self.assertEqual(ws["peak_total_prompt_tokens"], 900)
        self.assertEqual(ws["sleeping_resumed_token_s"], 3600.0)
        # c2 ended at t=4s (300 tokens) and slept 16s until t=20s; c1 ended at t=15s (500 tokens) and slept 5s.
        self.assertEqual(ws["sleeping_wasted_token_s"], 300 * 16 + 500 * 5)

        report_text = "\n".join(system_report(result))
        self.assertIn("upstream_invalidation", report_text)
        self.assertIn("未再唤醒 1 个", report_text)

        row, = samples([
            "1700000000", "40000, 50",
            "sglang:hicache_hit_rate 0.42",
            "vllm:prefix_cache_hits 1200",
            "vllm:prefix_cache_queries 2000",
        ])
        self.assertEqual(row["hicache_hit_rate"], 0.42)
        self.assertEqual(row["prefix_cache_hits"], 1200.0)
        self.assertEqual(row["prefix_cache_queries"], 2000.0)

        # A failed first attempt on resume must not consume the resume attribution before the retry succeeds.
        retry_events = [
            dict(event="inference_start", member="c1", request="r1"),
            dict(event="reopen_member", member="c1"),
            dict(event="inference_start", member="c1", request="r2_fail"),
            dict(event="inference_start", member="c1", request="r2_ok"),
            dict(event="research_end", member="lead", research_s=10, time_ns=(base + 10) * 10**9),
        ]
        retry_rows = [
            dict(attempt_id="a1", request_id="r1", member="c1", status=200, done=True,
                 started_ms=(base + 1) * 1000, elapsed_s=1.0, usage=dict(prompt_tokens=100)),
            dict(attempt_id="a2", request_id="r2_fail", member="c1", status=500, done=False,
                 started_ms=(base + 5) * 1000, elapsed_s=0.5),
            dict(attempt_id="a3", request_id="r2_ok", member="c1", status=200, done=True,
                 started_ms=(base + 6) * 1000, elapsed_s=1.0, usage=dict(prompt_tokens=150)),
        ]
        res = analyze(retry_events, retry_rows)
        self.assertEqual(res["reuse"]["sleep_resume"]["resumed_sessions"], 1)
        self.assertEqual(res["reuse"]["sleep_resume"]["events"][0]["sleep_s"], 4.0)


class ReplayAndTraceProxy(unittest.IsolatedAsyncioTestCase):
    async def test_replay_joins_parallel_children_and_review_under_changed_latency(self):
        def turn(member, uid):
            return dict(event="opencode_turn", member=member, session=member, turn_id=uid)

        events = [
            turn("lead", "dispatch"),
            dict(event="opencode_task_start", member="lead", call="x"),
            dict(event="opencode_task_start", member="lead", call="y"),
            turn("a", "a1"), turn("b", "b1"),
            dict(event="opencode_task_end", member="lead", call="y", task_id="b"),
            dict(event="opencode_task_end", member="lead", call="x", task_id="a"),
            turn("lead", "draft"),
            dict(event="inference_start", member="reviewer", request="r", turn_id="draft"),
            dict(event="review_complete", member="reviewer"),
            turn("lead", "revise"),
            dict(event="opencode_task_start", member="lead", call="z", task_id="a", resume=True),
            turn("a", "a2"),
            dict(event="tool_obsolete", member="a", time_ns=9_000_000, elapsed_s=0.001),
            dict(event="opencode_task_end", member="lead", call="z", task_id="a"),
            turn("lead", "submit"),
            dict(event="evaluation_start"),
            dict(event="inference_start", member="judge", request="offline"),
        ]
        self.assertEqual(turn_dependencies(events), {
            "a1": {"dispatch"}, "b1": {"dispatch"}, "draft": {"a1", "b1"},
            "r": {"draft"}, "revise": {"r"}, "a2": {"revise"}, "submit": {"a2"},
        })
        rows = [dict(member=e["member"], request_id=key, attempt_id=key, started_ms=i, elapsed_s=0.001)
                for i, e in enumerate(events) if (key := e.get("request") or e.get("turn_id"))]
        finished, siblings = set(), set()
        both = asyncio.Event()

        async def send(service, row, **kwargs):
            key = row["attempt_id"]
            if key in ("a1", "b1"):
                self.assertIn("dispatch", finished)
                siblings.add(key)
                if len(siblings) == 2:
                    both.set()
                await both.wait()
            if key == "draft":
                self.assertTrue({"a1", "b1"} <= finished)
            if key == "revise":
                self.assertIn("r", finished)
            if key == "submit":
                self.assertIn("a2", finished)
            await asyncio.sleep(0.012 if key != "b1" else 0)
            finished.add(key)
            return key

        with tempfile.TemporaryDirectory() as tmp, patch("scripts.replay.send_recorded", send):
            root = Path(tmp)
            (root / "events.jsonl").write_text("\n".join(map(json.dumps, events)))
            result = await asyncio.wait_for(replay_run(root, {}, rows, None, None, tools_mode="exec"), 2)
        self.assertNotIn("offline", finished)
        self.assertEqual(len(finished), 8)
        tool, = result["tools"]
        self.assertEqual((tool["mode"], tool["event"]), ("sleep_fallback", "tool_obsolete"))

    async def test_trace_decodes_unicode_headers_fingerprints_and_replays(self):
        received = []
        headers = []

        class Upstream(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                received.append(body)
                headers.append(self.headers)
                n_out = body.get("max_tokens") or 4
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                part = dict(
                    id="chatcmpl-1",
                    choices=[dict(index=0, delta={"reasoning": "ok"}, finish_reason="stop")],
                    usage=dict(
                        prompt_tokens=30,
                        completion_tokens=n_out,
                        prompt_tokens_details={"cached_tokens": 15},
                    ),
                )
                self.wfile.write(f"data: {json.dumps(part)}\n\ndata: [DONE]\n\n".encode())

        with tempfile.TemporaryDirectory() as tmp, ThreadingHTTPServer(("127.0.0.1", 0), Upstream) as srv:
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            trace_path = Path(tmp) / "requests.jsonl"
            bodies_path = Path(tmp) / "bodies.jsonl"
            env = {**os.environ, "OTB_RECORD_BODIES": str(bodies_path)}
            with subprocess.Popen(
                ["node", str(ROOT / "scripts/trace.mjs"), "0",
                 f"http://127.0.0.1:{srv.server_port}", str(trace_path)],
                stdout=subprocess.PIPE, text=True, env=env,
            ) as proxy:
                try:
                    port = int(proxy.stdout.readline())
                    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                    payload = json.dumps({
                        "model": "demo",
                        "temperature": 0, "seed": 77, "tool_choice": "auto",
                        "chat_template_kwargs": {"enable_thinking": True},
                        "messages": [
                            {"role": "system", "content": "SECRET_PROMPT_TEXT"},
                            {"role": "user", "content": "hello"},
                        ],
                    }).encode()
                    conn.request("POST", "/v1/chat/completions", payload, {
                        "Content-Type": "application/json",
                        "Authorization": "Bearer super-secret-key",
                        "X-Request-Id": "req-1",
                        "X-OTB-Run": "run001",
                        "X-OTB-Member": quote("数据分析师", safe=""),
                        "X-OTB-Role": quote("data analyst", safe=""),
                    })
                    with conn.getresponse() as resp:
                        resp.read()
                    conn.close()
                    # Wait briefly for proxy close callback to flush logs before SIGTERM.
                    for _ in range(50):
                        if trace_path.exists() and trace_path.stat().st_size and bodies_path.exists() and bodies_path.stat().st_size:
                            break
                        await asyncio.sleep(0.02)
                finally:
                    proxy.terminate()
                    proxy.wait(timeout=5)
            row = json.loads(trace_path.read_text())
            self.assertEqual(row["member"], "数据分析师")
            self.assertEqual(row["role"], "data analyst")
            self.assertIn("system_hash", row)
            self.assertEqual(len(row["msg_hashes"]), 2)
            self.assertTrue(row["block_hashes"])
            # Main trace must never contain prompt text or credentials.
            self.assertNotIn("SECRET_PROMPT_TEXT", trace_path.read_text())
            self.assertNotIn("super-secret-key", trace_path.read_text())
            # Recorded body file must also exclude credentials.
            self.assertNotIn("super-secret-key", bodies_path.read_text())
            recorded = json.loads(bodies_path.read_text())
            self.assertEqual(recorded["member"], "数据分析师")

            # Build two synthetic runs (1 accepted, 1 timeout) and test dual-track replay.
            for rid, status in (("run001", "accepted"), ("run002", "timeout")):
                rdir = Path(tmp) / rid
                rdir.mkdir()
                (rdir / "summary.json").write_text(json.dumps(dict(id=rid, instance="A01", status=status)))
                (rdir / "events.jsonl").write_text(json.dumps(dict(event="inference_start", member="数据分析师", request="req-1")) + "\n")
            # Duplicate body record for run002
            with bodies_path.open("a") as f:
                f.write(json.dumps({**recorded, "run": "run002", "attempt_id": "att-2"}) + "\n")

            args_all = Namespace(
                runs=[Path(tmp) / "run001", Path(tmp) / "run002"],
                bodies=[bodies_path],
                track="all",
                tools="sleep",
                base_url=f"http://127.0.0.1:{srv.server_port}/v1",
                model="demo",
                arrival_interval=0.0,
                slots=1,
                cpu_threads=2,
                memory_gib=4,
                no_ignore_eos=False,
                output=Path(tmp) / "replay_all.json",
            )
            self.assertIsNotNone(row["ttft_s"])
            with patch.dict(os.environ, OTB_GENERATION='{"top_p":0.8,"temperature":1}'):
                rep_all = await run_replay(args_all)
            self.assertEqual(received[-1]["top_p"], 0.8)
            self.assertEqual(received[-1]["temperature"], 0)
            self.assertEqual(received[-1]["seed"], 77)
            self.assertEqual(received[-1]["tool_choice"], "auto")
            self.assertTrue(received[-1]["chat_template_kwargs"]["enable_thinking"])
            self.assertEqual(headers[-1]["X-OTB-Member"], quote("数据分析师", safe=""))
            self.assertEqual(rep_all["ttft_s"]["n"], 2)
            self.assertEqual(rep_all["runs_replayed"], 2)
            self.assertEqual(rep_all["succeeded"], 2)
            self.assertEqual(rep_all["l1_exact_rate"], 1.0)
            self.assertEqual(rep_all["cached_input_share"], 0.5)
            self.assertTrue(received[-1]["ignore_eos"])

            args_ok = Namespace(**{**vars(args_all), "track": "success", "output": None})
            rep_ok = await run_replay(args_ok)
            self.assertEqual(rep_ok["runs_replayed"], 1)
            srv.shutdown()
