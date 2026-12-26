"""Check streamed cancellation at the client and inference boundaries."""

import http.client
import json
import subprocess
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from runtime import ROOT
from runtime.report import delivery_summary, system_report
from runtime.telemetry import align, samples
from runtime.workload import analyze, from_trace, sandbox_metrics


class Workload(unittest.TestCase):
    def test_sandbox_usage_includes_discarded_work_once(self):
        events = [
            dict(event="tool_end", status="completed", name="split", cpu_s=2, peak_rss_kib=200),
            dict(event="invalidate", affected=["split"]),
            dict(event="tool_obsolete", cpu_s=3, peak_rss_kib=350),
            dict(event="tool_cancelled", cpu_s=1, peak_rss_kib=300, script_s=0.2),
            dict(event="tool_cancelled", queue_s=1),
            dict(event="evaluation_start"),
            dict(event="tool_end", status="completed", cpu_s=8, peak_rss_kib=900),
        ]
        metrics = sandbox_metrics(events)
        self.assertEqual(metrics["total"]["cpu_s"], 6)
        self.assertEqual(metrics["total"]["peak_rss_kib"], 350)
        self.assertEqual(metrics["cancelled"]["count"], 2)
        self.assertEqual(metrics["cancelled"]["measured"], 1)
        self.assertEqual(metrics["obsolete"]["cpu_s"], 5)
        self.assertEqual(metrics["failed"], 0)

    def test_exploration_consumes_slots_without_a_failed_measurement(self):
        usage = sandbox_metrics([
            dict(event="tool_end", status="explored", cpu_s=.2, peak_rss_kib=100),
            dict(event="tool_end", status="invalid_output", cpu_s=.4, peak_rss_kib=110),
            dict(event="tool_end", status="completed", cpu_s=.4, peak_rss_kib=150),
        ])
        self.assertEqual(usage["total"]["cpu_s"], 1)
        self.assertEqual(usage["explored"]["cpu_s"], .2)
        self.assertEqual(usage["failure_share"], 1/3)

    def test_online_wall_time_counts_parallel_calls_once(self):
        base = 1_700_000_000
        def event(kind, t, **kw):
            return dict(event=kind, member="lead", time_ns=(base + t)*10**9, **kw)
        events = [
            event("inference_start", 0, request="a"),
            event("inference_start", 1, request="b"),
            event("tool_start", 2), event("tool_start", 3),
            event("tool_end", 5, status="completed"), event("tool_end", 6, status="failed"),
            event("research_end", 8, research_s=8),
            dict(event="inference_start", member="judge", request="j"),
        ]
        rows = [dict(attempt_id=k, request_id=k, started_ms=(base+t)*1000, elapsed_s=3,
                     done=True, status=200, usage=dict(prompt_tokens=20, completion_tokens=8,
                                                    prompt_tokens_details=dict(cached_tokens=5)))
                for k, t in [("a", 0), ("b", 1), ("j", 8)]]
        data = analyze(events, rows)
        window = data["online_window"]
        self.assertEqual(window["in_flight_s"], dict(request_only=2, experiment_only=2, both=2, neither=2))
        self.assertEqual(window["output_tokens_per_s"], 2)
        self.assertEqual(window["uncached_input_tokens"], 30)
        self.assertEqual(data["workflow"]["sandbox"]["failure_share"], 0.5)
        self.assertEqual(analyze(events, rows[:1])["online_window"], {"seconds": 8})

    def test_experiment_cancelled_after_online_window(self):
        events = [
            dict(event="tool_start", member="a", time_ns=2_000_000_000),
            dict(event="research_end", member="lead", time_ns=8_000_000_000, research_s=8),
            dict(event="tool_cancelled", member="a", time_ns=9_000_000_000),
        ]
        window = analyze(events, [])["online_window"]
        self.assertEqual(window["open_experiments_at_end"], 1)
        self.assertEqual(window["in_flight_s"],
                         dict(request_only=0, experiment_only=6, both=0, neither=2))

    def test_live_invalid_reply_is_not_a_mixed_tool_turn(self):
        events = [
            dict(event="inference_start", member="lead", request="a"),
            dict(event="invalid_response", member="lead", request="a"),
            dict(event="action_error", member="lead", turn_id="a"),
        ]
        rows = [dict(attempt_id="a", request_id="a", status=200, done=True, usage=dict(prompt_tokens=12))]
        result = analyze(events, rows)
        self.assertEqual(result["attempts"]["a"], "response_format")
        self.assertEqual(result["preflight_input_share"], 0)
        self.assertEqual(result["preflight_plus_response_share"], 1)

    def test_vllm_counter_deltas_by_rank_drop_reset_intervals(self):
        events = [dict(event="start", time_ns=1700000000000000000),
                  dict(event="research_end", time_ns=1700000003000000000)]
        lines = []
        for t, ranks in enumerate([[(100, 200), (300, 500)], [(103, 210), (304, 505)],
                                   [(1, 4), (307, 510)], [(900, 1000), (990, 1200)]]):
            lines.append(str(1700000000 + t))
            for rank, (h, q) in enumerate(ranks):
                lines.extend([f'vllm:prefix_cache_hits_total{{rank="{rank}"}} {h}',
                              f'vllm:prefix_cache_queries_total{{rank="{rank}"}} {q}',
                              f'vllm:num_requests_running{{rank="{rank}"}} {rank + 1}',
                              f'vllm:kv_cache_usage_perc{{rank="{rank}"}} {rank}'])
        result = align(events, samples(lines))
        self.assertEqual(result["prefix_cache"], dict(hits=10, queries=20, hit_rate=0.5, rank_intervals=3))
        self.assertNotIn("prefix_cache_hits", result["metrics"])
        self.assertEqual(result["metrics"]["num_running_reqs"]["maximum"], 3)
        self.assertEqual(result["metrics"]["kv_cache_usage"]["mean"], 0.5)
        idle = ["1700000000", "vllm:prefix_cache_hits 7", "vllm:prefix_cache_queries 8"]
        self.assertNotIn("prefix_cache", align(events, samples(idle)))
        idle += ["1700000001", *idle[1:]]
        self.assertIsNone(align(events, samples(idle))["prefix_cache"]["hit_rate"])

    def test_vllm_and_unrelated_rows(self):
        row, = samples(["1700000000", "99, 101", "GPU 0: 42, 3", "41230, 78",
                        'vllm:num_requests_running{model_name="test"} 3.0',
                        "vllm:num_requests_waiting 1", "vllm:kv_cache_usage_perc 0.6",
                        "vllm:request_success_total 14", "7, 8"])
        self.assertEqual(row, dict(time_s=1700000000, memory_mib=41230, gpu_util_pct=78,
                                   num_running_reqs=3, num_queue_reqs=1, kv_cache_usage=0.6))

    def test_resource_window_excludes_warmup_and_offline_judge(self):
        events = [dict(event="start", time_ns=1700000000000000000),
                  dict(event="research_end", time_ns=1700000005000000000)]
        rows = samples(["1699999999", "20, 100", "1700000000.100", "55, [N/A]",
                        'sglang:num_queue_reqs{rank="0"} 1', "1700000003",
                        "65, 42", "sglang:num_queue_reqs 0", "1700000005", "90, 95"])
        data = align(events, rows)
        self.assertEqual(data["samples"], 2)
        self.assertEqual(data["metrics"]["gpu_util_pct"]["n"], 1)
        self.assertEqual(data["metrics"]["memory_mib"]["mean"], 60)
        self.assertEqual(data["metrics"]["num_queue_reqs"]["maximum"], 1)
        with self.assertRaisesRegex(ValueError, "one engine"):
            list(samples(["1700000000", "sglang:token_usage 0", "sglang:token_usage 0"]))

    def test_delivery_keeps_failures_and_groups_tied_delivery_times(self):
        result = delivery_summary([
            dict(status="accepted", delivered_s=9), dict(status="accepted", delivered_s=9),
            dict(status="quality_failed", delivered_s=2), dict(status="timeout"),
            dict(status="incomplete_no_submit"), dict(status="accepted", delivered_s=10),
        ])
        self.assertEqual(result["instances"], 6)
        self.assertEqual(result["statuses"]["quality_failed"], 1)
        self.assertEqual(result["f_valid"], [
            dict(seconds=9, valid=2, fraction=2/6), dict(seconds=10, valid=3, fraction=0.5)])

    def test_actual_resumes_sandbox_and_missing_cache(self):
        def event(kind, member="lead", **fields):
            return dict(event=kind, member=member, **fields)

        events = [
            event("review_complete", "reviewer", issues=[{"id":"R"}]),
            event("reopen_member", "old"), event("reopen_member", "failed"),
            event("inference_start", "old", request="a"),
            event("inference_start", "failed", request="b"),
            event("tool_start", "old"),
            event("tool_end", "old", status="completed", queue_s=0.03, elapsed_s=1),
            event("evaluation_start"), event("tool_start", "judge"),
            event("inference_start", "judge", request="c"),
        ]
        rows = [dict(attempt_id=k, request_id=k, done=True, status=500 if k=="b" else 200,
                     usage=dict(prompt_tokens=8), ttft_s=0.2) for k in "abc"]
        result = analyze(events, rows)
        round1, = result["workflow"]["after_review"]
        self.assertEqual(round1["resumed_members"], ["old"])
        self.assertEqual(round1["resume_requests"], 2)
        self.assertEqual(round1["experiments_started"], 1)
        self.assertEqual(result["workflow"]["sandbox"]["queue_s"]["p50"], 0.03)
        self.assertEqual(result["online"]["ttft_s"]["n"], 1)
        self.assertIsNone(result["online"]["cached_input_share"])
        report = "\n".join(system_report(result))
        self.assertIn("缓存输入占比 —", report)
        self.assertNotIn("`judge`", report)
        self.assertNotIn("恢复推理", report)
        self.assertNotIn("轨迹缺失", report)

    def test_attribution_survives_late_errors_and_new_members(self):
        def event(kind, member="lead", **kw):
            return dict(event=kind, member=member, **kw)

        events = [
            event("opencode_turn", session="l", turn_id="a", agent="build"),
            event("opencode_tool", turn_id="a", call="1"),
            event("review_complete", "reviewer", issues=[{"id": "R"}]),
            event("opencode_turn", session="l", turn_id="b", agent="build"),
            event("opencode_turn", "new", session="n", turn_id="c", agent="general"),
            event("manuscript_error", turn_id="a", call="1"),
            event("opencode_tool_error", turn_id="a", call="1"),
        ]
        rows = [dict(attempt_id=k, turn_id=k, status=200, done=True) for k in "abc"]
        self.assertEqual(analyze(events, rows)["attempts"],
                         dict(a="preflight", b="revision", c="research"))

    def test_live_overlap_and_complete_usage(self):
        events, rows = [], []
        for i, name in enumerate(("lead", "a", "b", "reviewer", "judge")):
            events.append(dict(event="inference_start", member=name, request=name))
            rows.append(dict(member=name, request_id=name, attempt_id=name, status=200,
                             done=True, started_ms=500 * i, elapsed_s=1,
                             usage=dict(prompt_tokens=20, completion_tokens=1)))
        result = analyze(events, rows)
        self.assertEqual(result["collaboration"]["delegates"], 2)
        self.assertEqual(result["collaboration"]["peak_sessions"], 2)
        self.assertEqual(result["collaboration"]["overlap_s"], 1)
        self.assertEqual(result["online"]["attempts"], 4)
        self.assertEqual(result["offline"]["attempts"], 1)
        self.assertEqual(analyze(events, rows[:-1])["preflight_input_share"], 0)
        self.assertIsNone(analyze(events, rows[:-2])["preflight_input_share"])
        for i, row in enumerate(rows):
            row["started_ms"] = i * 1000
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)
            summary = dict(commission="A13", collaboration=dict(policy="mas", required=2, contributors={
                "a": {"receipts": ["r1"]}, "b": {"papers": ["p1"]}
            }))
            (run / "summary.json").write_text(json.dumps(summary))
            (run / "events.jsonl").write_text("\n".join(map(json.dumps, events)))
            trace = run / "requests.jsonl"
            trace.write_text("\n".join(json.dumps(dict(row, run=run.name)) for row in rows))
            serial = from_trace(run, [trace])
            self.assertNotIn("gate", serial)
            measured = serial["collaboration"]
            self.assertEqual((measured["peak_sessions"], measured["overlap_s"]), (1, 0))
            self.assertEqual(measured["experimental_contributors"], ["a"])
            self.assertEqual(measured["literature_only_contributors"], ["b"])
        rows[0].pop("usage")
        self.assertIsNone(analyze(events, rows)["preflight_input_share"])

    def test_concurrency_groups_ties_same_session_and_adjacent_requests(self):
        events, rows = [], []
        for i, (member, start) in enumerate([("lead", 0), ("a", 0), ("a", 500),
                                              ("b", 1000), ("reviewer", 1000), ("judge", 2000)]):
            key = str(i)
            events.append(dict(event="inference_start", member=member, request=key))
            rows.append(dict(member=member, request_id=key, attempt_id=key, status=200, done=True,
                             started_ms=start, elapsed_s=1, ttft_s=(i+1)/10))
        result = analyze(events, rows[::-1])
        single, pair = result["collaboration"]["by_concurrency"]
        self.assertEqual((single["seconds"], pair["seconds"]), (0.5, 1.5))
        self.assertEqual(single["arrivals"]["attempts"], 0)
        self.assertEqual(pair["arrivals"]["attempts"], 4)
        self.assertEqual(pair["arrivals"]["ttft_s"]["p50"], 0.2)
        self.assertIn("| 2 | 1.50 | 4 | 200.00 | — | — |", system_report(result))

    def test_review_is_online_and_judge_cannot_dilute_preflight(self):
        events = [
            dict(event="inference_start", member="lead", request="a"),
            dict(event="inference_end", member="lead", request="a", action={"tool": "review"}),
            dict(event="manuscript_error", member="lead"),
            dict(event="action_error", member="lead"),
            dict(event="inference_start", member="reviewer", request="b"),
            dict(event="inference_start", member="judge", request="c"),
        ]
        rows = [dict(request_id=key, attempt_id=key, status=200, done=True, ttft_s=ttft,
                     usage=dict(prompt_tokens=n, prompt_tokens_details={"cached_tokens": 2}))
                for key, n, ttft in [("a", 5, 1), ("b", 95, 3), ("c", 900, 60)]]
        result = analyze(events, rows)
        self.assertEqual(result["preflight_input_share"], 0.05)
        self.assertEqual(result["all_preflight_input_share"], 0.005)
        self.assertEqual(result["online"]["ttft_s"]["p90"], 3)
        self.assertEqual(result["online"]["cached_input_share"], 0.04)
        self.assertEqual(result["offline"]["prompt_tokens"], 900)

    def test_judge_format_is_separate_from_transport(self):
        events = [
            dict(event="inference_start", member="judge", request="a"),
            dict(event="inference_end", member="judge", request="a", action={}),
        ]
        rows = [dict(request_id="a", attempt_id="first", status=200, done=True)]
        self.assertEqual(analyze(events, rows)["attempts"], {"first": "judge_format"})
        events[-1]["action"] = dict(supported=True, closure={})
        self.assertEqual(analyze(events, rows)["attempts"], {"first": "judge"})
        self.assertEqual(analyze(events, rows, controlled=True)["attempts"], {"first": "judge_format"})

    def test_joined_preflight_and_reused_task_ids(self):
        def event(kind, **args):
            return dict(event=kind, member="lead", session="s", **args)

        events = [
            event("opencode_turn", turn_id="a", agent="build"),
            event("opencode_tool"), event("opencode_tool"), event("review_joined"),
            event("manuscript_error"), event("opencode_tool_error"), event("opencode_tool_error"),
            event("opencode_turn", turn_id="b", agent="build"),
            event("opencode_task_start", call="id", at=2, resume=False),
            event("opencode_task_end", call="id", at=3),
            event("opencode_task_start", call="id", at=5, resume=True),
            event("opencode_task_end", call="id", at=7),
        ]
        rows = [dict(attempt_id=k, turn_id=k, status=200, done=True) for k in ("a", "b")]
        result = analyze(events, rows)
        self.assertEqual(result["attempts"]["a"], "preflight")
        self.assertEqual(result["collaboration"]["tasks"], 2)
        self.assertEqual(result["collaboration"]["resume_requests"], 1)
        self.assertEqual(result["collaboration"]["task_elapsed_s"], [1, 2])

    def test_unclosed_subtask_keeps_its_origin_without_inventing_a_duration(self):
        events = [
            dict(event="opencode_task_start", member="lead", session="s", call="id", at=2, resume=False),
            dict(event="opencode_task_start", member="child", session="c", call="id", at=3,
                 turn_id="t", resume=True, task_id="old"),
            dict(event="opencode_task_end", member="lead", session="s", call="id", at=7),
        ]
        result = analyze(events, [])["collaboration"]
        self.assertEqual(result["tasks"], 2)
        self.assertEqual(result["task_elapsed_s"], [5])
        self.assertEqual(result["unclosed_tasks"], [
            dict(status="missing_end", member="child", session="c", call="id", turn_id="t",
                 started_s=3, resume=True, task_id="old")
        ])

    def test_overlapping_reviews_use_the_reply_that_failed(self):
        events = [
            dict(event="inference_start", member="reviewer", request="a"),
            dict(event="inference_start", member="reviewer", request="b"),
            dict(event="invalid_response", member="reviewer", request="a"),
            dict(event="review_correction", member="reviewer"),
            dict(event="inference_end", member="reviewer", request="b"),
        ]
        rows = [dict(attempt_id=k, request_id=k, status=200, done=True) for k in ("a", "b")]
        self.assertEqual(analyze(events, rows)["attempts"], {"a": "review_format", "b": "reviewer"})

    def test_overlapping_turns_mixed_actions_and_transport(self):
        def event(kind, member="lead", **args):
            return dict(event=kind, member=member, **args)

        def turn(id, member="lead"):
            return event("opencode_turn", member, session=member, turn_id=id, agent="build")

        events = [
            turn("a"), turn("b", "child"), event("opencode_tool"),
            event("opencode_tool", "child"), event("opencode_tool"),
            event("manuscript_error"), event("opencode_tool_error"),
            event("review_complete", "reviewer"), turn("c"),
            event("opencode_tool"), event("response_error"), event("opencode_tool_error"),
            turn("d"), event("opencode_tool"),
        ]

        def row(id, start, **args):
            return dict(dict(turn_id=id, attempt_id=id, session="lead", status=200,
                             started_ms=start, elapsed_s=1, done=True), **args)

        result = analyze(events, [
            row("a", 0), row("b", 500, session="child"), row("c", 1700),
            row("d", 900, session="child", status=500, attempt_id="failed"),
            row("d", 4000, usage={"prompt_tokens": 6, "completion_tokens": 5}),
            row("e", 5100, cancelled=True),
        ])
        self.assertEqual(result["attempts"], dict(
            a="mixed", b="research", c="response_format", d="revision",
            failed="service_error", e="cancelled",
        ))
        self.assertEqual(result["total"]["usage_reports"], 1)
        self.assertIsNone(result["total"]["cached_tokens"])
        self.assertEqual(result["collaboration"]["peak_sessions"], 2)
        self.assertEqual(result["collaboration"]["overlap_s"], 0.5)


class Stream(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        if self.server.truncate:
            self.send_header("Content-Length", "1000")
        self.end_headers()
        self.wfile.write(b'data: {"choices":[{"delta":{"tool_calls":[{"function":{"name":"task"}}]}}]}\n\n')
        if self.server.truncate:
            return
        self.connection.settimeout(3)
        if not self.connection.recv(1):
            self.server.disconnected.set()


class Trace(unittest.TestCase):
    def test_client_disconnect(self):
        record = self.stream(truncate=False)
        self.assertTrue(record["cancelled"])
        self.assertNotIn("upstream_error", record)

    def test_upstream_disconnect(self):
        record = self.stream(truncate=True)
        self.assertIn("upstream_error", record)
        self.assertNotIn("cancelled", record)

    def stream(self, truncate):
        with tempfile.TemporaryDirectory() as tmp, ThreadingHTTPServer(
            ("127.0.0.1", 0), Stream
        ) as server:
            server.truncate = truncate
            server.disconnected = threading.Event()
            threading.Thread(target=server.serve_forever, daemon=True).start()
            trace = Path(tmp) / "cancel.jsonl"
            with subprocess.Popen(
                ["node", str(ROOT / "scripts/trace.mjs"), "0",
                 f"http://127.0.0.1:{server.server_port}", str(trace)],
                stdout=subprocess.PIPE, text=True,
            ) as proxy:
                try:
                    port = int(proxy.stdout.readline())
                    client = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
                    client.request("POST", "/v1/chat/completions", b"{}")
                    with client.getresponse() as response:
                        self.assertIn(b"task", response.readline())
                        if truncate:
                            with self.assertRaises(http.client.IncompleteRead):
                                response.read()
                    client.close()
                    if not truncate:
                        self.assertTrue(server.disconnected.wait(4))
                finally:
                    server.shutdown()
                    proxy.terminate()
            record = json.loads(trace.read_text())
            self.assertIn("ttft_s", record)
            self.assertNotIn("usage", record)
            return record
