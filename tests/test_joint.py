"""No GPU, credentials, game dependencies or external services required."""
import asyncio
import json
from pathlib import Path
import tempfile
import unittest

from aiohttp import ClientSession, web

from otb import Pending, Verdict, run_batch
from otb.replay import compile_episode, replay, coverage
from otb.scenes import check_options
from otb.analysis import capacity, diagnose, expand


def plan(*ids):
    return dict(run_id="u", service_id="engine", model="q", mode="online",
                clock_id="controller", timeout_s=1, audit_timeout_s=2,
                episodes=[dict(episode_id=k, scenario="sample", case_ref="task", at_s=0) for k in ids])


class Joint(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dest = Path(tmp.name) / "online"
        self.sent = []
        self.members = []
        self.child_signal = asyncio.Event()

        async def model(req):
            self.sent.append(await req.read())
            self.members.append(req.headers.get("X-OTB-Member"))
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(req)
            if b"probe-parent" in self.sent[-1]:
                await response.write(b'data: {"choices":[{"delta":{"tool_calls":[{"id":"t1","index":0,"function":{"name":"task","arguments":"{}"}}]}}]}\n\n')
                await asyncio.wait_for(self.child_signal.wait(), .65)
            elif b"probe-child" in self.sent[-1]:
                self.child_signal.set()
            await response.write(b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n')
            await asyncio.sleep(.01)
            await response.write(b'data: {"choices":[{"del')
            await response.write(b'ta":{"content":"ok"}}]}\n\n')
            await response.write(b'data: {"usage":{"prompt_tokens":12,"completion_tokens":3}}\n\n')
            await response.write(b'data: [DONE]\n\n')
            return response

        app = web.Application()
        app.router.add_post("/v1/chat/completions", model)
        runner = web.AppRunner(app)
        await runner.setup()
        self.addAsyncCleanup(runner.cleanup)
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        self.url = f"http://127.0.0.1:{runner.addresses[0][1]}/v1"

    async def invoke(self, ctx, key="team"):
        headers = {"X-OTB-Session": "A", "X-OTB-Member": "scientist", "Authorization": "Bearer never-log"}
        async with ClientSession() as client:
            async with client.post(ctx.base_url(key) + "/chat/completions", headers=headers,
                                   json=dict(model="q", stream=True, messages=[{"role":"user","content":"test"}])) as r:
                r.raise_for_status()
                await r.read()

    def records(self, name):
        return [json.loads(line) for line in (self.dest / name).read_text().splitlines()]

    async def test_audit_is_separate_and_not_charged_to_online_window(self):
        finished = asyncio.Event()

        async def run(_, ctx):
            (ctx.workdir / "ok").write_text("ok")
            if ctx.episode_id == "other":
                await asyncio.sleep(.09)
                finished.set()
                return Verdict("incomplete")
            ctx.available("draft")
            async def verify():
                self.assertTrue(finished.is_set())
                await asyncio.sleep(.13)
                await self.invoke(ctx, "judge")
                return Verdict("accepted", "ok", "draft")
            return Pending("draft", verify)

        batch = plan("early", "other")
        batch["episodes"][0].update(timeout_s=.07, slo_s=.07)
        report = await run_batch(batch, {"sample":run}, self.dest, upstream=self.url)
        self.assertEqual(report["online_total"]["on_time"], 1)
        self.assertEqual(report["model_requests"], 0)
        self.assertEqual(report["online_total"]["audit_model_requests"], 1)
        self.assertGreater(report["settled_s"] - report["batch_seconds"], .12)

    async def test_broken_extension_audit_does_not_abort_other_episodes(self):
        async def run(_, ctx):
            ctx.available("frozen")
            async def verify():
                if ctx.episode_id == "bad":
                    return None
                (ctx.workdir / "ok").write_text("ok")
                return Verdict("accepted", "ok", "frozen")
            return Pending("frozen", verify)
        result = await run_batch(plan("bad", "good"), {"sample":run}, self.dest, upstream=self.url)
        self.assertEqual(result["outcomes_by_scene"]["sample"], {"accepted":1, "unverified":1})

    async def test_invalid_or_late_audit(self):
        async def run(_, ctx):
            (ctx.workdir / "ok").write_text("ok")
            ctx.available("draft")
            async def verify():
                if ctx.episode_id == "late":
                    await asyncio.sleep(.3)
                return Verdict("accepted", "ok", "other")
            return Pending("draft", verify)
        batch = dict(plan("late", "invalid"), audit_timeout_s=.03)
        report = await run_batch(batch, {"sample":run}, self.dest, upstream=self.url)
        self.assertEqual(report["outcomes_by_scene"]["sample"], {"unverified":2})

    async def test_historical_tool_retries_are_audited_before_recomputation(self):
        from otb.__main__ import check
        from otb.report import check_batch

        async def perform(_, ctx):
            for delay in (.04, .001):
                ctx.emit("tool.start", call_id="metric")
                await asyncio.sleep(delay)
                ctx.emit("tool.end", call_id="metric")
            return Verdict("incomplete")

        result = await run_batch(plan("x"), {"sample":perform}, self.dest, upstream=self.url)
        saved = json.loads((self.dest/"plan.json").read_text())
        archived = check_batch(saved,self.records("events.jsonl"),self.records("verdicts.jsonl"),
                               legacy_tool_times=True)
        self.assertLess(archived["online_total"]["tool_total_p95_s"],
                        result["online_total"]["tool_total_p95_s"])
        (self.dest/"report.json").write_text(json.dumps(archived))
        with self.assertRaises(ValueError):
            check(self.dest)
        saved.pop("report_version")
        (self.dest/"plan.json").write_text(json.dumps(saved))
        updated = check(self.dest)
        self.assertEqual(updated.pop("recomputed_fields"), ["tool_total_p95_s"])
        self.assertEqual(updated,result)
        archived["online_total"]["tool_total_p95_s"] = 0
        (self.dest/"report.json").write_text(json.dumps(archived))
        with self.assertRaises(ValueError):
            check(self.dest)

    async def test_replay_only_forwards_opt_in_role_headers(self):
        async def run(_, ctx):
            await self.invoke(ctx)
            return Verdict("incomplete")
        await run_batch(dict(plan("x"),capture=True,forward_metadata=True),{"sample":run},self.dest,
                        upstream=self.url)
        await replay(self.dest,self.dest.parent/"fixed",self.url,"other","again")
        self.assertEqual(self.members,["scientist","scientist"])

    async def test_capture_and_actual_replay(self):
        async def run(_, ctx):
            await self.invoke(ctx)
            await self.invoke(ctx)
            return Verdict("incomplete")
        report = await run_batch(dict(plan("one"), capture=True), {"sample":run}, self.dest,
                                 upstream=self.url)
        stats = report["online_total"]
        self.assertEqual(stats["observed_completion_tokens"], 6)
        self.assertEqual(stats["first_delta_observed"], 2)
        events = self.records("events.jsonl")
        self.assertNotIn("never-log", str(events))
        self.assertEqual(events[1]["native"]["member"], "scientist")
        replayed = await replay(self.dest, self.dest.parent/"other", self.url, "other", "replay")
        self.assertEqual(self.sent[:2], self.sent[2:])
        self.assertEqual(self.members,[None]*4)
        self.assertEqual(replayed["replay"]["output_length_matches"],2)
        self.assertFalse(replayed["online_by_scene"])
        other = self.dest.parent / "other"
        self.assertEqual(coverage(self.dest, other)["sample"], dict(expected=2, sent=2, same_body=2,
                         successful=2, missing=0, unresolved_edges=0))
        events = other / "events.jsonl"
        original = events.read_text()
        rows = list(map(json.loads,original.splitlines()))
        first, second = [e for e in rows if e["type"]=="inference.request"]
        second["source_id"] = first["source_id"]
        events.write_text("\n".join(map(json.dumps,rows)))
        with self.assertRaises(ValueError):
            coverage(self.dest, other)
        events.write_text(original)

        req = self.dest / "episodes/00000/requests"
        next(req.glob("*.json")).write_text("{}")
        with self.assertRaises(ValueError):
            await replay(self.dest, self.dest.parent/"bad", self.url, "other", "bad")
        self.assertEqual(len(self.sent), 4)
        with self.assertRaises(ValueError):
            compile_episode(self.dest, [], 0)

    def test_profile_does_not_silently_use_reference_clients(self):
        live = plan("one")
        live["episodes"][0].update(scenario="gaming", case_ref="flatland/rail-oncall")
        check_options(live)
        opts = live["episodes"][0]["options"]
        self.assertEqual(opts["dataset"], "extension")
        opts["client"] = "control"
        with self.assertRaises(ValueError):
            check_options(live)

    async def test_replay_child_can_start_before_parent_stream_ends(self):
        async def probe(_, ctx):
            url = ctx.base_url() + "/chat/completions"
            async with ClientSession() as http:
                async with http.post(url, headers={"X-OTB-Session":"lead", "X-OTB-Turn":"parent"},
                                     json=dict(model="q", stream=True, input="probe-parent")) as parent:
                    self.assertIn(b"tool_calls", await parent.content.readline())
                    ctx.emit("delegate.start", call="t1", turn_id="parent")
                    async with http.post(url, headers={"X-OTB-Session":"worker"},
                                         json=dict(model="q", stream=True, input="probe-child")) as child:
                        await child.read()
                    ctx.emit("delegate.end", call="t1", turn_id="parent", task_id="worker")
                    await parent.read()
            return Verdict("incomplete")
        await run_batch(dict(plan("p"), capture=True), {"sample":probe}, self.dest, upstream=self.url)
        self.child_signal.clear()
        target = self.dest.parent/"gated"
        rep = await replay(self.dest, target, self.url, "other", "second")
        self.assertEqual(rep["outcomes_by_scene"]["sample"], {"replayed":1})
        self.assertEqual(rep["replay"]["succeeded"],2)
        events = list(map(json.loads,(target/"events.jsonl").read_text().splitlines()))
        times = [e["t_s"] for e in events if e["type"]=="inference.request"]
        end = min(e["t_s"] for e in events if e["type"]=="inference.end")
        self.assertLess(times[1],end)

    def test_capacity_keeps_failed_middle_and_small_points(self):
        template = plan("X")
        template["episodes"][0]["slo_s"] = 1
        policy = dict(min_quality=.9, min_on_time=.8, max_backlog_slope_per_s=.2,
                      max_drain_s=5, min_batches=2)
        batches = []
        for rate in (1, 2, 4):
            for repeat in range(2):
                p = expand(dict(template, arrivals=dict(kind="fixed", repetitions=4,
                                                        rate_per_s=rate), run_id=f"{rate}-{repeat}"))
                self.assertEqual(p["episodes"][-1]["at_s"], 3/rate)
                rep = dict(online_total=dict(offered=4, slo_cases=4, accepted=4,
                                             on_time_fraction=1), without_model_requests=[], missing_close=[])
                batches.append((p, rep, dict(backlog_slope_per_s=1 if rate == 2 else 0, drain_s=2)))
        curve = capacity(batches, policy)
        self.assertEqual(curve["highest_contiguous_pass_per_s"], 1)
        self.assertEqual([pt["status"] for pt in curve["points"]], ["pass","fail","pass"])
        self.assertIsNone(capacity(batches[:1], policy)["highest_contiguous_pass_per_s"])
        with self.assertRaises(ValueError):
            capacity([batches[0],batches[0]], policy)
        batches[1][2]["cleanup_issues"] = ["leftover"]
        self.assertEqual(capacity(batches[:2], policy)["points"][0]["status"], "fail")
        batches[1][2].pop("cleanup_issues")
        batches[1][0]["episodes"][0]["options"] = {"case_sha256": "different"}
        with self.assertRaisesRegex(ValueError, "different system or workload"):
            capacity(batches[:2], policy)

    def test_tool_and_inference_overlap_is_never_double_charged(self):
        batch = plan("p")
        slot = batch["episodes"][0]
        slot.update(timeout_s=10, slo_s=6)
        events = [dict(episode_id="p", event_id=i, t_s=t, type=kind, **data)
                  for i,(t,kind,data) in enumerate([
                      (1,"need.open",{}), (1,"tool.start",dict(call_id="x")),
                      (2,"inference.request",dict(request_id="a",member="lead")),
                      (3,"tool.end",dict(call_id="x")), (5,"inference.end",dict(request_id="a")),
                      (5,"need.used",dict(need_event=0))])]
        data = diagnose(batch,events,[dict(episode_id="p",terminal_s=8,available_s=7,status="accepted")])
        self.assertEqual(data["episodes"]["p"]["time_s"],
                         {"model_only":2,"both":1,"tool_only":1,"other":4})
        self.assertEqual(data["needs"][0]["response_s"],4)
        self.assertEqual(data["needs"][0]["after_use_s"],2)

    def test_replay_fork_and_join_use_explicit_call_and_session(self):
        d = self.dest
        (d/"requests").mkdir(parents=True)
        from hashlib import sha256
        def req(key, at, session):
            (d/"requests"/(key+".json")).write_bytes(b"{}")
            return [dict(type="inference.request",request_id=key,native=dict(session=session,turn=key),
                         member="team",protocol="chat/completions",body_sha256=sha256(b"{}").hexdigest(),t_s=at),
                    dict(type="inference.end",request_id=key,t_s=at+1,outcome="ok")]
        events = [*req("a",0,"lead"),*req("b",2,"child"),*req("c",4,"lead"),
                  dict(type="delegate.start",call="T",t_s=1.2),
                  dict(type="delegate.end",call="T",t_s=3.5,task_id="child",turn_id="a")]
        nodes, missing = compile_episode(d,events,0)
        self.assertFalse(missing)
        self.assertEqual(nodes["b"]["parents"],["a"])
        self.assertEqual(nodes["c"]["parents"],["a","b"])
        self.assertEqual(nodes["c"]["gap"],1)
        later = [*events, *req("d",6,"child"),
                 dict(type="delegate.start",call="T",turn_id="c",t_s=5.2),
                 dict(type="delegate.end",call="T",turn_id="c",task_id="child",t_s=7.1)]
        updated, unresolved = compile_episode(d,later,0)
        self.assertFalse(unresolved)
        self.assertIn("a", updated["b"]["parents"])
        self.assertIn("c", updated["d"]["parents"])
        # The first child may be launched from an SSE tool delta while the
        # parent is still generating a second call. Waiting for EOF is wrong.
        events[1]["t_s"] = 2.5
        events.append(dict(type="inference.tool_delta",request_id="a",call="T",ordinal=0,t_s=.3))
        _, missing = compile_episode(d, events, 0)
        self.assertIn("dispatch", missing)
        events.append(dict(type="inference.tool_ready",request_id="a",call="T",ordinal=0,tool="task",t_s=.9))
        nodes, missing = compile_episode(d, events, 0)
        self.assertFalse(missing)
        self.assertFalse(nodes["b"]["parents"])
        self.assertEqual(nodes["b"]["stream_edges"][0]["source"], "a")
        self.assertAlmostEqual(nodes["b"]["gap"], 1.1)
