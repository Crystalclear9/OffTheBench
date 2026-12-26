"""Offline adapter contract tests. The HTTP server below never calls a provider."""
import asyncio
import json
import tempfile
import unittest
from pathlib import Path

from aiohttp import ClientSession, web

from otb.report import check_batch
from otb.runner import Verdict, run_batch


def plan(*names):
    return dict(run_id="loopback", service_id="fixture", clock_id="local", model="test", mode="online",
                timeout_s=4, episodes=[dict(episode_id=str(i), scenario=name, case_ref="sample", at_s=0,
                                            slo_s=3) for i, name in enumerate(names)])


class TestFramework(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.out = Path(folder.name) / "batch"
        self.requests = []
        self.started = asyncio.Event()

        async def reply(req):
            self.requests.append((req.path, req.headers.get("Authorization"), await req.json()))
            self.started.set()
            if len(self.requests) >= 3:
                self.release.set()
            await self.release.wait()
            if req.path.endswith("/responses"):
                return web.json_response({"output_text": "fixture"})
            r = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await r.prepare(req)
            await r.write(b"data: fixture\n\n")
            await r.write(b"data: [DONE]\n\n")
            await r.write_eof()
            return r

        self.release = asyncio.Event()
        app = web.Application()
        app.router.add_post("/v1/{path:.*}", reply)
        server = web.AppRunner(app, handler_cancellation=True, shutdown_timeout=0.5)
        await server.setup()
        self.addAsyncCleanup(server.cleanup)
        await web.TCPSite(server, "127.0.0.1", 0).start()
        self.url = f"http://127.0.0.1:{server.addresses[0][1]}/v1"

    def lines(self, name):
        return [json.loads(s) for s in (self.out / name).read_bytes().splitlines()]

    async def test_shared_endpoint_and_report(self):
        names = ("example", "research", "gaming")
        cleaned = []
        batch = plan(*names)
        for i, slot in enumerate(batch["episodes"]):
            slot["at_s"] = i * 0.015

        def adapter(member):
            async def run_one(case_ref, ctx):
                ctx.cleanup.callback(cleaned.append, member)
                self.assertEqual(case_ref, "sample")
                need = ctx.emit("need.open", member=member)
                url = ctx.base_url(member)
                route = "/responses" if member == "author" else "/chat/completions"
                async with ClientSession() as client:
                    async with client.post(url + route, json={"model": ctx.model, "input": "private-text"},
                                           headers={"Authorization": "Bearer local-only"}) as response:
                        self.assertEqual(response.status, 200)
                        self.assertIn("fixture", await response.text())
                ctx.emit("need.used", need_event=need)
                ctx.available("draft")
                ctx.available("v2")
                (ctx.workdir / "receipt.json").write_text('{"checked":true}', encoding="utf8")
                return Verdict("accepted", "receipt.json", "v2")
            return run_one

        scenes = dict(zip(names, map(adapter, ("maintainer", "author", "player")), strict=True))
        result = await run_batch(batch, scenes, self.out, upstream=self.url, api_key="service-secret")
        self.assertGreater(result["all_planned_scenes_overlap_s"], 0)
        self.assertEqual(result["model_requests"], 3)
        self.assertEqual(len(cleaned), 3)
        self.assertEqual({x[1] for x in self.requests}, {"Bearer service-secret"})
        self.assertEqual({r[0] for r in self.requests}, {"/v1/chat/completions", "/v1/responses"})
        for row in result["online_by_scene"].values():
            self.assertEqual((row["on_time"], row["needs"], row["used"]), (1, 1, 1))
        for f in self.out.glob("*.json*"):
            self.assertNotRegex(f.read_text(encoding="utf8"), "private-text|local-only|service-secret")
        events, verdicts = self.lines("events.jsonl"), self.lines("verdicts.jsonl")
        saved = json.loads((self.out / "plan.json").read_bytes())
        self.assertEqual(result, check_batch(saved, reversed(events), verdicts))
        with self.assertRaises(ValueError):
            check_batch(saved, events, verdicts[:-1])
        next(e for e in events if e["type"] == "inference.request")["service_id"] = "wrong"
        with self.assertRaises(ValueError):
            check_batch(saved, events, verdicts)

    async def test_failures_keep_their_slots(self):
        async def run_one(_, ctx):
            kind = ctx.options["kind"]
            if kind == "timeout":
                await asyncio.sleep(2)
            if kind == "error":
                raise RuntimeError("do not log application content")
            if kind == "bad_version":
                ctx.available("v1")
                (ctx.workdir / "receipt").write_bytes(b"v2")
                return Verdict("accepted", "receipt", "v2")
            if kind == "wrong_model":
                async with ClientSession() as client:
                    async with client.post(ctx.base_url() + "/responses", json={"model": "other"}) as r:
                        r.raise_for_status()
            return Verdict("incomplete")

        batch = plan(*(["example"] * 5))
        for row, kind in zip(batch["episodes"], ["timeout", "error", "bad_version", "wrong_model",
                                                "incomplete"], strict=True):
            row["options"] = {"kind": kind}
        batch["episodes"][0]["timeout_s"] = .08
        summary = await run_batch(batch, {"example": run_one}, self.out, upstream=self.url)
        self.assertEqual(summary["outcomes_by_scene"]["example"],
                         {"timeout": 1, "error": 2, "unverified": 1, "incomplete": 1})
        self.assertEqual(summary["online_by_scene"]["example"]["slo_cases"], 5)
        self.assertEqual(summary["online_by_scene"]["example"]["on_time"], 0)
        self.assertFalse(self.requests)
        self.assertFalse(summary["missing_close"])

    async def test_unfinished_request_and_cleanup(self):
        async def stuck(_, ctx):
            ctx.emit("need.open", ref="rev1")
            async with ClientSession() as client:
                await client.post(ctx.base_url() + "/responses", json={"model": ctx.model})

        batch = plan("gaming")
        batch["timeout_s"] = .3
        summary = await run_batch(batch, {"gaming": stuck}, self.out, upstream=self.url)
        self.assertTrue(self.started.is_set())
        self.assertEqual(summary["model_requests"], 1)
        self.assertEqual(summary["outcomes_by_scene"]["gaming"], {"timeout": 1})
        self.assertEqual(summary["online_by_scene"]["gaming"]["used"], 0)
        self.assertFalse(summary["missing_close"])

    async def test_preflight(self):
        with self.assertRaises(ValueError):
            await run_batch(plan("research"), {}, self.out, upstream=self.url)
        with self.assertRaises(ValueError):
            await run_batch(dict(plan("research"), mode="replay"), {}, self.out, upstream=self.url)
        self.assertFalse(self.out.exists())


class TestReport(unittest.TestCase):
    def test_cohort_denominators_and_separate_clocks(self):
        batch = plan("example", "example", "example")
        for i, (row, label) in enumerate(zip(batch["episodes"], ("ordinary", "review", "review"))):
            row.update(cohort=label, at_s=i)
        common = {"run_id": batch["run_id"], "clock_id": batch["clock_id"]}
        receipts = [dict(common, episode_id="0", terminal_s=2, status="accepted",
                         available_s=1, evidence_ref="a"),
                    dict(common, episode_id="1", terminal_s=8, status="accepted",
                         available_s=5, evidence_ref="b"),
                    dict(common, episode_id="2", terminal_s=10, status="timeout")]
        events = [dict(common, episode_id="1", type="need.open", event_id=1, t_s=2),
                  dict(common, episode_id="1", type="need.used", event_id=2, need_event=1, t_s=3),
                  dict(common, episode_id="1", type="need.used", event_id=3, need_event=1, t_s=4),
                  dict(common, episode_id="2", type="need.open", event_id=1, t_s=4)]
        stat = check_batch(batch, reversed(events), receipts)["online_by_scene"]["example"]
        self.assertEqual(stat["accepted_p95_s"], 4)
        self.assertEqual(stat["on_time_fraction"], 1 / 3)
        self.assertEqual(stat["accepted_per_s"], .2)
        review = stat["cohorts"]["review"]
        self.assertEqual(review["on_time_fraction"], 0)
        self.assertEqual((review["needs"], review["used"], review["used_p50_s"]), (2, 1, 1))
        with self.assertRaises(ValueError):
            check_batch(batch, events[1:], receipts)
        receipts[0]["clock_id"] = "other"
        with self.assertRaises(ValueError):
            check_batch(batch, events, receipts)

    def test_tool_duration_keeps_retries_and_per_member_ids(self):
        schedule = plan("sample")
        ids = dict(run_id="loopback", clock_id="local", episode_id="0")
        results = [dict(ids, status="incomplete", terminal_s=12)]
        events = [dict(ids, event_id=i, t_s=t, type="tool."+kind, member=member, call_id="estimate")
                  for i,(t,kind,member) in enumerate([(0,"start","lead"), (1,"start","peer"),
                      (2,"end","peer"), (8,"end","lead"), (9,"start","lead"), (10,"end","lead")])]
        for trace in (events, reversed(events)):
            report = check_batch(schedule,trace,results)
            self.assertEqual(report["online_total"]["tool_total_p95_s"],8)

    def test_no_false_overlap_for_touching_intervals(self):
        batch = plan("example", "research", "gaming")
        events, receipts = [], []
        for i, (begin, end) in enumerate(((0, 3), (1, 2), (2, 4))):
            ids = dict(run_id="loopback", clock_id="local", episode_id=str(i))
            receipts.append(dict(ids, status="incomplete", terminal_s=5))
            for rid in (1, 2):
                for j, (kind, t) in enumerate((("request", begin), ("end", end))):
                    events.append(dict(ids, event_id=2 * rid + j, t_s=t, service_id="fixture",
                                       type="inference." + kind, request_id=rid))
        result = check_batch(batch, events, receipts)
        self.assertEqual(result["all_planned_scenes_overlap_s"], 0)
        self.assertEqual(sum(result["exclusive_gateway_seconds"].values()), 4)
        self.assertEqual(result["exclusive_gateway_seconds"]["example+research"], 1)
