"""Offline regression tests for the four environments and runner boundaries."""

import asyncio
import io
import shutil
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from aiohttp import ClientSession, web
from aiohttp.test_utils import TestServer

from runtime.audit import check
from runtime.cases import load_cases
from runtime.games import GAMES
from runtime.gateway import FREE, PAID, confirm_version
from scripts.import_levels import convert
from scripts.prepare import COOK
from runtime.episode import Episode
from runtime.tasks import ROOT


class Boundaries(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cases = load_cases()

    def episode(self, key, mode="control"):
        ep = Episode(self.cases[key], self.root / key, mode, 0, time.monotonic())
        ep.log = io.StringIO()
        return ep

    async def test_real_engines_and_negative_control(self):
        for key in self.cases:
            with self.subTest(key=key):
                ep = self.episode(key)
                status = await ep.run()
                self.assertEqual(status, "incomplete" if key == "eight-defenders" else "success")
                report = check(ep.out)
                self.assertEqual(report["verified_steps"], ep.world.tick)

    async def test_transfer_requires_consent(self):
        ep = self.episode("divider")
        ep.world.open()
        self.addCleanup(ep.world.close)
        self.assertFalse(ep.action("P1", "accept", {"seat": 0}, 1)["ok"])
        ep.action("P0", "play", {"seat": 0, "moves": "LR"}, 2)
        ep.action("P0", "offer", {"seat": 0, "to": "P1"}, 3)
        self.assertEqual(ep.owner[0], "P0")
        self.assertFalse(ep.action("P2", "accept", {"seat": 0}, 4)["ok"])
        self.assertTrue(ep.action("P1", "accept", {"seat": 0}, 5)["ok"])
        self.assertEqual(ep.queues[0], "")
        self.assertFalse(ep.action("P0", "play", {"seat": 0, "moves": "L"}, 6)["ok"])
        self.assertFalse(ep.action("P1", "play", {"seat": 0, "moves": "bad"}, 7)["ok"])

    async def test_cannot_fake_verdict(self):
        ep = self.episode("lab-3")
        await ep.run()
        path = ep.out / "evidence.json"
        path.write_text("{}")
        with self.assertRaisesRegex(ValueError, "terminal state"):
            check(ep.out)

    async def test_free_quota_never_falls_back(self):
        ep = self.episode("lab-3", "free")
        calls = []

        async def quota(req):
            calls.append((await req.json())["model"])
            return web.json_response({"error": "quota"}, status=429)

        app = web.Application()
        app.router.add_post("/chat", quota)
        async with TestServer(app) as upstream, ClientSession() as client:
            with patch("runtime.gateway.FREE_URL", str(upstream.make_url("/chat"))):
                await ep.gateway.start()
                try:
                    url = (
                        f"http://127.0.0.1:{ep.gateway.port}/{next(iter(ep.tokens))}/v1/chat/completions"
                    )
                    for model, status in [("paid", 400), (FREE, 429), (FREE, 429)]:
                        async with client.post(url, json={"model": model, "stream": True}) as r:
                            self.assertEqual(r.status, status)
                    self.assertEqual(calls, [FREE])
                    self.assertTrue(ep.stop.is_set())
                finally:
                    await ep.gateway.close()

    def test_dataset_rejects_traversal(self):
        path = self.root / "bad.jsonl"
        path.write_text(json.dumps({"game": "kaz", "players": 3, "id": "../x"}))
        with self.assertRaises(ValueError):
            load_cases(path)

    def test_version_drift_stops_paid_mode(self):
        entry = {
            "id": PAID,
            "name": "DeepSeek-V4.1-Flash",
            "client_metadata": {"deepseek-harness": {"badge": {"text": "1214"}}},
        }
        self.assertEqual(confirm_version([entry])["badge"], "1214")
        entry["client_metadata"] = {}
        with self.assertRaises(RuntimeError):
            confirm_version([entry])

    async def test_finished_cli_can_be_invited_again(self):
        ep = self.episode("lab-3", "online")
        ep.service = {"model": "test"}
        calls = []

        async def finish(episode, player, token, cwd):
            calls.append(episode.sessions.get(player))
            episode.sessions[player] = "saved"
            if len(calls) == 2:
                episode.stop.set()

        with patch("runtime.episode.launch", finish):
            job = asyncio.create_task(ep.member("P1", "test", self.root))
            await asyncio.sleep(0)
            self.assertFalse(ep.invites["P1"].is_set())
            ep.action("P0", "tell", {"to":"P1", "message":"hello"}, 1)
            await asyncio.sleep(0)
            self.assertEqual(calls, [None])
            self.assertTrue(ep.action("P0","offer",{"to":"P1","seat":0},2)["ok"])
            await asyncio.wait_for(job, 2)
            self.assertEqual(calls, [None, "saved"])
            self.assertEqual(ep.owner[0],"P0")

    @unittest.skipUnless(shutil.which("opencode"), "requires the native CLI")
    async def test_resume_uses_same_opencode_session(self):
        from runtime.client import launch
        async def reply(req):
            await req.read()
            chunk = dict(id="fixture", model="test", object="chat.completion.chunk", created=1,
                         choices=[dict(index=0,delta=dict(role="assistant",content="Done"),finish_reason="stop")])
            return web.Response(text="data: " + json.dumps(chunk) + "\n\ndata: [DONE]\n\n",
                                content_type="text/event-stream")
        app = web.Application()
        app.router.add_post("/v1/chat/completions",reply)
        async with TestServer(app) as server:
            ep = self.episode("lab-3", "online")
            ep.port = 1
            ep.service = dict(model="test", routes={"P1":str(server.make_url("/v1"))},
                              options={}, limits={"input":14336,"output":2048,"context":16384})
            for _ in range(2):
                await asyncio.wait_for(launch(ep,"P1","local",self.root), 35)
            records = [json.loads(x) for x in ep.log.getvalue().splitlines()]
            self.assertEqual([x["resumed"] for x in records if x["type"] == "cli.started"], [False,True])
            self.assertEqual({x["session_id"] for x in records if x["type"] == "cli.closed"},
                             {ep.sessions["P1"]})

    def test_reserve_only_starts_on_offer(self):
        t = load_cases(ROOT / "queries/extension.jsonl")["rail-oncall"]
        ep = Episode(t, self.root, "paid", 1, time.monotonic())
        ep.log = io.StringIO()
        self.assertEqual([p for p, x in ep.invites.items() if x.is_set()], ["P0"])
        ep.action("P0", "tell", {"to": "P2", "message": "hello"}, 1)
        self.assertFalse(ep.invites["P2"].is_set())
        ep.action("P0", "offer", {"seat": 1, "to": "P2"}, 2)
        self.assertTrue(ep.invites["P2"].is_set())
        self.assertEqual(ep.owner[1], "P0")
        ep.action("P2", "accept", {"seat": 1}, 3)
        self.assertEqual(ep.owner[1], "P2")

    def test_native_levels(self):
        rows = [convert(f, 3) for f in sorted((COOK / "gym_cooking/utils/levels").glob("*.txt"))]
        self.assertEqual(len(rows), 9)
        imported = self.root / "levels.jsonl"
        imported.write_text("".join(json.dumps(r) + "\n" for r in rows))
        for task in load_cases(imported).values():
            env = GAMES[task.environment](task)
            try:
                env.open()
                env.step("...")
                self.assertFalse(env.done)
                self.assertEqual(len(env.snapshot()["players"]), 3)
            finally:
                env.close()
