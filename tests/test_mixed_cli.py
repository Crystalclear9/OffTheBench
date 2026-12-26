"""Exercise Research and Gaming with real CLI adapters against one scripted, private SSE service."""
import asyncio
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from otb.__main__ import check, run
from otb.replay import replay, coverage
from otb.scenes import default_research_python, RESEARCH, GAMING

SERVER = """
import sys,threading,io,json,re
sys.path.insert(0, 'tests')
from test_opencode import Handler,ThreadingHTTPServer

class Fixture(Handler):
    def do_POST(self):
        data = self.rfile.read(int(self.headers["Content-Length"]))
        req = json.loads(data)
        names = [x['function']['name'] for x in req.get('tools',[])]
        messages = req['messages']
        calls = [x['function']['name'] for m in messages for x in m.get('tool_calls', [])]
        if 'game_play' in names:
            seat = int(re.search('You are P([0-3]) in screeps',json.dumps(messages))[1])
            if seat == 0 and not calls:
                return self.respond(None,'game_offer',dict(seat=1,to='P1'))
            if seat == 1 and not calls:
                return self.respond(None,'game_accept',dict(seat=1))
            if 'game_play' not in calls:
                return self.respond(None,'game_play',dict(seat=seat,moves='012'))
            return self.respond("Done")
        original = self.rfile
        self.rfile = io.BytesIO(data)
        try:
            return super().do_POST()
        finally:
            self.rfile = original

with ThreadingHTTPServer(('127.0.0.1',0), Fixture) as server:
    server.tools, server.sampling, server.experiments = [], [], []
    server.documents, server.formats, server.pages, server.handoffs = {}, {}, [], []
    threading.Thread(target=server.serve_forever,daemon=True).start()
    print(server.server_port,flush=True)
    sys.stdin.readline()
    server.shutdown()
"""


@unittest.skipUnless(sys.platform == "linux" and (GAMING/".local").is_dir() and
                     (RESEARCH/"runtime/opencode/node_modules/.bin/opencode").exists(),
                     "requires the staged Linux assets and CLI")
class MixedCLI(unittest.IsolatedAsyncioTestCase):
    async def test_one_gateway_and_independent_grading(self):
        with tempfile.TemporaryDirectory(dir=os.getenv("OTB_TMPDIR")) as temp:
            root = Path(temp)
            imported = root/"new_game.jsonl"
            task = json.loads((GAMING/"queries/cases.jsonl").read_text().splitlines()[0])
            task.update(id="imported-lab")
            # P1 has no seat until P0 offers control. An accept alone is not use.
            task["initial"]["owners"] = ["P0", "P0", "P2", "P3"]
            imported.write_text(json.dumps(task)+"\n")
            with (root/"fixture.err").open("wb") as err:
                server = await asyncio.create_subprocess_exec(
                    default_research_python(), "-B", "-c", SERVER, cwd=RESEARCH, stdin=-1, stdout=-1, stderr=err)
            try:
                port = int(await asyncio.wait_for(server.stdout.readline(), 40))
                url = f"http://127.0.0.1:{port}/v1"
                episodes = [
                    ("research","A01",{"collaboration":"auto"}),
                    ("gaming","screeps/imported-lab",{"dataset":"new_game","period_s":.65}),
                ]
                p = dict(run_id="mixed-cli", mode="online", profile="live", service_id="local-script",
                         model="test", clock_id="controller", forward_metadata=True, capture=True, timeout_s=95,
                         max_tokens=8192, request_limit=38,
                         episodes=[dict(episode_id=str(i),at_s=i*.4,scenario=s,case_ref=c,options=o)
                                   for i,(s,c,o) in enumerate(episodes)])
                with patch.dict(os.environ, OTB_GAMING_PACKS=str(imported)):
                    result = await run(p,root/"online",url)
                msg = ((root/"online/verdicts.jsonl").read_text()[-2800:],
                       (root/"fixture.err").read_text()[-630:])
                self.assertEqual(result["outcomes_by_scene"],
                                 {"research":{"accepted":1},"gaming":{"accepted":1}},msg)
                self.assertFalse(result["without_model_requests"])
                self.assertEqual(result["online_total"]["audit_model_requests"],1)
                self.assertEqual(check(root/"online"),result)
                events = [json.loads(line) for line in (root/"online/events.jsonl").read_text().splitlines()]
                for scene, trigger in (("research","review"), ("gaming","seat_offer")):
                    opened = [e for e in events if e["type"] == "need.open" and e["scenario"] == scene
                              and e["trigger"] == trigger]
                    self.assertTrue(opened, scene)
                    used = [e for e in events if e["type"] == "need.used" and e["scenario"] == scene
                            and e["need_event"] == opened[0]["event_id"]]
                    self.assertTrue(used, scene)
                    self.assertLessEqual(opened[0]["t_s"], used[0]["t_s"])
                invite = next(e for e in events if e["type"] == "team.invite" and e["member"] == "P1")
                first = next(e for e in events if e["type"] == "inference.request" and e["member"] == "P1")
                transfer = next(e for e in events if e["type"] == "team.transfer" and e["player"] == "P1")
                self.assertLessEqual(invite["t_s"], first["t_s"])
                self.assertLessEqual(first["t_s"], transfer["t_s"])
                self.assertLessEqual(transfer["t_s"], used[0]["t_s"])
                rep = await replay(root/"online",root/"fixed",url,"same-responder","fixed")
                self.assertEqual(check(root/"fixed"),rep)
                self.assertEqual(rep["replay"]["succeeded"],result["model_requests"])
                for stats in coverage(root/"online", root/"fixed").values():
                    self.assertEqual(stats["expected"], stats["same_body"])
                    self.assertEqual(stats["unresolved_edges"], 0)
                self.assertEqual(rep["outcomes_by_scene"],
                                 {"research":{"replayed":1},"gaming":{"replayed":1}},
                                 rep["replay"])
            finally:
                server.stdin.close()
                try:
                    await asyncio.wait_for(server.wait(),12)
                except TimeoutError:
                    server.kill()
                    await server.wait()
