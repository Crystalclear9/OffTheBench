"""Exercise all three real CLI adapters against one scripted, private SSE service."""
import asyncio
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from otb.__main__ import check, run
from otb.replay import replay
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
            if not calls:
                return self.respond(None,'game_play',dict(seat=seat,moves='012'))
            return self.respond("Done")
        if 'coding_read' in names:
            text = json.dumps(messages)
            if 'coding_ci' in names:
                actions=[('coding_ci', dict(feature=1)), ('coding_ci', dict(feature=2)),
                         ('coding_submit', dict(decision='hold'))]
            elif 'OfficeTaskScheduler' in text:
                actions=[('coding_write', dict(code='def dashboard(): return []')),
                         ('coding_test', dict(tests='assert solution.dashboard()==[]')),
                         ('coding_submit', {})]
            else:
                actions=[('coding_write',dict(code="def solve(x): return sorted(k for k,v in x['deps'].items() if k not in x['done'] and set(v)<=set(x['done']))")),
                         ('coding_test',{}), ('coding_submit',{})]
            if len(calls)<len(actions):
                return self.respond(None,*actions[len(calls)])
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
                     (GAMING.parent/"coding/sources/click2800/base.tgz").is_file() and
                     (RESEARCH/"otb/opencode/node_modules/.bin/opencode").exists(),
                     "requires the staged Linux assets and CLI")
class Three(unittest.IsolatedAsyncioTestCase):
    async def test_one_gateway_and_independent_grading(self):
        with tempfile.TemporaryDirectory(dir=os.getenv("OTB_TMPDIR")) as temp:
            root = Path(temp)
            imported = root/"new_game.jsonl"
            task = json.loads((GAMING/"cases.jsonl").read_text().splitlines()[0])
            task.update(id="imported-lab")
            imported.write_text(json.dumps(task)+"\n")
            with (root/"fixture.err").open("wb") as err:
                server = await asyncio.create_subprocess_exec(
                    default_research_python(), "-B", "-c", SERVER, cwd=RESEARCH, stdin=-1, stdout=-1, stderr=err)
            try:
                port = int(await asyncio.wait_for(server.stdout.readline(), 40))
                url = f"http://127.0.0.1:{port}/v1"
                episodes = [
                    ("research","A01",{"collaboration":"auto"}),
                    ("coding","marble/046-ready-v1",{}),
                    ("gaming","screeps/imported-lab",{"dataset":"new_game","period_s":.65}),
                    ("coding","release/click2800-1-2",{}),
                    ("coding","marble-open/005",{}),
                ]
                p = dict(run_id="all-cli", mode="online", profile="live", service_id="local-script",
                         model="test", clock_id="controller", forward_metadata=True, capture=True, timeout_s=95,
                         max_tokens=8192, request_limit=38,
                         episodes=[dict(episode_id=str(i),at_s=i*.4,scenario=s,case_ref=c,options=o)
                                   for i,(s,c,o) in enumerate(episodes)])
                with patch.dict(os.environ, OTB_GAMING_PACKS=str(imported)):
                    result = await run(p,root/"online",url)
                msg = ((root/"online/verdicts.jsonl").read_text()[-2800:],
                       (root/"fixture.err").read_text()[-630:])
                self.assertEqual(result["outcomes_by_scene"],
                                 {"research":{"accepted":1},"gaming":{"accepted":1},
                                  "coding":{"accepted":2,"unverified":1}},msg)
                self.assertFalse(result["without_model_requests"])
                self.assertEqual(result["online_total"]["audit_model_requests"],1)
                self.assertEqual(check(root/"online"),result)
                rep = await replay(root/"online",root/"fixed",url,"same-responder","fixed")
                self.assertEqual(check(root/"fixed"),rep)
                self.assertEqual(rep["replay"]["succeeded"],result["model_requests"])
                self.assertEqual(rep["outcomes_by_scene"],
                                 {"research":{"replayed":1},"gaming":{"replayed":1},"coding":{"replayed":3}},
                                 rep["replay"])
            finally:
                server.stdin.close()
                try:
                    await asyncio.wait_for(server.wait(),12)
                except TimeoutError:
                    server.kill()
                    await server.wait()
