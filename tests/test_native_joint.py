"""Linux integration check. The server is scripted. OpenCode and the research tools are real."""
import asyncio
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

from otb.__main__ import run, load
from otb.scenes import default_research_python, RESEARCH

FIXTURE = """
import sys, threading
sys.path.insert(0, 'tests')
from test_opencode import Handler, ThreadingHTTPServer
with ThreadingHTTPServer(('127.0.0.1',0), Handler) as server:
    server.tools, server.sampling, server.experiments = [], [], []
    server.documents, server.formats, server.pages, server.handoffs = {}, {}, [], []
    threading.Thread(target=server.serve_forever,daemon=True).start()
    print(server.server_port, flush=True)
    sys.stdin.readline()
    server.shutdown()
"""


@unittest.skipUnless(sys.platform == "linux" and (RESEARCH / "assets/library/papers.sqlite").is_file()
                     and (RESEARCH / "runtime/opencode/node_modules/.bin/opencode").exists(),
                     "requires the Linux Research assets and CLI")
class ResearchBridge(unittest.IsolatedAsyncioTestCase):
    async def test_review_submit_and_deferred_judge(self):
        with tempfile.TemporaryDirectory(dir=os.getenv("OTB_TMPDIR")) as temp:
            root = Path(temp)
            proc = await asyncio.create_subprocess_exec(
                default_research_python(), "-B", "-c", FIXTURE,
                cwd=RESEARCH, stdin=-1, stdout=-1)
            try:
                port = int(await asyncio.wait_for(proc.stdout.readline(), 40))
                plan = dict(run_id="scripted-review", mode="online", profile="live", service_id="local-fixture",
                            model="test", clock_id="test", forward_metadata=True, timeout_s=75,
                            max_tokens=8192, capture=True,
                            episodes=[dict(episode_id="R", at_s=0, scenario="research", case_ref="A01",
                                           options=dict(client="opencode", collaboration="auto"))])
                dest = root/"test"
                result = await run(plan,dest,f"http://127.0.0.1:{port}/v1")
                stats = result["online_total"]
                verdict = load(dest,"verdicts.jsonl")[0]
                self.assertEqual(verdict["status"],"accepted",verdict)
                self.assertEqual(stats["audit_model_requests"],1)
                self.assertEqual(stats["needs"],1)
                self.assertEqual(stats["used"],1)
                self.assertGreater(stats["tool_completions"],1)
                self.assertLessEqual(verdict["available_s"],verdict["audit_started_s"])
                self.assertTrue(all(e.get("member")!="judge" for e in load(dest,"events.jsonl")
                                    if e["type"]=="inference.request"))
            finally:
                proc.stdin.close()
                try:
                    await asyncio.wait_for(proc.wait(),10)
                except TimeoutError:
                    proc.kill()
                    await proc.wait()
