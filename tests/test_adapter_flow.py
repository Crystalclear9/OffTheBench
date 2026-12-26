"""An independently loaded benchmark with its own input, tool step, and evidence."""
import asyncio
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest import IsolatedAsyncioTestCase

from aiohttp import web

from otb.replay import compile_episode
from otb.runner import run_batch
from otb.scenes import Native

PLUGIN = """
from pathlib import Path
from aiohttp import ClientSession
from otb import Verdict, Pending

SCENARIO = 'search'
def cases():
    return ['one', 'two', 'rejected', 'bad-http', 'bad-body', 'empty-body', 'broken', 'pending']

def validate(case_ref, options, plan):
    return not options

def case_version(case_ref, options):
    return 'collection-2'

def verify(path, version, slot):
    if version == 'broken':
        raise ValueError('broken verifier')
    return version == slot['case_ref'] == path.read_text() and version != 'rejected'

async def run_one(key, ctx):
    async with ClientSession() as http:
        for task in ('collect', 'summarize'):
            async with http.post(ctx.base_url(task)+'/chat/completions',
                                 headers={'X-OTB-Turn': task},
                                 json={'model':ctx.model,'messages':[{'role':'user','content':key}]}) as r:
                await r.read()
            if task == 'collect':
                ctx.emit('tool.start', call_id='lookup')
                (ctx.workdir / 'index').write_text(key.upper())
                ctx.emit('tool.end',call_id='lookup',ok=True)
        ctx.dependency('collect','summarize')
    (ctx.workdir / 'receipt').write_text(key)
    ctx.available(key)
    v = Verdict('accepted','receipt',key)
    async def later():
        return v
    return Pending(key, later) if key == 'pending' else v
"""


class AdapterFlow(IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        folder = tempfile.TemporaryDirectory(dir=os.getenv("OTB_TMPDIR"))
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)
        (self.dir / "search_demo.py").write_text(PLUGIN, encoding="utf8")
        self.online = self.dir/"online"
        self.requests = []

        async def service(req):
            data = await req.json()
            self.requests.append(data["messages"][0]["content"])
            if self.requests[-1] == "bad-http":
                return web.Response(status=503)
            if self.requests[-1] == "bad-body":
                return web.json_response({"error":{"message":"busy"}})
            if self.requests[-1] == "empty-body":
                return web.Response(status=204)
            return web.json_response({"choices":[{"message":{"role":"assistant","content":"ok"}}],
                                      "usage":{"prompt_tokens":8,"completion_tokens":1}})

        app = web.Application()
        app.router.add_post("/v1/chat/completions",service)
        server = web.AppRunner(app)
        await server.setup()
        self.addAsyncCleanup(server.cleanup)
        await web.TCPSite(server,"127.0.0.1",0).start()
        self.url = f"http://127.0.0.1:{server.addresses[0][1]}/v1"

    def plan(self,*keys):
        return dict(run_id="fixture", mode="online", profile="live", clock_id="controller",
                    model="test", service_id="local",capture=True,timeout_s=6,
                    episodes=[dict(episode_id=k,scenario="search",case_ref=k,at_s=0) for k in keys])

    async def cli(self,*args,fail=False):
        proc = await asyncio.create_subprocess_exec(
            sys.executable, "-B", "-m","otb","--adapter","search_demo",*map(str,args),
            cwd=Path(__file__).resolve().parents[1],
            env=dict(os.environ, PYTHONPATH=str(self.dir)),stdout=-1,stderr=-1)
        try:
            out,err = await asyncio.wait_for(proc.communicate(),25)
        finally:
            if proc.returncode is None:
                proc.kill()
                await proc.wait()
        if fail:
            self.assertNotEqual(proc.returncode,0)
            return err.decode()
        self.assertEqual(proc.returncode,0,err.decode())
        return json.loads(out)

    async def test_adapter_full_workflow(self):
        planfile = self.dir/"batch.json"
        planfile.write_text(json.dumps(self.plan("one","pending","broken","rejected","bad-http")))
        result = await self.cli("run",planfile,"--upstream",self.url,"--out",self.online)
        self.assertEqual(result["outcomes_by_scene"]["search"],{"accepted":2,"unverified":3})
        self.assertEqual(result["online_total"]["request_outcomes"],{"ok":8,"http_error":2})
        self.assertEqual(result["online_total"]["usage_observed"],8)
        self.assertEqual(result, await self.cli("check",self.online))
        analysis = await self.cli("analyze",self.online)
        self.assertEqual(analysis["episodes"]["one"]["tool_calls"],1)
        self.assertEqual(analysis["episodes"]["one"]["status"],"accepted")
        recorded = json.loads((self.online/"plan.json").read_text())
        self.assertTrue(all(s["case_version"]=="collection-2" for s in recorded["episodes"]))
        rows = [json.loads(l) for l in (self.online/"events.jsonl").read_text().splitlines()]
        trace = [r for r in rows if r["episode_id"]=="one"]
        nodes, missing = compile_episode(self.online/"episodes/00000",trace,0)
        self.assertEqual(missing,[])
        a,b = sorted(nodes.values(),key=lambda r:r["start"])
        self.assertEqual(b["parents"],[a["id"]])
        fixed = self.dir/"replay"
        report = await self.cli("replay",self.online,"--out",fixed,"--upstream",self.url,
                                "--service-id","same","--run-id","replay")
        self.assertEqual(report["replay"]["observed_requests"],10)
        verified = await self.cli("check",fixed,"--source",self.online)
        stats = verified["replay_inputs_by_scene"]["search"]
        self.assertEqual((stats["successful"],stats["same_body"]),(8,10))
        self.assertEqual(report["outcomes_by_scene"]["search"]["error"],1)
        (self.online/"episodes/00000/receipt").write_text("changed")
        self.assertIn("changed evidence", await self.cli("check",self.online, fail=True))

    async def test_game_shutdown_is_outside_the_user_deadline(self):
        # Delay only client teardown. A verified result already exists in the work directory.
        plan = self.plan("one")
        plan.update(profile="check", context_tokens=1024, max_tokens=128)
        plan["episodes"][0].update(scenario="gaming", timeout_s=.14, slo_s=.14)
        worker = Native("gaming", plan, None, sys.executable)
        async def send(**cmd):
            if cmd["op"] != "run":
                return
            queue = worker.slots[cmd["slot"]]
            (Path(cmd["workdir"])/"receipt").write_text("ok")
            result = dict(status="accepted", delivery_id="v1", evidence_ref="receipt")
            for kind,fields in [("world.terminal",{"tick": 1}), ("evaluation.finished",{"score":1}),
                                ("game.result",result)]:
                queue.put_nowait(dict(kind="event", event=kind, fields=fields))
            asyncio.get_running_loop().call_later(.23, queue.put_nowait, dict(kind="verdict", **result))
        worker.send = send
        rep = await run_batch(plan,{"gaming":worker.run_one},self.online,upstream=self.url)
        self.assertEqual(rep["online_total"]["on_time"],1)
        self.assertGreater(rep["settled_s"]-rep["batch_seconds"],.17)
        self.assertEqual(worker.slots,{})

    async def test_capacity_uses_external_cases_and_keeps_repeated_ids_separate(self):
        planfile = self.dir/"repeated.json"
        policyfile = self.dir/"policy.json"
        policyfile.write_text(json.dumps(dict(min_batches=2,min_quality=1,min_on_time=1,
                                             max_backlog_slope_per_s=100,max_drain_s=10)))
        groups = []
        for i in range(2):
            p = self.plan("one","pending")
            for slot in p["episodes"]:
                slot["slo_s"] = 5
            p.update(run_id=f"batch-{i}", arrivals=dict(kind="fixed", rate_per_s=40, repetitions=3))
            planfile.write_text(json.dumps(p))
            dest = self.dir / p["run_id"]
            rep = await self.cli("run",planfile,"--upstream",self.url,"--out",dest)
            self.assertEqual(rep["online_total"]["accepted"],6)
            self.assertEqual(len(list((dest/"episodes").glob("*/receipt"))),6)
            groups.append(dest)
        summary = await self.cli("capacity",policyfile,*groups)
        self.assertEqual(summary["highest_contiguous_pass_per_s"],40)

    async def test_error_payload_and_empty_success_do_not_count_as_live_inference(self):
        planfile = self.dir / "invalid.json"
        planfile.write_text(json.dumps(self.plan("bad-body","empty-body")))
        result = await self.cli("run",planfile,"--upstream",self.url,"--out",self.online)
        self.assertEqual(result["outcomes_by_scene"]["search"],{"unverified":2})
        report = await self.cli("replay",self.online,"--out",self.dir/"fixed","--upstream",self.url,
                                "--service-id","same","--run-id","replay")
        self.assertEqual(report["replay"]["succeeded"],0)
        self.assertEqual(report["outcomes_by_scene"]["search"],{"error":2})

    async def test_bad_input_rejected_before_inference(self):
        f=self.dir/"bad.json"
        for name, extra, reason in [
            ("unknown",{},"unknown search case"),("one",{"options":{"x":1}},"invalid search options"),
            ("one",{"case_version":"old"},"adapter case version changed")]:
            p=self.plan(name)
            p["episodes"][0].update(extra)
            f.write_text(json.dumps(p))
            self.assertIn(reason,await self.cli("run",f,"--upstream",self.url,"--out",self.online,fail=True))
            self.assertFalse(self.online.exists())
        self.assertEqual(self.requests,[])

    def test_ambiguous_or_missing_turn_is_not_a_verified_edge(self):
        from hashlib import sha256
        (self.dir/"requests").mkdir()
        ev=[]
        for i, turn in enumerate(("a","a","b")):
            rid=str(i)
            (self.dir/"requests"/(rid+".json")).write_bytes(b"{}")
            ev.extend([dict(type="inference.request",t_s=i,request_id=rid,member=rid,
                            protocol="responses",native={"turn":turn},body_sha256=sha256(b"{}").hexdigest()),
                       dict(type="inference.end",t_s=i+.2,request_id=rid,outcome="ok")])
        ev.append(dict(type="request.dependency",t_s=3,before="a",after="b"))
        self.assertEqual(compile_episode(self.dir,ev,0)[1],["adapter"])
