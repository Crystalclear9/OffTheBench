"""Real local OpenCode CLI with scripted SSE inference and the Linux CPU worker."""

import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from runtime import ROOT
from runtime.adapter import ChatCompletions, JsonAgent
from runtime.batch import run_batch
from runtime.evidence import encode
from runtime.library import Library
from runtime.opencode import CLI, OpenCode, OutputPages
from runtime.sandbox import Pool
from runtime.workload import analyze

COUNT = """import os
with open(os.environ['OTB_DATA']) as f:
    print("Counting sample rows")
    report({"n":sum(1 for _ in f)-1})
"""


RECOUNT = """import csv,json,os
with open(os.environ['OTB_DATA']) as f:
    print(json.dumps({"metrics":{"n":sum(1 for row in csv.DictReader(f))}}))
"""


class Worker:
    async def run(self, script, data, inputs, files=None):
        assert script in (COUNT, RECOUNT)
        n = sum(1 for _ in data.read_bytes().splitlines()) - 1
        return dict(
            status="completed",
            stdout=json.dumps({"metrics": {"n": n}}),
            stderr="",
            export=None,
            elapsed_s=0,
            queue_s=0,
            exit_code=0,
        )


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        for item in req.get("tools", []):
            spec = item["function"]
            if spec["name"] == "research_experiment":
                self.server.experiments.append(spec)
            if spec["name"] in ("research_review", "research_submit"):
                self.server.documents[spec["name"]] = spec["parameters"]
        names = [t["function"]["name"] for t in req.get("tools", [])]
        if names:
            self.server.sampling.append((req.get("seed"), req.get("top_p")))
        self.server.tools.append(names)
        msgs = req["messages"]
        text = json.dumps(msgs)
        tool = args = None
        if "X-OTB-Member" in self.headers:
            self.server.formats[self.headers["X-OTB-Member"]] = req.get("response_format")
            content = (
                '{"issues":[{"id":"R1","target_id":"T","aspect":"scope","request":"Check row count with a CSV parser and specify the unit."}]}'
                if self.headers["X-OTB-Member"] == "reviewer"
                else '{"supported":true,"closure":{"R1":"resolved"}}'
            )
        elif not names:
            content = "A01"
        else:
            content = None
            seen = [
                x["function"]["name"] for m in msgs for x in m.get("tool_calls", [])
            ]
            if (
                "CHILD_RECOUNT" in text
                and "task" not in seen
                and "CHILD_RECOUNT" in msgs[-1]["content"]
            ):
                tool, args = "research_artifact", {"name": "sample"}
            elif "CHILD_RECOUNT" in text and "task" not in seen and seen.count("research_experiment") == 1:
                tool, args = "research_experiment", dict(name="recount", script=RECOUNT, inputs=["sample"])
            elif "CHILD_RECOUNT" in text and "task" not in seen:
                content = "Recounted sample rows as recount."
            elif (
                "CHILD_DERIVED" in text
                and "task" not in seen
                and "CHILD_DERIVED" in msgs[-1]["content"]
            ):
                tool, args = "research_artifact", {"name": "delegated"}
            elif "CHILD_DERIVED" in text and "task" not in seen and "research_experiment" not in seen:
                tool, args = "research_experiment", dict(name="sample", script=COUNT, inputs=["delegated"])
            elif "CHILD_DERIVED" in text and "task" not in seen:
                content = "Computed derived sample as sample."
            elif (
                "CHILD_LOOKUP" in text
                and "task" not in seen
                and "CHILD_LOOKUP" in msgs[-1]["content"]
            ):
                tool, args = "research_search", {"query": "Folktables"}
            elif "research_read" in seen and "research_experiment" in seen:
                content = "Found 2108.04884 and published the sample size as delegated"
            elif "research_read" in seen:
                raw = next(m["content"] for m in reversed(msgs) if m["role"] == "tool")
                page = json.loads(raw)
                self.server.pages.append(page["text"])
                if seen.count("research_read") == 1:
                    tool, args = "research_read", page["next"]
                else:
                    tool, args = "research_experiment", dict(name="delegated", script=COUNT)
            elif "research_search" in seen:
                tool, args = "research_read", {"paper_id": "2108.04884"}
            elif not seen:
                tool, args = (
                    "task",
                    dict(
                        description="Literature",
                        prompt="CHILD_LOOKUP",
                        subagent_type="general",
                    ),
                )
            elif seen.count("task") == 1:
                self.server.handoffs.append(msgs[-1]["content"])
                tool, args = (
                    "task",
                    dict(
                        description="Derived check",
                        prompt="CHILD_DERIVED",
                        subagent_type="general",
                    ),
                )
            elif "research_review" not in seen:
                tool, args = "research_review", {"manuscript_markdown": "[arxiv:2108.04884]"}
            elif seen.count("research_review") == 2 and seen.count("task") == 2:
                child1 = re.findall(r"ses_\w+", self.server.handoffs[0])[0]
                tool, args = (
                    "task",
                    dict(
                        description="Verify recount",
                        prompt="CHILD_RECOUNT",
                        subagent_type="general",
                        task_id=child1,
                    ),
                )
            elif "research_submit" in seen:
                content = "Done"
            else:
                rid = re.findall(r"r[0-9a-f]{12}\b", text)[-1]
                args = dict(revision=1, edits=[dict(
                    old="[arxiv:2108.04884]", new=f"We counted [[{rid}:n]] records [arxiv:2108.04884].",
                )])
                tool = "research_edit"
                if "research_edit" in seen and seen.count("research_review") == 1:
                    tool = "research_review"
                    args = dict(revision=json.loads(msgs[-1]["content"])["revision"])
                if seen.count("research_review") == 2:
                    tool = "research_submit"
                    before = re.findall(r"We counted (\[\[r[0-9a-f]+:n\]\])", text)[-1]
                    args = dict(revision=2, edits=[dict(
                        old=f"We counted {before}", new=f"Sample rows: We counted [[{rid}:n]]",
                    )])
                    args["responses"] = dict(
                        R1=dict(action="experiment", receipt=rid,
                                ex="Verified sample rows with csv.DictReader.")
                    )
        self.respond(content, tool, args)

    def respond(self, content, tool=None, args=None):
        delta = {"role": "assistant", "content": content}
        if tool:
            delta["tool_calls"] = [
                dict(
                    index=0,
                    id="call_" + tool,
                    type="function",
                    function=dict(name=tool, arguments=json.dumps(args)),
                )
            ]
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for d, reason in [(delta, None), ({}, "tool_calls" if tool else "stop")]:
            part = dict(
                id="chatcmpl-test",
                model="test",
                created=123,
                object="chat.completion.chunk",
                choices=[dict(index=0, delta=d, finish_reason=reason)],
            )
            if reason:
                part["usage"] = dict(
                    prompt_tokens=20, completion_tokens=5, total_tokens=25
                )
            self.wfile.write(("data: " + json.dumps(part) + "\n\n").encode())
        self.wfile.write(b"data: [DONE]\n\n")


class GuidedHandoff(unittest.IsolatedAsyncioTestCase):
    def test_draft_and_review_are_different_states(self):
        cli = OpenCode(None, None)
        self.assertFalse(cli.manuscript_status()["has_draft"])
        cli.manuscript.update({"manuscript_markdown": "Draft"})
        self.assertEqual(cli.manuscript_status()["review_saved"], {"revision": 1})
        with self.assertRaises(ValueError):
            cli.manuscript.update({"manuscript_markdown": "Replacement", "revision": 1})
        self.assertFalse(cli.manuscript_status()["review_complete"])
        cli.issues = [{"id": "R1"}]
        self.assertEqual(cli.manuscript_status()["missing_responses"], ["R1"])
        self.assertEqual(cli.manuscript.revision, 1)

    async def test_only_returned_delegate_exposes_read_citations(self):
        from types import SimpleNamespace
        project = SimpleNamespace(members={"lead", "a", "b"}, read_papers={"a":{"2108.04884"}, "b":{"other"}},
                                  tool_guidance=True, task_evidence=lambda *a: [], event=lambda *a, **k: None)
        cli = OpenCode(project, None)
        text = await cli.dispatch("lead","L","task_end",dict(task_id="a",output="returned"))
        self.assertIn("[arxiv:2108.04884]", text)
        self.assertNotIn("other",text)
        project.tool_guidance = False
        self.assertEqual(await cli.dispatch("lead","L","task_end",dict(task_id="a",output="plain")), "plain")


class OutputTests(unittest.TestCase):
    def setUp(self):
        spool = tempfile.TemporaryFile()
        self.addCleanup(spool.close)
        self.outputs = OutputPages(spool)

    def test_exact_limits_and_escaping(self):
        for text in ("x" * 51_200, "\n" * 1_999):
            self.assertEqual(self.outputs.render("s", "task_end", text), text.encode())
        for text in ("x" * 51_201, "\n" * 2_000, "\x00" * 52_000, '测😀"\\' * 8_000):
            data = self.outputs.render("s", "task_end", text)
            fragments = []
            while True:
                self.assertLessEqual(len(data), 51_200)
                self.assertNotIn(b"\n", data)
                page = json.loads(data)
                fragments.append(page["fragment"])
                if "next" not in page:
                    break
                data = self.outputs.render("s", "output", self.outputs.read("s", **page["next"]))
            self.assertEqual("".join(fragments), text)

    def test_interleaved_outputs_are_session_private(self):
        first = json.loads(self.outputs.render("lead", "review", [{"request": "甲" * 20_000}]))
        self.assertEqual(first["issue_count"], 1)
        second = json.loads(self.outputs.render("lead", "artifact", {"source": "乙" * 20_000}))
        self.assertEqual(self.outputs.read("lead", **first["next"])["fragment"], "甲" * 8_000)
        self.assertEqual(self.outputs.read("lead", **second["next"])["fragment"], "乙" * 8_000)
        with self.assertRaises(ValueError):
            self.outputs.read("child", **first["next"])
        for invalid in (0, -1, True, first["pages"] + 1):
            with self.assertRaises(ValueError):
                self.outputs.read("lead", first["output_id"], invalid)


@unittest.skipUnless(CLI.exists(), "Install OpenCode with npm ci --prefix runtime/opencode")
class Integration(unittest.IsolatedAsyncioTestCase):
    async def test_native_large_results(self):
        replies = {
            "review": [{"id": "R1", "request": "测" * 18_000}],
            "experiment": dict(status="completed", receipt="r123",
                               metrics={f"m{i}": 2**54 + i for i in range(2_000)}),
        }
        actions, pages = [], []

        class LargeResults(OpenCode):
            async def act(self, member, tool, args):
                actions.append(tool)
                return replies[tool]

        class Reader(Handler):
            def do_POST(self):
                req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                last = req["messages"][-1]
                if not req.get("tools") or (pages and last["role"] != "tool"):
                    return self.respond("Done")
                if last["role"] == "tool":
                    pages.append(last["content"])
                    if "Full output saved to" in pages[-1]:
                        return self.respond("Truncated")
                    page = json.loads(pages[-1])
                    if "next" in page:
                        return self.respond(None, page["continue_with"], page["next"])
                    if len(actions) == 2:
                        return self.respond("Done")
                    return self.respond(None, "research_experiment", dict(name="test", script="pass"))
                self.respond(None, "research_review", dict(revision=1))

        server = ThreadingHTTPServer(("127.0.0.1", 0), Reader)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        env = dict(OTB_BASE_URL=f"http://127.0.0.1:{server.server_port}/v1",
                   OTB_MODEL="test", PATH="/usr/bin:/bin")
        with (tempfile.TemporaryDirectory(dir=ROOT) as folder,
              patch("runtime.project.ROOT", Path(folder)), patch.dict(os.environ, env, clear=True)):
            record, = await run_batch(["A01"], Library(), Worker(), lambda _: None,
                                      team_type=LargeResults, collaboration="single", deadline=20)
            self.assertEqual(record["status"], "incomplete_no_submit", record)
        self.assertEqual(actions, ["review", "experiment"])
        self.assertNotIn("Full output saved to", "".join(pages))
        chunks = list(map(json.loads, pages))
        for method, result in replies.items():
            first = chunks[0]
            self.assertGreater(first["pages"], 1)
            if method == "experiment":
                self.assertEqual((first["receipt"], first["metric_count"]), ("r123", 2_000))
            self.assertEqual("".join(p["fragment"] for p in chunks[:first["pages"]]), encode(result))
            chunks = chunks[first["pages"]:]
        self.assertFalse(chunks)

    async def test_native_reminds_once_in_original_session(self):
        class Stop(Handler):
            def do_POST(self):
                size = int(self.headers["Content-Length"])
                body = json.loads(self.rfile.read(size))
                self.server.prompts.append((self.headers["X-OTB-Session"], body))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                delta = {"role": "assistant", "content": "No submission."}
                response = dict(id="test", model="test", created=123, object="chat.completion.chunk",
                                choices=[dict(index=0, delta=delta, finish_reason="stop")])
                self.wfile.write(f"data: {json.dumps(response)}\n\ndata: [DONE]\n\n".encode())

        server = ThreadingHTTPServer(("127.0.0.1", 0), Stop)
        server.prompts = []
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        env = dict(OTB_BASE_URL=f"http://127.0.0.1:{server.server_port}/v1",
                   OTB_MODEL="test", OTB_METADATA="1", PATH="/usr/bin:/bin",
                   OTB_CONTEXT_LENGTH="98304", OTB_OUTPUT_LENGTH="40960",
                   OTB_SERVER_CONTEXT_LENGTH="131072")
        with (tempfile.TemporaryDirectory(dir=ROOT) as folder,
              patch("runtime.project.ROOT", Path(folder)), patch.dict(os.environ, env, clear=True)):
            record, = await run_batch(["A01"], Library(), Worker(), lambda _: None,
                                      team_type=OpenCode, collaboration="single", deadline=20)
            self.assertEqual(record["status"], "incomplete_no_submit", record)
            first, second = server.prompts
            self.assertEqual(first[0], second[0])
            for _, request in server.prompts:
                self.assertEqual(request.get("max_tokens"), 40960)
            events = Path(folder) / "runs" / record["id"] / "events.jsonl"
            limits, = (e for e in map(json.loads, events.read_text().splitlines()) if e["event"] == "opencode_limits")
            self.assertEqual(limits["limits"], dict(context=98304, input=90112, output=40960))
            self.assertNotIn("task", [t["function"]["name"] for t in first[1]["tools"]])
            self.assertIn("No report was submitted", json.dumps(second[1]["messages"]))
            log = Path(folder) / "runs" / record["id"] / "opencode.jsonl"
            self.assertEqual(log.read_text().count("No submission."), 2)

    async def test_native(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        server.tools = []
        server.sampling = []
        server.experiments = []
        server.documents = {}
        server.formats = {}
        server.pages = []
        server.handoffs = []
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        trace = Path(tmp.name) / "requests.jsonl"
        proxy = subprocess.Popen(
            ["node", str(ROOT / "scripts/trace.mjs"), "0",
             f"http://127.0.0.1:{server.server_port}", str(trace)],
            stdout=subprocess.PIPE, text=True,
        )
        self.addCleanup(proxy.stdout.close)
        self.addCleanup(proxy.wait)
        self.addCleanup(proxy.terminate)
        port = int(proxy.stdout.readline())
        env = dict(
            OTB_BASE_URL=f"http://127.0.0.1:{port}/v1",
            OTB_MODEL="test",
            OTB_CONTEXT_LENGTH="32768",
            OTB_OUTPUT_LENGTH="8192",
            OTB_METADATA="1",
            OTB_GENERATION='{"seed": 17, "top_p": 0.83}',
        )
        with (
            tempfile.TemporaryDirectory(dir=ROOT) as folder,
            patch("runtime.project.ROOT", Path(folder)),
            patch.dict(os.environ, env, clear=True),
        ):
            os.environ["PATH"] = "/usr/bin:/bin"
            service = ChatCompletions.from_env()
            self.addAsyncCleanup(service.client.aclose)
            library = Library()
            (record,) = await run_batch(
                ["A01"],
                library,
                Pool() if sys.platform == "linux" else Worker(),
                lambda _: JsonAgent(service),
                team_type=OpenCode,
                deadline=12, audit="sample",
            )
            self.assertEqual(record["status"], "accepted")
            handoff, = server.handoffs
            self.assertIn("published the sample size as delegated", handoff)
            self.assertIn("Verified experiment results", handoff)
            self.assertIn('"n": 30000', handoff)
            self.assertIn('"name": "delegated"', handoff)
            self.assertEqual(set(server.sampling), {(17, 0.83)})
            self.assertEqual(record["usage"]["spawned"], 2)
            self.assertEqual(record["collaboration"]["tasks"], 3)
            self.assertEqual(record["collaboration"]["resume_requests"], 1)
            self.assertEqual(record["collaboration"]["unclosed_tasks"], [])
            self.assertEqual(record["usage"]["calls"]["review"], 1)
            self.assertEqual(record["usage"]["calls"]["judge"], 1)
            self.assertEqual(len(record["collaboration"]["experimental_contributors"]), 2)
            self.assertEqual(record["collaboration"]["cross_member_experiment_edges"], 2)
            self.assertEqual(len(server.pages), 2)
            self.assertEqual("".join(server.pages), library.read("2108.04884")[:24000])
            self.assertEqual(record["usage"]["manuscript_errors"], {"review": 1})
            self.assertEqual(record["usage"]["review_rounds"], 1)
            self.assertEqual(record["usage"]["by_member"]["lead"]["prompt_tokens"], 160)
            self.assertEqual(server.formats["reviewer"], {"type": "json_object"})
            self.assertEqual(server.formats["judge"]["type"], "json_schema")
            schema = server.formats["judge"]["json_schema"]["schema"]
            self.assertEqual(schema["properties"]["closure"]["required"], ["R1"])
            self.assertEqual(set(server.documents), {"research_submit", "research_review"})
            for schema in server.documents.values():
                self.assertFalse(schema.get("required"))
                self.assertTrue({"revision", "edits", "manuscript_markdown"} <= schema["properties"].keys())
                self.assertNotIn("claims", schema["properties"])
            self.assertNotIn("cached_tokens", record["usage"]["by_member"]["lead"])
            self.assertIn("task", server.tools[0])
            experiment = server.experiments[0]
            self.assertIn("AGEP", experiment["description"])
            self.assertNotIn("predict", experiment["parameters"]["properties"])
            script = experiment["parameters"]["properties"]["script"]
            self.assertIn("report(", script["description"])
            for names in server.tools:
                self.assertTrue(
                    all(
                        n.startswith("research_") or n in {"task", "todowrite"}
                        for n in names
                    )
                )
            run = Path(folder) / "runs" / record["id"]
            events = list(
                map(json.loads, (run / "events.jsonl").read_text().splitlines())
            )
            rows = list(map(json.loads, trace.read_text().splitlines()))
            for event in events:
                if event["event"] in {"opencode_tool", "opencode_tool_error", "opencode_task_start", "manuscript_error"}:
                    self.assertTrue(event.get("turn_id") and event.get("call"), str(event)[:300])
            copies = [e for e in events if e["event"] == "working_copy"]
            self.assertEqual([(e["revision"], e["edits"]) for e in copies], [(1, 0), (2, 1), (2, 0), (3, 1)])
            self.assertEqual(len(rows), record["usage"]["calls"]["team"] + 2)
            self.assertTrue(all(r.get("depth") is not None for r in rows), rows)
            self.assertTrue(all(r.get("block_hashes") for r in rows))
            workload = analyze(events, rows)
            self.assertEqual(workload["total"]["attempts"], len(rows))
            self.assertEqual(workload["online"]["attempts"], len(rows) - 1)
            self.assertEqual(workload["offline"]["attempts"], 1)
            self.assertEqual(workload["by_activity"]["preflight"]["attempts"], 1)
            self.assertEqual(workload["collaboration"]["delegates"], 2)
            self.assertEqual(workload["collaboration"]["tasks"], 3)
            self.assertEqual(len(workload["collaboration"]["task_elapsed_s"]), 3)
            self.assertEqual(len(workload["workflow"]["after_review"][0]["resumed_members"]), 1)
            self.assertEqual(workload["reuse"]["sleep_resume"]["delegated_sessions"], 2)
            self.assertEqual(workload["reuse"]["sleep_resume"]["resumed_sessions"], 1)
            self.assertEqual(workload["reuse"]["sleep_resume"]["sleeping_never_resumed"], 1)
            self.assertGreater(workload["reuse"]["prefix_reuse"]["measured_intra"], 0)
            self.assertEqual(workload["topology"]["rework_type"], "local_experiment")
            self.assertEqual(len({r["attempt_id"] for r in rows}), len(rows))
            self.assertEqual(len({r["request_id"] for r in rows}), len(rows))
            self.assertTrue(all(r.get("run") == record["id"] and r["done"] for r in rows), rows)
            self.assertCountEqual(
                [(r["turn_id"], r["session"]) for r in rows if "session" in r],
                [(e["turn_id"], e["session"]) for e in events if e["event"] == "opencode_turn"],
            )
            self.assertEqual({r["member"] for r in rows if "member" in r}, {"reviewer", "judge"})
            self.assertTrue(all(r["ttft_s"] <= r["elapsed_s"] for r in rows))
            original = json.loads((run / "draft_claims.json").read_text())[0]
            revised = json.loads((run / "responses.json").read_text())["R1"]
            self.assertIn("csv.DictReader", revised["explanation"])
            self.assertNotIn("ex", revised)
            self.assertIn("30000 [@", (run / "paper.md").read_text())
            final, = json.loads((run / "claims.json").read_text())
            self.assertEqual(final["receipt"], revised["receipt"])
            self.assertEqual(final["value"], 30000)
            self.assertNotEqual(original["receipt"], revised["receipt"])
            self.assertEqual((run / revised["receipt"] / "experiment.py").read_text(), RECOUNT)
            self.assertIn("Sample rows", (run / "paper.md").read_text())
            lookups = [e for e in events if e["event"] == "library"]
            self.assertEqual([e["action"] for e in lookups], ["search", "read", "read"])
            self.assertEqual(lookups[-1]["params"]["offset"], len(server.pages[0]))
            for lookup in lookups:
                self.assertNotEqual(lookup["member"], "lead")
                self.assertGreater(lookup["size"], 2)
