"""Run the native OpenCode CLI against one isolated Research project."""

import asyncio
import json
import os
import signal
import tempfile
from pathlib import Path
from uuid import uuid4

from ..batch import NoSubmission
from ..evidence import encode
from ..project import tool_context
from ..sandbox import temp_root
from ..team import ReviewError, Team
from ..library import paper_citation

HERE = Path(__file__).parent
CLI = HERE / "node_modules/.bin/opencode"


class OutputPages:
    """Keep oversized replies readable by their original session, including on resume."""

    def __init__(self, spool):
        self.spool = spool
        self.index = {}

    def render(self, session, method, result):
        # OpenCode 1.19.6 discards even the first line if it alone exceeds 50 KiB.
        text = result if method == "task_end" and isinstance(result, str) else encode(result)
        data = text.encode()
        if len(data) <= 51_200 and data.count(b"\n") < 2_000:
            return data

        # JSON escaping costs at most six bytes per character. Index whole Unicode
        # fragments in one project-local temporary file, never a caller-supplied path.
        output_id = uuid4().hex
        offsets = [self.spool.seek(0, os.SEEK_END)]
        for start in range(0, len(text), 8_000):
            self.spool.write(text[start:start + 8_000].encode())
            offsets.append(self.spool.tell())
        self.index[session, output_id] = offsets
        first = self.read(session, output_id, 1)
        if method == "experiment" and "receipt" in result:
            first.update(receipt=result["receipt"], status=result["status"])
            if "metrics" in result:
                first.update(metric_count=result.get("metric_count", len(result["metrics"])),
                             lookup="Use research_evidence with the receipt or metric names.")
        if method == "review" and isinstance(result, list):
            optional = sum(isinstance(item, dict) and item.get("kind") == "suggestion" for item in result)
            first.update(issue_count=len(result) - optional, suggestion_count=optional)
        return encode(first).encode()

    def read(self, session, output_id, page):
        offsets = self.index.get((session, output_id))
        if not offsets or type(page) is not int or not 1 <= page < len(offsets):
            raise ValueError("Unknown output or page for this session. Pass next to research_output.")
        start, end = offsets[page - 1:page + 1]
        self.spool.seek(start)
        fragment = self.spool.read(end - start).decode()
        view = dict(output_id=output_id, page=page, pages=len(offsets) - 1, fragment=fragment)
        if page < view["pages"]:
            view.update(continue_with="research_output", next=dict(output_id=output_id, page=page + 1))
        return view


def generation_options():
    """Use the same output limit in the provider, request hook and run summary."""
    options = json.loads(os.getenv("OTB_GENERATION", "{}"))
    if not isinstance(options, dict):
        raise ValueError("OTB_GENERATION must be a JSON object")
    if "max_tokens" not in options and os.getenv("OTB_OUTPUT_LENGTH"):
        options["max_tokens"] = int(os.environ["OTB_OUTPUT_LENGTH"])
    if "max_tokens" in options:
        limit = options["max_tokens"]
        if type(limit) is not int or limit <= 0:
            raise ValueError("Use a positive integer output token limit")
    return options


def model_limits():
    if not os.getenv("OTB_CONTEXT_LENGTH"):
        return None
    context = int(os.environ["OTB_CONTEXT_LENGTH"])
    output = generation_options().get("max_tokens", context)
    # Reserve output against the actual server window, even when the native
    # context setting is smaller than that window.
    input_limit = context
    if os.getenv("OTB_SERVER_CONTEXT_LENGTH"):
        input_limit = min(context, int(os.environ["OTB_SERVER_CONTEXT_LENGTH"]) - output)
    if input_limit <= 0:
        raise ValueError("Leave room for input tokens in OTB_SERVER_CONTEXT_LENGTH")
    return dict(context=context, input=input_limit, output=output)


def config(collaboration="auto", brief="", *, base_url=None, tool_guidance=False):
    model = os.environ["OTB_MODEL"]
    spec = {"name": model, "tool_call": True}
    if limits := model_limits():
        spec["limit"] = limits
    return {
        "model": "otb/" + model,
        "small_model": "otb/" + model,
        "enabled_providers": ["otb"],
        "autoupdate": False,
        "share": "disabled",
        "plugin": [(HERE / "research.mjs").as_uri()],
        "permission": {
            "*": "deny",
            "task": "deny" if collaboration == "single" else "allow",
            "todowrite": "allow",
            "research_*": "allow",
            "doom_loop": "allow",
        },
        "agent": {
            "general": {
                "mode": "subagent",
                "permission": {
                    "task": "deny",
                },
                "prompt": (("This is a fresh project. Example receipt IDs in documentation are not real. "
                            "To obtain numbers run research_experiment with executable Python and inputs=[] first. "
                            "Read the data directly using os.environ['OTB_DATA']. Report metrics with report({...}). "
                            "Check group sizes before computing differences. If a group is empty, inspect the "
                            "data selection before retrying. Report finite numeric measurements, not lists. "
                            "Only use research_evidence with a receipt returned by an actual tool. "
                            "For literature use research_search followed by research_read. "
                            "Never repeat an empty query. Return findings to the lead promptly.\n"
                            if tool_guidance else "") +
                    "You are a researcher in this project. Investigate your assigned question "
                    "using research_* tools. Read the actual sources you cite with research_read. "
                    "Report each key finding with its population, split, limitations, artifact name "
                    "and the exact numeric citation returned by research_experiment, e.g. "
                    "0.7061 [@r123:accuracy]. Never give only a placeholder. Distinguish overall values, "
                    "subgroup values and differences. Only the lead can delegate tasks, review or submit.\n" + brief
                ),
            },
        },
        "provider": {
            "otb": {
                "npm": "@ai-sdk/openai-compatible",
                "name": "OffTheBench",
                "options": {
                    "baseURL": (base_url or os.environ["OTB_BASE_URL"]).rstrip("/"),
                    "apiKey": "{env:OTB_API_KEY}",
                },
                "models": {model: spec},
            }
        },
    }


class OpenCode(Team):
    mode = "opencode"

    def manuscript_status(self):
        """Expose only the lead's working state, never evaluation results or private notes."""
        state = self.manuscript.read()
        rev = state["revision"]
        state["review_complete"] = self.issues is not None
        if not state["has_draft"]:
            state["next"] = "Write manuscript_markdown in research_review. Omit revision and edits."
        elif self.reviewing:
            state["next"] = "A review is in progress. Wait for the review to return."
        elif self.issues is None:
            state["next"] = ("No review yet. Correct the draft and call research_review. "
                             "Use a new full manuscript_markdown alone OR the saved revision with edits. "
                             "If already corrected, call research_review with only the revision.")
            state["review_saved"] = {"revision": rev}
            state["inspect"] = {"line": 1, "count": 12, "revision": rev}
        else:
            state["next"] = "Resolve the review issues before research_submit. Use revision with responses."
            state["missing_responses"] = [x["id"] for x in self.issues if x["id"] not in state["response_ids"]]
        return state

    async def dispatch(self, member, session, method, args):
        p = self.p
        if member not in p.members:
            if self.collaboration == "single":
                raise PermissionError("Single-agent control")
            p.spawn_member(
                member,
                args.get("agent", "general"),
                "OpenCode task",
                [k for k in self.shared if not p.evidence.nodes[k]["stale"]],
            )
        if method in ("task_start", "task_end"):
            if method == "task_start":
                if member != "lead":
                    raise PermissionError("Only the lead can delegate or resume tasks")
                if self.collaboration == "static":
                    if args.get("resume"):
                        raise PermissionError("Static workflow does not resume sleeping members")
                    if p.reviews:
                        raise PermissionError("Static workflow does not delegate after review")
                    if getattr(self, "static_tasks", 0) >= 2:
                        raise PermissionError("Static workflow uses a fixed team of 2 researchers")
                    self.static_tasks = getattr(self, "static_tasks", 0) + 1
                p.event("opencode_" + method, member, session=session, **args)
                return {"ok": True}
            output = args.pop("output", "")
            summary = p.task_evidence(member, args.get("task_id"), output)
            p.event("opencode_task_end", member, session=session, **args,
                    receipts=[item["receipt"] for item in summary])
            if summary:
                output += "\n\nVerified experiment results:\n" + encode(summary)
            delegate = args.get("task_id")
            if (getattr(p, "tool_guidance", False) and member == "lead"
                    and delegate in p.members and delegate != "lead"):
                citations = [paper_citation(key) for key in sorted(p.read_papers.get(delegate, ()))[:8]]
                if citations:
                    output += "\n\nPapers read in this session. Cite only relevant sources using the exact tags: "
                    output += encode(citations)
            return output
        if method == "turn":
            p.calls["team"] += 1
            p.tokens[member]["calls"] += 1
            p.event("opencode_turn", member, session=session, **args)
            return {"depth": p.depth(member)}
        if method == "finish":
            if member == "lead":
                self.lead_finish = args.get("reason")
            p.event("opencode_finish", member, part=args)
            t = args["tokens"]
            # OpenCode normalizes cache misses and absent cache metadata to zero.
            # Keep that field in the native trace, separate from service measurements.
            totals = p.tokens[member]
            for key, n in (
                (
                    "prompt_tokens",
                    t["input"] + t["cache"]["read"] + t["cache"]["write"],
                ),
                ("completion_tokens", t["output"] + t["reasoning"]),
            ):
                totals[key] += n
                totals[key + "_reports"] += 1
            return
        p.event("opencode_tool", member, session=session, tool=method, args=args)
        p.observe(member, session, dict(tool=method, args=args), {})
        if (getattr(p, "tool_guidance", False) and method == "evidence"
                and not p.calls["experiments"]):
            raise ValueError("This project has no experiments yet. The evidence search is empty. "
                             "Run research_experiment first, or delegate it if you are the lead. "
                             "Use research_search for published literature.")
        if self.final is not None:
            raise ValueError("Paper already submitted")
        if method == "experiment" and "export" in args:
            raise ValueError('Remove export from tool arguments. In the Python script use report(metrics, '
                             'table=df) or write OTB_OUTPUT_FILE and call report(metrics, export="csv") '
                             '(also json or parquet). No experiment ran.')
        if method == "output":
            return self.outputs.read(session, **args)
        if method in ("submit", "share", "review", "draft", "edit", "invalidate") and member != "lead":
            raise PermissionError("Lead action")
        if method == "share":
            names = args["names"]
            p.inputs("lead", names)
            self.shared.update(names)
            for actor in p.members.values():
                actor.reads.update(names)
            p.event("share", member, names=names)
            return names
        if method == "submit":
            self.final = self.submit(args)
            return "Submitted"
        if method == "artifact":
            if args.get("name") == "":
                args = {}
            if args.get("name") == "OTB_DATA" and "OTB_DATA" not in p.evidence.nodes:
                raise ValueError("Read os.environ['OTB_DATA'] inside research_experiment with inputs=[]")
        if method == "artifact" and member != "lead":
            # Only published experiments are discoverable. A read grants access
            # to this one immutable artifact, including for downstream inputs.
            available = {
                k: n for k, n in p.evidence.nodes.items()
                if n["receipt_id"] and not n["stale"]
            }
            name = args.get("name")
            if name is None:
                return {
                    **{k: dict(receipt=n["receipt_id"], stale=False) for k, n in available.items()},
                    **p.artifacts(member),
                }
            for key, node in available.items():
                if name in (key, node["receipt_id"]) and key not in p.members[member].reads:
                    p.members[member].reads.add(key)
                    p.event("share", member, names=[key], source=node["member"], mode="read")
                    break
        return await self.act(member, method, args)

    async def handle(self, reader, writer):
        try:
            raw = await reader.readline()
            if not raw:
                return
            request = json.loads(raw)
            session = request["session"]
            if self.root is None:
                self.root = session
            member = "lead" if session == self.root else session
            token = tool_context.set(request.pop("context", {}))
            try:
                result = await self.dispatch(member, **request)
            except (ValueError, KeyError, TypeError, PermissionError, ReviewError) as exc:
                result = {"tool_error": str(exc)}
                if (getattr(self.p, "tool_guidance", False) and member == "lead"
                        and request["method"] in {"review", "edit", "draft", "submit"}):
                    result["working_copy"] = self.manuscript_status()
                self.p.event(
                    "opencode_tool_error",
                    member,
                    session=session,
                    tool=request["method"],
                    error=str(exc),
                )
            finally:
                tool_context.reset(token)
            writer.write(self.outputs.render(session, request["method"], result))
            await writer.drain()
        finally:
            writer.close()

    async def research(self):
        self.root = self.final = self.lead_finish = None
        self.shared = set()
        self.static_tasks = 0
        p = self.p
        brief = getattr(p, "client_brief", p.brief)
        prompt = self.organization() + "\n" + brief
        if getattr(p, "tool_guidance", False):
            prompt += ("\nThere are no precomputed experimental results. Delegate executable Python analysis "
                       "of OTB_DATA and literature retrieval using task. Example IDs are placeholders only. "
                       "Use actual returned evidence identifiers. Do not repeat empty searches. "
                       "Use a literal citation returned by the library, in single brackets, inside the paper. "
                       "A failed preflight is not a completed review. Inspect working_copy. "
                       "Never mix manuscript_markdown and revision. For local corrections, use research_edit "
                       "with the current revision and a nonempty edits array. Then call research_review "
                       "with just the new revision. Do not retry unchanged invalid arguments.")
        if self.collaboration == "static":
            prompt += (
                "\nFollow the fixed static two-researcher workflow: issue two parallel task calls "
                "(subagent_type=general) in ONE assistant message — one for literature/methods and one for "
                "experiments — then draft and call research_review once. After review, do not spawn or "
                "resume subagents; address issues directly and call research_submit."
            )
        elif self.collaboration != "single":
            prompt += (
                "\nFor independent questions issue multiple task calls in ONE assistant message "
                "so the researchers run concurrently. Use subagent_type=general and describe "
                "the research question and comparable evaluation conditions. Ask for exact values, citations and scope. "
                "Reuse the returned task_id to resume that researcher for follow-up or review issues."
            )
        if self.collaboration == "mas":
            prompt += (
                "\n这是多智能体研究委托。主会话负责规划、汇总、送审与改稿，不能直接调用 research_experiment；"
                "请把可独立调查的科学问题在同一轮用多个 task 并发派发给研究成员，由成员调用研究工具并返回可引用的证据。"
                "收到审稿意见后，纯表述或范围修订请直接用 research_draft 与 research_edit 改稿；"
                "如需补充实验或核查既有分支，请优先传入对应成员的 task_id 恢复该休眠成员，仅在新方向时派发新成员。"
            )
        prompt += (
            "\nUse research_* tools."
            + ("" if self.collaboration == "mas" else " Run Python via research_experiment with inputs=[] for OTB_DATA.")
            + " Use research_evidence to compare the team's results by metric and slice. "
            "写论文时直接把 insert 放在数值的位置，例如总体准确率为 [[r123:accuracy]]，两组差值为 [[r456:gap]]。"
            "系统自动填入签名数值及引用。区分总体和子群、训练和测试、水平和差值。缺少差值时分别引用两组数据或补做实验。"
            "Send the full report in manuscript_markdown to "
            "research_review. Use research_draft to read the current revision. Save changes with research_edit "
            "and pass its revision to research_review or research_submit. Reply to core and claim IDs. Support, narrow or withdraw disputed extra claims. Suggestions are optional."
        )
        tmp = temp_root()
        with tempfile.TemporaryDirectory(prefix="otb-", dir=tmp) as home, tempfile.TemporaryFile(dir=tmp) as spool:
            self.outputs = OutputPages(spool)
            socket = Path(home) / "tools.sock"
            cfg = Path(home) / ".config/opencode"
            cfg.mkdir(parents=True)
            (cfg / "node_modules").symlink_to(HERE / "node_modules")
            (cfg / "package.json").write_bytes((HERE / "package.json").read_bytes())
            (cfg / "package-lock.json").write_bytes(
                (HERE / "package-lock.json").read_bytes()
            )
            # OpenCode otherwise clamps the provider output limit to 32,000.
            generation = generation_options()
            p.event("opencode_limits", limits=model_limits(), output_limit=generation.get("max_tokens"))
            env = dict(
                OTB_DATA_DESCRIPTION=p.task.data_description,
                OTB_PREDICTION_DESCRIPTION=p.task.prediction_description,
                OTB_RUN=p.run.name if os.getenv("OTB_METADATA") == "1" else "",
                HOME=home,
                TMPDIR=home,
                PATH=os.environ["PATH"],
                OTB_SOCKET=str(socket),
                OTB_API_KEY=os.getenv("OTB_API_KEY", "local"),
                OPENCODE_DISABLE_PROJECT_CONFIG="1",
                OPENCODE_DISABLE_DEFAULT_PLUGINS="1",
                OPENCODE_DISABLE_MODELS_FETCH="1",
                OPENCODE_DISABLE_AUTOUPDATE="1",
                OTB_GENERATION=json.dumps(generation),
                OTB_COLLABORATION=self.collaboration,
                OPENCODE_CONFIG_CONTENT=json.dumps(config(
                    self.collaboration, brief, base_url=getattr(p, "service_url", None),
                    tool_guidance=getattr(p, "tool_guidance", False)
                )),
            )
            # The project owns pending review and experiment tasks through cancellation.
            async with asyncio.TaskGroup() as group:

                def accept(reader, writer):
                    group.create_task(self.handle(reader, writer))

                server = await asyncio.start_unix_server(
                    accept, path=socket, limit=8 * 1024**2
                )
                async with server:
                    code = await self.run_cli(prompt, home, env)
                    if not code and self.final is None and self.root:
                        p.event("submission_reminder", session=self.root, reason=self.lead_finish)
                        notice = ("The previous output hit the token limit. Resume from the saved work. "
                                  if self.lead_finish == "length" else "")
                        code = await self.run_cli(
                            notice + "No report was submitted. Complete the pending research and review, "
                            "then call research_submit with the report or its revision and responses.",
                            home, env, resume=self.root,
                        )
            if code:
                raise RuntimeError(
                    f"OpenCode exited {code}. See opencode.jsonl and opencode.log"
                )
            if self.final is None:
                if self.lead_finish == "length":
                    raise NoSubmission("Output token limit reached before research_submit")
                raise NoSubmission("OpenCode exited without research_submit")
            return self.final

    async def run_cli(self, prompt, home, env, resume=None):
        run = self.p.run
        with (
            (run / "opencode.jsonl").open("ab") as out,
            (run / "opencode.log").open("ab") as log,
        ):
            proc = await asyncio.create_subprocess_exec(
                CLI,
                "run",
                "--format",
                "json",
                *(["--session", resume] if resume else ["--title", self.p.task.commission]),
                prompt,
                cwd=home,
                env=env,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=out,
                stderr=log,
                start_new_session=True,
            )
            try:
                return await proc.wait()
            finally:
                if proc.returncode is None:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    await proc.wait()
