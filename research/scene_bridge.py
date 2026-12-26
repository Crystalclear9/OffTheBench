"""Single-commission adapter. All online projects share one library and one bounded CPU pool."""
import asyncio
import hashlib
import json
import os
import secrets
from contextlib import AsyncExitStack
from pathlib import Path

from runtime.adapter import ChatCompletions, JsonAgent
from runtime.batch import deliver, evaluate
from runtime.evidence import save
from runtime.library import Library
from runtime.opencode import OpenCode, generation_options
from runtime.project import Project, signing_key, tool_context
from runtime.sandbox import Pool
from runtime.team import Team
from queries import CASES


def version(folder):
    names = ["paper.md", "claims.json", "responses.json", "review.json"]
    return hashlib.sha256(b"".join(hashlib.sha256((folder / name).read_bytes()).digest()
                                   for name in names)).hexdigest()


class MeasuredProject(Project):
    def __init__(self, *args, emit, **kwargs):
        self.emit, self.issues = emit, set()
        super().__init__(*args, **kwargs)

    def event(self, kind, member="lead", **fields):
        super().event(kind, member, **fields)
        if kind == "review_complete":
            self.emit("review.completed", member=member, round=fields.get("round"),
                      issues=len(fields["issues"]))
            for issue in fields["issues"]:
                name = issue["id"]
                if name not in self.issues:
                    self.issues.add(name)
                    self.emit("need.open", ref=name, trigger="review", member=member,
                              round=fields.get("round"))
            return
        mapping = {
            "spawn_member": "member.join", "sleep": "member.sleep",
            "reopen_member": "member.resume", "merge_handoff": "member.handoff",
            "cancel_member": "member.cancel", "tool_start": "tool.start",
            "tool_end": "tool.end", "tool_obsolete": "tool.obsolete",
            "tool_cancelled": "tool.cancelled", "opencode_task_start": "delegate.start",
            "opencode_task_end": "delegate.end", "invalidate": "evidence.invalidated",
            "library": "library.read", "opencode_tool": "client.tool",
            "opencode_tool_error": "client.tool_error", "opencode_turn": "client.turn",
            "opencode_finish": "client.finish", "compact": "context.compact",
        }
        if kind in mapping:
            info = {k: v for k, v in (tool_context.get() | fields).items() if k in
                    {"role", "name", "session", "method", "tool", "receipt", "status", "queue_s",
                     "elapsed_s", "cpu_s", "resume", "task_id", "peak_rss_kib", "job_id", "call", "turn_id"}}
            if kind.startswith("tool_"):
                info["call_id"] = fields.get("name")
            if kind == "opencode_tool":
                info["method"] = info.get("tool")
            self.emit(mapping[kind], member=member, **info)


class Engine:
    def __init__(self):
        self.library = Library()
        self.key = signing_key()
        self.pool = Pool(int(os.getenv("OTB_SLOTS", "2")),
                         threads=int(os.getenv("OTB_CPU_THREADS", "2")))
        self.offline = self.pool.offline_pool()

    @staticmethod
    def available_cases():
        # Do not pass hidden paths, contents or reference answers to the client.
        private = Path(__file__).resolve().parent / "private"
        for code, task in CASES.items():
            if not task.data.is_file() or not task.full_data.is_file():
                continue
            if task.track == "controlled":
                if hasattr(task, "evaluation_root"):
                    if not (task.evaluation_root / "signals.json").is_file():
                        continue
                    if not (task.evaluation_root / task.panel / "data.csv").is_file():
                        continue
                elif not (private / "panels" / (task.panel + ".csv")).is_file():
                    continue
            yield code

    def describe(self, requested):
        available = set(self.available_cases())
        files = {}
        descriptors = {}
        for key, full in requested:
            if key not in available:
                continue
            task = CASES[key]
            path = task.full_data if full else task.data
            if path not in files:
                with path.open("rb") as f:
                    files[path] = hashlib.file_digest(f, "sha256").hexdigest()
            entry = descriptors.setdefault(key, {
                "live_only": getattr(task, "live_only", False),
                "brief_sha256": hashlib.sha256(task.brief().encode()).hexdigest(),
            })
            entry["full" if full else "short"] = files[path]
        return descriptors

    async def run(self, spec, emit, submitted):
        code = spec["case_ref"]
        if code not in CASES:
            raise ValueError("unknown research case")
        opts = spec["options"]
        client = opts.get("client", "opencode")
        strategy = opts.get("collaboration", "mas")
        if client not in ("pilot", "opencode", "team") or strategy not in ("mas", "single", "auto", "static"):
            raise ValueError("unknown research client or collaboration mode")
        target = Path(spec["workdir"]) / ("study-" + secrets.token_hex(8))
        project = MeasuredProject(code, self.library, self.pool, self.key, emit=emit,
                                  full_data=opts.get("full_data", False), run_dir=target)
        brief_sha = hashlib.sha256(project.brief.encode()).hexdigest()
        if (opts.get("data_sha256", project.snapshot) != project.snapshot or
                opts.get("brief_sha256", brief_sha) != brief_sha):
            project.close()
            raise ValueError("Research task changed after preflight")
        project.sandbox_config = dict(online=self.pool.config(), offline=self.offline.config())
        project.tool_guidance = opts.get("tool_guidance", False)
        if opts.get("show_input_schema", False):
            # Redisplay only the schema already exposed by the research_experiment tool.
            project.client_brief = (project.brief + "\n\nRuntime data contract\n"
                                    + project.task.data_description
                                    + "\nEach research_experiment is a fresh Python interpreter. "
                                      "Import os and pandas as pd inside each script. Do not append a filename. "
                                      "Derive missing columns from available fields where appropriate. "
                                      "Use report(dict_of_measured_values) to return results.")
            emit("context.schema", source="research_experiment", member="team")
        emit("research.ready", instance=code, study=target.name, input_sha256=project.snapshot,
             scale=project.data_scale, client=client, collaboration=strategy)
        async with AsyncExitStack() as stack:
            backend = {}
            def connect(url):
                api = ChatCompletions(url, spec["model"], generation=generation_options(), metadata=True)
                stack.push_async_callback(api.client.aclose)
                return api

            def agent(member):
                return JsonAgent(backend[member if member in ("reviewer", "judge") else "team"])

            try:
                team = None
                if client != "pilot":
                    project.service_url = spec["routes"]["team"]
                    backend.update(team=connect(project.service_url), reviewer=connect(spec["routes"]["reviewer"]))
                    team = (OpenCode if client == "opencode" else Team)(project, agent)
                    team.collaboration = strategy
                try:
                    result = await deliver(project, team, spec["remaining"])
                except Exception as exc:
                    result = exc
                if isinstance(result, Exception):
                    record = await evaluate(project, team, result, spec["remaining"])
                    return dict(status={"timeout": "timeout", "incomplete_no_submit": "incomplete"}.get(
                        record["status"], "error"), reason=record["status"])
                doc, _ = result
                for issue, response in doc.get("responses", {}).items():
                    if issue in project.issues and response.get("explanation"):
                        emit("need.used", ref=issue, action=response.get("action"),
                             receipt=response.get("receipt"), source="submitted_response")
                digest = version(target)
                judge_route = await submitted(digest)
                if digest != version(target):
                    return dict(status="unverified", reason="changed manuscript")
                if team:
                    backend["judge"] = connect(judge_route)
                project.pool = self.offline
                record = await evaluate(project, team, result, spec["remaining"], audit="full")
                assessment = target / "assessment.json"
                accepted = (record["status"] == "accepted" and digest == version(target)
                            and assessment.is_file() and json.loads(assessment.read_text())["accepted"])
                if not accepted:
                    return dict(status="rejected" if record["status"] == "quality_failed" else "unverified",
                                reason=record["status"])
                save(target / "receipt.json", dict(version=digest, case=code, accepted=True,
                     manuscript="paper.md", assessment="assessment.json", data_sha256=project.snapshot,
                     brief_sha256=brief_sha, assessment_sha256=hashlib.sha256(assessment.read_bytes()).hexdigest()))
                return dict(status="accepted", delivery_id=digest, evidence_ref=target.name + "/receipt.json")
            finally:
                if not project.log.closed:
                    project.close()
