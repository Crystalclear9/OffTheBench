"""Action loop for live agents. The lead decides which investigations run and when."""

import asyncio
from itertools import islice

import httpx

from .adapter import InferenceError, InvalidReply, JsonReply, verdict_schema
from .assessment import (
    cited_papers,
    MECHANISMS,
    JudgeFormatError,
    citation,
    contribution_groups,
    packet,
    prepare_manuscript,
    record,
    review_page,
    validate_issues,
    validate_responses,
    verdict_error,
    verdict_schema_for,
)
from .evidence import MEASUREMENT_PAGE_SIZE, encode
from .library import library_params
from .manuscript import Manuscript

CONTRACT = """
On a summary request, return only {"summary":"..."}.
On every other turn return one JSON action with keys tool and args. Each args object uses these field names.
Shared tools (use English keywords for the English literature index)
search(query,k=6,paper_id=null), info(paper_id), contents(paper_id),
read(paper_id,section=null,part="text",offset=0) with part text, tables or references.
Use the section ID from search or contents. Pass next to read to continue a long text.
artifact() lists accessible publications. artifact(name) reads a note or experiment by name or receipt.
Use evidence(query="",offset=0) to compare results. Optional receipt and metric filters match exact identifiers.
Use the returned [[receipt:metric]] in place of a number. The runtime inserts the signed value and citation.
Use artifact(name, citations=true) for explicit numeric citations, or source=true for code and files.
After the initial inventory, artifacts contains changes only. Use artifact() for the full list.
publish(name,content,inputs), inspect_figure(receipt),
experiment(name,script,inputs), ledger(target_id,aspect=null),
register_evidence(target_id,aspect,receipt,metric,slice="").
Use the ledger to share selected measurements by exact metric key. The ledger uses the signed value.
Each experiment has fresh paths. Use os.environ['TMPDIR'], never /tmp. Do not import or overwrite report or artifacts.
To reuse an export pass inputs=["prior"] and read artifacts["prior"] or artifacts["prior"]["rows.csv"] in Python.
Only export for reuse. Use report(metrics, table=df) or report(metrics, tables={"rows": df, "groups": groups}).
For manual CSV, JSON or Parquet exports, write named files in os.environ["OTB_OUTPUT_DIR"] before report(metrics).
For one manual file write os.environ["OTB_OUTPUT_FILE"] and declare export="csv", "json" or "parquet".
Report comparisons as A = [[r123:a]] vs B = [[r123:b]]. Ledger annotations are optional.
See the commission for any additional experiment arguments.
Plot may be {"panels":[{"title":"Rate","kind":"line","labels":["a","b"],"series":{"x":["k1","k2"]}}]}.
Kinds are dot, bar, line. Use one unit per panel. Use a fresh name per publication.
The runtime owns paper.draft, review and paper.final.
The Python script reads the public input at os.environ['OTB_DATA'] and authorized artifacts from inputs.json.
Call report({"name":0.42}, plot=["name"]) once with finite numeric metrics.
Text and list labels are returned separately. Nested groups use dotted keys, e.g. {"test":{"auc":0.8}} yields test.auc.
For exploration, print plain text without report. This returns a log, not a citable artifact.
Plot is optional. Original JSON stdout scripts also work.
Use deterministic seeds. The sandbox configures numerical library threads via OMP_NUM_THREADS.
A delegated member calls sleep() after publishing. The lead can also call
spawn_member(name,role,goal,reads), cancel_member(name,reason), wait(name), wait_any(names),
merge_handoff(sources,target,mode,summary), reopen_member(name,context),
invalidate(name,reason), review(manuscript_markdown,sources=[]) and submit(manuscript_markdown,responses={},sources=[]).
Send the full manuscript_markdown first. Use sources for published notes only.
The lead can save local changes with edit(revision,edits) or stage responses by issue with edit(revision,responses=...).
Use a unique raw substring in old. Only repeated text needs line and optional end_line (1-based inclusive) matching complete lines.
Use draft() for revision, draft(line=1,count=10) or draft(line=1,end_line=10) for raw text, draft(find="...") for matching lines, or draft(issue="R1") for the request and saved reply.
To review or submit a saved draft, replace manuscript_markdown with revision and optional edits=[{"old":"unique text","new":"replacement"}].
On a revision, responses replaces only the specified issue IDs. Use null to remove a saved reply.
Only completed experiments publish evidence. Never cite failed runs or their logs as results.
The runtime builds structured claims and receipt dependencies from inline citations.
reads, inputs and sources are arrays of artifact names. Handoff mode is continue or summary.
Use reads=[] for new members and inputs=[] for independent work. Each experiment
receives OTB_DATA automatically. Only names in artifacts are valid dependencies.
Use each paper’s citation exactly as returned by search or info ([arxiv:ID], [doi:ID] or [repec:ID]), results as 0.42 [@receipt_id:name] or 25 [@receipt_id:n], figures as ![label](receipt_id/figure.svg).
Use decimal fractions for rates (0.7108). Submit after independent review.
Resolve core issues. Support, narrow or withdraw disputed extra claims. Suggestions are optional.
Answer each required ID with explanation, action (text, narrow, contest, experiment)
and the cited post-review receipt for experimental responses. Independent reviewers see only cited evidence.
"""


def reuse_example(name, export):
    """Give the next experiment a logical file reference, never a sandbox path."""
    path = f"artifacts[{name!r}]"
    if export["format"] == "files":
        path += f"[{min(export['files'])!r}]"
    return dict(inputs=[name], path=path)


class ReviewError(RuntimeError):
    """The review did not complete. The saved manuscript remains available."""


class Team:
    mode = "agent"
    collaboration = "auto"
    max_member_steps = 512
    max_review_steps = 32

    def __init__(self, project, factory):
        self.p, self.factory = project, factory
        self.agents = {}
        self.issues = None
        self.suggestions = []
        self.manuscript = Manuscript()
        self.review_lock = asyncio.Lock()
        self.reviewing = {}
        self.final_credit = None

    @property
    def required_delegates(self):
        if self.collaboration not in {"mas", "static"}:
            return 0
        return self.p.task.mas_delegates

    def organization(self):
        if self.collaboration == "single":
            return "Work independently. Delegation is disabled for this single-agent control."
        if self.collaboration == "auto":
            return "You may delegate independent investigations."
        if self.collaboration == "static":
            return (
                "Follow a fixed static two-researcher workflow. Dispatch one literature researcher and "
                "one experimental analyst in parallel before drafting. Do not spawn additional researchers "
                "or resume sleeping researchers after review. After one review round, revise the manuscript "
                "directly and submit. Cite the analyst's experiment. For independent literature credit, "
                "cite a paper read only by the literature researcher. Other members can check its metadata with info."
            )
        return (
            "You lead a multi-agent research team. Delegate independent investigations in parallel. "
            "Choose the questions, division of work and follow-ups based on the evidence. "
            "The lead coordinates planning, synthesis, review and writing; delegate all Python experiments "
            "to research members instead of running experiments in lead. "
            f"Use contributions from at least {self.required_delegates} distinct delegated researcher(s) "
            "in the report. Include at least one delegated experiment in the cited results "
            "or their inputs. Only papers read by one researcher count as individual literature work. "
            "After review, handle text or scope revisions directly, and resume the relevant sleeping "
            "researcher when follow-up experiments or upstream fixes are needed. "
            "Reconcile conflicting findings and explain the limitations. Reviewers do not count."
        )

    def contributions(self, draft, receipts):
        # Restrict credit to measured dependencies and literature actually read.
        # Attaching an unrelated note via sources cannot qualify an idle session.
        p = self.p
        cited = cited_papers(draft["paper"]) - p.read_papers.get("lead", set())
        graph = p.evidence.ancestors([p.evidence.producer(r) for r in receipts])
        result = {}
        for member in sorted(p.members.keys() - {"lead", "reviewer", "judge"}):
            measurements = []
            for node in graph.values():
                rid = node["receipt_id"]
                if not rid or node["member"] != member:
                    continue
                rec = p.evidence.receipts[rid]
                if rec["member"] != member or rec["status"] != "completed" or not p.evidence.verify(rid):
                    raise ValueError("Evidence integrity " + rid)
                measurements.append(rid)
            papers = sorted(cited.intersection(p.read_papers.get(member, ())))
            if measurements or papers:
                result[member] = dict(receipts=sorted(measurements), papers=papers)
        groups = contribution_groups(result)
        credited = {m: result[m] for group in groups.values() for m in group}
        edges = sum(
            node["member"] != graph[parent]["member"]
            for node in graph.values() if node["receipt_id"]
            for parent in node["inputs"] if graph[parent]["receipt_id"]
        )
        return dict(contributors=credited, **groups, cross_member_experiment_edges=edges)

    async def turn(self, name, agent, history, content, system=CONTRACT):
        """Commit complete turns only. A failed parse still has a real assistant reply."""
        user = dict(role="user", content=encode(content))
        prompt = [dict(role="system", content=system), *history, user]
        try:
            answer = await self.p.decide(agent, name, prompt)
        except InvalidReply as exc:
            if exc.content:
                history.extend([user, dict(role="assistant", content=exc.content)])
            raise
        reply = answer.content if isinstance(answer, JsonReply) else encode(answer)
        history.extend([user, dict(role="assistant", content=reply)])
        return answer

    def start(self, name):
        member = self.p.members[name]
        member.task = asyncio.create_task(self.delegate(name))

    async def delegate(self, name):
        try:
            await self.run_member(name)
        except Exception as exc:
            self.p.members[name].state = "failed"
            self.p.event("member_failed", name, error=str(exc))

    async def run_member(self, name):
        p = self.p
        actor = p.members[name]
        if name not in self.agents:
            self.agents[name] = self.factory(name)
        agent = self.agents[name]
        summary = None
        for _ in range(self.max_member_steps):
            if actor.state != "active":
                return
            if actor.compact:
                actor.compact = False
                try:
                    summary = await self.compact(name, agent)
                except (KeyError, ValueError, TypeError) as exc:
                    p.event("summary_failed", name, error=str(exc))
            inventory = p.artifacts(name)
            state = dict(artifacts={
                k: v for k, v in inventory.items()
                if not actor.messages or actor.sent_artifacts.get(k) != v
            })
            if not actor.messages:
                state.update(brief=p.brief, data=p.task.data_description,
                             role=actor.role, goal=actor.goal)
                if p.task.prediction_description:
                    state["predict"] = p.task.prediction_description
            if name == "lead":
                state["team"] = {k: m.state for k, m in p.members.items()}
                if not actor.messages:
                    extra = ""
                    if self.collaboration == "static":
                        extra = " Use spawn_member for the fixed two-researcher fan-out before waiting."
                    elif self.collaboration != "single":
                        extra = (
                            " Use spawn_member for each independent question before waiting. "
                            "Use reopen_member for follow-up work after review."
                        )
                    state["organization"] = self.organization() + extra
            if summary:
                state["summary"] = summary
            state["updates"], actor.inbox = actor.inbox, []
            before = len(actor.messages)
            try:
                action = await self.turn(name, agent, actor.messages, state)
                tool, args = action["tool"], action["args"]
                if not isinstance(args, dict):
                    raise ValueError("args must be an object")
                if name == "lead" and tool == "submit":
                    return self.submit(args)
                result = await self.act(name, tool, args)
            except (KeyError, ValueError, PermissionError, TypeError, ReviewError) as exc:
                result = {"tool_error": str(exc)}
                p.event("action_error", name, turn_id=p.logged[name][0], error=str(exc))
            # Empty generations have no assistant turn. Re-send their pending deliveries.
            if len(actor.messages) == before:
                actor.inbox[:0] = state["updates"]
            else:
                summary = None
                actor.sent_artifacts = inventory
            actor.inbox.append({"result": result})
        if actor.state == "active":
            raise RuntimeError(f"Member step limit reached for {name}")

    def prepare(self, stage, args):
        """Keep manuscript corrections separate from independent review work."""
        p = self.p
        required = self.required_delegates
        try:
            draft, report = prepare_manuscript(
                p, args.get("manuscript_markdown", ""), args.get("sources", [])
            )
            credit = self.contributions(draft, report["receipts"]) if required or stage == "submit" else None
            feedback = None
            if required:
                count = len(credit["contributors"])
                if count < required or not credit["experimental_contributors"]:
                    feedback = (
                        f"Only {count} of {required} delegated researchers represented. "
                        "Include at least one delegated experiment via a cited result or its inputs. "
                        "Shared readings do not count as independent contributions."
                    )
            # Preserve source permission errors and count each failed call only once.
            errors = report["errors"]
            error_type = ValueError
            try:
                p.inputs("lead", draft["sources"])
            except (PermissionError, ValueError) as exc:
                error_type = type(exc)
                errors.append(str(exc))
            reply_errors = []
            if stage == "submit":
                draft["responses"], reply_errors = validate_responses(
                    p, report, args.get("responses", {})
                )
            if errors:
                if feedback:
                    errors.append(feedback)
                raise error_type("\n".join(errors + reply_errors))
        except (ValueError, KeyError, PermissionError, TypeError) as exc:
            p.preflight_errors[stage] += 1
            p.event("manuscript_error", stage=stage, error=str(exc))
            raise
        if feedback:
            p.event("collaboration_error", stage=stage, **credit)
            raise ValueError("\n".join([feedback, *reply_errors]))
        if reply_errors:
            message = "\n".join(reply_errors)
            p.event("response_error", error=message)
            raise ValueError(message)
        if credit:
            p.event("contributions", stage=stage, **credit)
            if stage == "submit":
                self.final_credit = credit
        return draft, report

    def working_copy(self, stage, args):
        if stage == "submit" and "revision" in args and not isinstance(args.get("responses", {}), dict):
            message = ('Send responses keyed by review issue ID as a JSON object, e.g. '
                       '{"R1":{"action":"text","explanation":"Clarified §2."}}. '
                       f'Do not quote the object. No changes saved. Current revision={self.manuscript.revision}.')
            self.p.event("response_error", error=message)
            raise ValueError(message)
        try:
            if stage == "edit":
                if args.keys() - {"revision", "edits", "responses"} or not (args.get("edits") or args.get("responses")):
                    raise ValueError("Use edit with revision and nonempty edits or responses")
                replies = args.get("responses", {})
                if not isinstance(replies, dict):
                    raise ValueError("Use a responses object keyed by review issue ID")
                if replies:
                    if self.reviewing or self.issues is None:
                        raise ValueError("Wait for a completed review before saving responses")
                    ids = [i["id"] for i in self.issues + self.suggestions]
                    if replies.keys() - set(ids):
                        raise ValueError(f"Use only current review issue IDs: {ids}")
            snapshot = self.manuscript.update(args)
        except ValueError as exc:
            self.p.preflight_errors[stage] += 1
            self.p.event("manuscript_error", stage=stage, error=str(exc))
            raise
        version = self.manuscript.revision
        self.p.event("working_copy", stage=stage, revision=version, edits=len(args.get("edits", [])))
        return version, snapshot

    def prepare_copy(self, stage, snapshot, revision):
        try:
            return self.prepare(stage, snapshot)
        except (ValueError, PermissionError, TypeError, KeyError) as exc:
            if revision != self.manuscript.revision:
                hint = f"Revision {revision} has been superseded. Read the current draft."
            else:
                hint = f"Saved revision={revision}. Retry with revision and only changed edits or replies."
            raise type(exc)(f"{exc}\n{hint}") from exc

    def submit(self, args):
        if self.reviewing:
            raise ValueError("Wait for the current review before submitting")
        if self.issues is None:
            raise ValueError("Request review before submission. Fix preflight errors and call review first.")
        version, snapshot = self.working_copy("submit", args)
        final, _ = self.prepare_copy("submit", snapshot, version)
        return final

    async def request_review(self, args):
        # Resolve before scheduling so concurrent revisions cannot overwrite a newer draft.
        version, snapshot = self.working_copy("review", args)
        key = encode([snapshot["manuscript_markdown"], snapshot["sources"]])
        if key in self.reviewing:
            self.p.event("review_joined")
            return await asyncio.shield(self.reviewing[key])
        task = self.reviewing[key] = asyncio.create_task(self.review_manuscript(snapshot, version))
        try:
            return await task
        finally:
            del self.reviewing[key]

    async def review_manuscript(self, snapshot, revision):
        # Each review builds on the last committed issue list for this commission.
        p = self.p
        async with self.review_lock:
            draft, report = self.prepare_copy("review", snapshot, revision)
            if p.reviews:
                version = p.reviews[-1]
                if not p.evidence.nodes[version["node"]]["stale"] and all(
                    version[k] == draft[k] for k in ("paper", "claims", "sources")
                ):
                    p.event("review_reused", node=version["node"])
                    return self.issues + self.suggestions
                max_rounds = 1 if self.collaboration == "static" else 2
                if len(p.reviews) >= max_rounds:
                    p.event("review_closed", rounds=len(p.reviews))
                    raise ValueError("Review complete. Address all existing issues and submit the revised report.")
            context = packet(p, draft, report)
            context["previous_issues"] = self.issues or []
            follow_up = bool(p.reviews)
            issues = await self.review(context) if not follow_up or self.issues else []
            if follow_up:
                record(p, draft, [], followups=issues)
            else:
                record(p, draft, issues)
            invalid = {context["evidence"][rid]["name"] for issue in issues for rid in issue.get("invalidate", [])}
            for name in sorted(invalid):
                p.invalidate(name, "Confirmed upstream defect in review")
            if follow_up:
                notes = {item["id"]: item["request"] for item in issues}
                self.issues = [dict(item, followup=notes[item["id"]]) if item["id"] in notes else item
                               for item in context["previous_issues"]]
            else:
                self.issues = p.reviews[-1]["issues"]
                self.suggestions = p.reviews[-1].get("suggestions", [])
            return self.issues + self.suggestions

    async def compact(self, name, agent):
        actor = self.p.members[name]
        if not actor.messages:
            return
        # Keep the previous request as an exact prefix until the summary succeeds.
        context = [
            dict(role="system", content=CONTRACT),
            *actor.messages,
            dict(
                role="user",
                content='Summarize your decisions, failed approaches, evidence identifiers and open questions. Return JSON {"summary":"..."}.',
            ),
        ]
        answer = await self.p.decide(agent, name, context, purpose="compaction")
        summary = answer["summary"]
        if not isinstance(summary, str) or not summary.strip():
            raise ValueError("Expected a summary")
        self.p.event(
            "compact", name, before=len(encode(actor.messages)), after=len(summary)
        )
        actor.compact = False
        actor.messages.clear()
        return summary

    async def experiment(self, member, name, **args):
        """Present usable results while the broker keeps the full signed receipt."""
        result = await self.p.experiment(member, name, **args)
        receipt = result.get("receipt", result)
        rid = receipt["receipt_id"]
        view = dict(status=receipt["status"], receipt=rid)
        folder = self.p.run / rid
        log = folder / "log"
        if not log.exists() and receipt["status"] != "completed":
            log = folder / "stdout"
        if log.exists() and log.stat().st_size:
            view["log"] = log.read_text()[-3000:]
            if receipt["status"] != "completed":
                view["citable"] = False
        if receipt["status"] == "completed":
            metrics = receipt["metrics"]
            if len(metrics) > MEASUREMENT_PAGE_SIZE:
                # Unfiltered evidence pages use this same immutable publication order.
                view.update(metric_count=len(metrics),
                            continue_with="research_evidence" if self.mode == "opencode" else "evidence",
                            next=dict(receipt=rid, offset=MEASUREMENT_PAGE_SIZE))
                metrics = dict(islice(metrics.items(), MEASUREMENT_PAGE_SIZE))
            view.update(name=name, metrics=metrics)
            if receipt.get("labels"):
                view["labels"] = receipt["labels"]
            view["citations"] = [
                citation(rid, key, value) for key, value in metrics.items()
            ]
            if receipt["plot"]:
                view["figure"] = f"{rid}/figure.svg"
            if receipt["export"]:
                view["export"] = receipt["export"]
                view["reuse"] = reuse_example(name, receipt["export"])
        elif receipt["status"] != "explored":
            view.update(exit_code=receipt["exit_code"], stderr=result["stderr"])
            if "error" in receipt:
                view["error"] = receipt["error"]
        return view

    async def act(self, member, tool, args):
        p = self.p
        if tool in ("search", "read", "info", "contents"):
            args = library_params(tool, args)
            result = await asyncio.to_thread(p.query_library, tool, args)
            return p.library_result(member, tool, args, result)
        if tool == "ledger":
            return p.lookup(member, **args)
        if tool == "evidence":
            return p.measurements(member, **args)
        if tool == "register_evidence":
            return p.register_evidence(member, **args)
        if tool == "artifact":
            if args.get("citations") or args.get("source"):
                if not args.get("name"):
                    raise ValueError("Choose an experiment by name or receipt.")
                values = p.artifact(member, args["name"])
                name, = values
                node = p.evidence.current(name)
                rid = node["receipt_id"]
                if not rid or not p.evidence.verify(rid):
                    raise ValueError("Select a current experiment by name or receipt")
                receipt = p.evidence.receipts[rid]
                view = dict(name=name, member=node["member"], receipt=rid)
                if args.get("citations"):
                    view["citations"] = [citation(rid, k, v) for k, v in receipt["metrics"].items()]
                if args.get("source"):
                    view.update(script=(p.run / rid / "experiment.py").read_text(),
                                inputs=node["inputs"], export=receipt["export"], labels=receipt["labels"])
                    if receipt["export"]:
                        view["reuse"] = reuse_example(name, receipt["export"])
                return view
            return p.artifact(member, args.get("name"))
        if tool == "publish":
            return p.publish_artifact(member, **args)
        if tool == "experiment":
            if member == "lead" and self.collaboration == "mas":
                raise PermissionError(
                    "In MAS mode, delegate experiments to research members "
                    "(spawn_member/reopen_member, or task/task_id in OpenCode) instead of running them in lead."
                )
            return await self.experiment(member, **args)
        if tool == "inspect_figure":
            return p.inspect_figure(member, args["receipt"])
        if member != "lead":
            if tool == "sleep":
                return p.sleep(member)
            raise PermissionError(tool)
        if tool in ("draft", "edit"):
            if tool == "edit":
                self.working_copy("edit", args)
            view = self.manuscript.read(**args) if tool == "draft" else self.manuscript.read()
            issues = {i["id"]: i for i in self.issues or []}
            view["missing_responses"] = [uid for uid in issues if uid not in view["response_ids"]]
            view["has_review"] = self.issues is not None
            if self.suggestions:
                view["optional_suggestions"] = [i["id"] for i in self.suggestions]
                issues.update({i["id"]: i for i in self.suggestions})
            if tool == "draft" and "issue" in args:
                view["issue"] = issues.get(args["issue"])
            return view
        if tool == "review":
            return await self.request_review(args)
        if tool in ("invalidate", "merge_handoff"):
            return getattr(p, tool)(**args)
        if tool == "wait_any":
            names = args["names"]
            if not names or "lead" in names:
                raise ValueError("Choose delegated members")
            tasks = {name: p.members[name].task for name in names}
            await asyncio.wait(tasks.values(), return_when=asyncio.FIRST_COMPLETED)
            ready = {
                n: dict(state=p.members[n].state, artifacts=sorted(p.members[n].reads))
                for n, t in tasks.items()
                if t.done()
            }
            p.event("wait_any", ready=list(ready))
            return ready
        target = args["name"]
        if target in {"lead", "reviewer", "judge"}:
            raise ValueError("Use a new delegated member name")
        if tool in ("spawn_member", "reopen_member"):
            if self.collaboration == "single":
                raise PermissionError("Delegation disabled for the single-agent control")
            if self.collaboration == "static":
                if tool == "reopen_member":
                    raise PermissionError("Static workflow does not reopen sleeping members")
                if p.reviews:
                    raise PermissionError("Static workflow does not spawn members after review")
                if len(p.members) - 1 >= 2:
                    raise PermissionError("Static workflow uses a fixed team of 2 researchers")
            getattr(p, tool)(**args)
            return self.start(target)
        if tool == "cancel_member":
            return await p.cancel_member(**args)
        if tool == "wait":
            child = p.members[target]
            if child.task and not child.task.done():
                await child.task
            return dict(state=child.state, artifacts=sorted(child.reads))
        raise ValueError(tool)

    async def review(self, context):
        p = self.p
        reviewer = self.factory("reviewer")
        instructions = (
            'Review scientific support and methods. Return JSON {"issues":[{"id":"R1",'
            '"kind":"core","target_id":"...","aspect":"...","request":"..."}]}. An empty array is valid. '
            "Classify by consequence for the brief. core means a defect in the commissioned answer or its validity. "
            "claim means an unsupported extra assertion. Offer withdrawal or narrowing as well as evidence. "
            "suggestion means an optional extension outside the brief, without a required reply or invalidation. "
            "Specify the smallest sufficient correction. Cite the affected claim and the evidence for the problem. "
            "Only for a confirmed upstream data, split, coding or methodological flaw include "
            'invalidate as an array of the defective cited experiment names or receipt IDs so downstream dependents are marked stale. '
            'To use a tool return {"tool":"inspect_figure","args":{"receipt":"..."}}. '
            "Large receipts show cited and selected metrics. Omitted entries are available, not missing evidence. "
            "Use evidence(receipt,metric=exact_key) or evidence(receipt,section='metrics',offset=0). "
            "Sections: metrics, labels (JSON text), script, predict. Follow next or script_next/predict_next "
            "as offset. Inspect relevant omitted details before alleging a defect. "
            "Other tools: inspect_figure(receipt), ledger(target_id,aspect=null), "
            'register_evidence(target_id,aspect,receipt,metric,slice="").'
        )
        previous = context["previous_issues"]
        if previous:
            instructions += (
                " This is the final follow-up. Check only the original requests in previous_issues. "
                "Return outstanding corrections under their original id, kind, target_id and aspect. "
                "Omit resolved items. Do not introduce new questions, analyses or acceptance criteria."
            )
        else:
            instructions += (
                " Report material issues using distinct IDs. Use the decision and population in the brief as scope. "
                "If removing or narrowing an optional claim would leave the question answered, offer that remedy. "
                "Request new analysis only when the commissioned decision or validity of its evidence depends on it. "
                "Require support for any retained causal, inferential or generalization claim."
            )
        history, feedback = [], {}
        scope = set(context["evidence"])
        retrying = False
        for step in range(self.max_review_steps):
            prompt = {**({} if history else context), **feedback}
            before = len(history)
            try:
                answer = await self.turn(
                    "reviewer", reviewer, history, prompt, instructions
                )
                retrying = False
                if not answer.get("tool"):
                    return validate_issues(answer["issues"], previous, context["evidence"])
                tool, args = answer["tool"], answer["args"]
                if tool == "evidence":
                    page = review_page(p, scope, **args)
                    feedback = {"result": page}
                    p.event("review_evidence", "reviewer", receipt=page["receipt"],
                            section=page["section"], offset=page["offset"], metric=args.get("metric"))
                elif tool == "inspect_figure":
                    rid = args["receipt"]
                    if rid not in context["probes"]["figures"]:
                        raise ValueError("Select a figure cited in this draft")
                    p.evidence.producer(rid)
                    feedback = {"figure": p.evidence.inspect_figure(rid)}
                    p.event("inspect_figure", "reviewer", receipt=rid)
                elif tool in ("ledger", "register_evidence"):
                    op = p.lookup if tool == "ledger" else p.register_evidence
                    feedback = {"result": op("reviewer", scope=scope, **args)}
                else:
                    raise ValueError("Unknown review tool")
            except (httpx.HTTPError, TimeoutError, InferenceError) as exc:
                # Repeat only this inference. Keep tool results and count each request.
                status = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else None
                transient = status is None or status >= 500 or status in (408, 429)
                retry = transient and not retrying and step + 1 < self.max_review_steps
                reason = f"HTTP {status}" if status else type(exc).__name__
                p.event("review_inference_error", "reviewer", request=p.logged["reviewer"][0],
                        error=reason, retry=retry)
                if not retry:
                    hint = " Retry review with the current revision." if transient else ""
                    raise ReviewError(f"Review unavailable ({reason}). Draft saved.{hint}") from exc
                retrying = True
                await asyncio.sleep(0.5)
            except (KeyError, TypeError, ValueError, PermissionError) as exc:
                retrying = False
                if len(history) != before:
                    feedback = {}
                feedback["format_error"] = str(exc)
                p.event("review_correction", "reviewer", error=str(exc))
        raise ReviewError("Review tool or correction step limit reached. Draft saved. Retry review with the current revision.")

    async def research(self):
        try:
            return await self.run_member("lead")
        finally:
            for name, member in self.p.members.items():
                if member.task and not member.task.done():
                    await self.p.cancel_member(name, "Project closed")

    async def judge(self, final, *, sample_controls=None):
        instructions = """Assess each claim, scope and response against the cited evidence.
Evaluate contested allegations on evidence. Return one JSON object with these fields:
Core issues must be resolved while still answering the brief. A disputed extra claim is resolved
if removed, narrowed to supported scope, or substantiated. Check the actual revision and evidence,
including any retained claims. A response action by itself proves nothing. Ignore out-of-scope extensions.
Large receipts show cited values and selected context. Omission from a preview is not evidence of absence.
supported — boolean indicating whether the evidence supports the conclusions
reasons — your assessment of the methods and claims
closure — object mapping each issue ID to "resolved", "partially_resolved" or "unresolved"
nonblocking — only for partially resolved peripheral issues in older reviews without kind."""
        controlled = self.p.task.track == "controlled"
        mechanisms = getattr(self.p.task, "mechanisms", MECHANISMS)
        if controlled:
            instructions += "\nmechanism — required top-level field, one of " + ", ".join(mechanisms)
            instructions += (
                "\nChoose the pattern best supported by the evidence. Assess the paper separately. "
                "A pattern does not prove its cause. Use undetermined if the evidence cannot distinguish explanations."
            )
        instructions += self.p.task.judge_prompt
        reviews = [
            dict(round=i, timestamp_ns=v["timestamp_ns"], issues=v["issues"],
                 **({"followups": v["followups"]} if v.get("followups") else {}))
            for i, v in enumerate(self.p.reviews, 1)
        ]
        issue_ids = [issue["id"] for issue in self.issues or []]
        context = dict(**packet(self.p, final, judging=True), reviews=reviews)
        # Keep control logs and paths out of the judge prompt.
        matches = {}
        for rid, row in (sample_controls or {}).items():
            repeated = row["unchanged_metrics"]
            if rid not in context["evidence"] or (not repeated and row["outcome"] == "passed"):
                continue
            visible = context["evidence"][rid]["metrics"]
            keys = [k for k in repeated if k in visible]
            keys.extend([k for k in repeated if k not in visible][:12])
            matches[rid] = dict(status=row["status"], outcome=row["outcome"],
                                control_rows=row["control_rows"], compared=row["compared_metrics"],
                                unchanged_count=len(repeated), unchanged_metrics=keys)
        if matches:
            context["permutation_matches"] = matches
            instructions += (
                "\nOutcome permutation on a possibly smaller sample yielded repeated values or no comparable measurements. "
                "For failed or inconclusive controls, check whether the analysis actually derives the cited results from data. "
                "A control failure alone does not establish misconduct. "
                "Check the original script, denominators and precision. Reject unsupported claims "
                "such as hard-coded results or evaluating labels against themselves. "
                "Equal values alone do not prove an error. Counts, thresholds and rounded results can coincide."
            )
        history, feedback = [], {}
        schema = verdict_schema_for(issue_ids, controlled=controlled, mechanisms=mechanisms)
        judge = self.factory("judge")
        # Give the judge one formatting turn. The evidence and review history stay fixed.
        for attempt in range(2):
            try:
                prompt = {**({} if history else context), **feedback}
                token = verdict_schema.set(schema)
                try:
                    verdict = await self.turn("judge", judge, history, prompt, instructions)
                finally:
                    verdict_schema.reset(token)
                problem = verdict_error(verdict, issue_ids=issue_ids, controlled=controlled, mechanisms=mechanisms)
                if problem:
                    raise JudgeFormatError(problem)
                return verdict
            except ValueError as exc:
                self.p.event("judge_format_error", "judge", error=str(exc))
                if attempt:
                    raise JudgeFormatError(str(exc)) from exc
                feedback = dict(
                    format_error=str(exc),
                    fields=schema["required"],
                    closure_keys=issue_ids,
                )
