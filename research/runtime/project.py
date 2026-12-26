"""One project owns a DAG and member sessions. Workers and indexes can serve many projects."""

import asyncio
import errno
import hashlib
import os
import re
import secrets
import shutil
import time
import uuid
from collections import Counter, defaultdict
from contextvars import ContextVar
from dataclasses import dataclass, field

from queries import CASES

from . import ROOT
from .adapter import request_metadata
from .library import library_params
from .sandbox import ExperimentCancelled
from .evidence import INSERT, MEASUREMENT_PAGE_SIZE, REFERENCE, Evidence, encode, ledger_key

DOCUMENTS = {"paper.draft", "review", "paper.final"}
tool_context = ContextVar("tool_context", default={})


@dataclass
class Member:
    role: str
    goal: str
    reads: set = field(default_factory=set)
    messages: list = field(default_factory=list)
    sent_artifacts: dict = field(default_factory=dict)
    inbox: list = field(default_factory=list)
    compact: bool = False
    state: str = "active"
    task: asyncio.Task | None = None


def signing_key():
    path = ROOT / "private/receipt.key"
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        with path.open("xb") as key:
            key.write(secrets.token_bytes(32))
    return path.read_bytes()


class Project:
    def __init__(self, case, library, pool, key=None, *, full_data=False, run_dir=None):
        self.instance, self.library, self.pool = case, library, pool
        self.task = CASES[case]
        self.run = run_dir if run_dir is not None else ROOT / "runs" / uuid.uuid4().hex[:16]
        self.run.mkdir(parents=True)
        self.start = time.monotonic()
        self.log = (self.run / "events.jsonl").open("w", buffering=1)
        self.evidence = Evidence(self.run, signing_key() if key is None else key)
        self.members = {}
        self.calls = Counter()
        self.tokens = defaultdict(Counter)
        self.last_action = {}
        self.repetitions = 0
        self.preflight_errors = Counter()
        self.empty_searches = Counter()
        self.read_papers = defaultdict(set)
        self.context_length = int(os.environ.get("OTB_CONTEXT_LENGTH", 0))
        self.logged = {}
        self.reviews = []
        self.pending = set()
        source = self.task.full_data if full_data else self.task.data
        self.data_scale = "full" if full_data else "short"
        self.data = self.run / ("data" + source.suffix)
        # Link a single blinded snapshot. Keep the source directory outside the worker.
        try:
            if getattr(self.task, "live_only", False):
                # Operator CSVs may be updated in place. Preserve this episode's bytes.
                shutil.copyfile(source, self.data)
            else:
                os.link(source, self.data)
        except OSError as exc:
            if exc.errno != errno.EXDEV:
                raise
            # A separate results volume cannot hard-link the input snapshot.
            shutil.copyfile(source, self.data)
        self.snapshot = hashlib.sha256(self.data.read_bytes()).hexdigest()
        self.brief = self.task.brief()
        self.spawn_member("lead", "lead", "Coordinate the commissioned study", [])
        self.event("start", data=self.snapshot, data_scale=self.data_scale)

    def event(self, kind, member="lead", **values):
        self.log.write(
            encode(
                dict(
                    run=self.run.name,
                    at=time.monotonic() - self.start,
                    time_ns=time.time_ns(),
                    event=kind,
                    member=member,
                    **(tool_context.get() | values),
                )
            )
            + "\n"
        )

    def usage(self):
        return dict(
            calls={k: self.calls[k] for k in ("team", "review", "judge")},
            experiments=self.calls["experiments"],
            spawned=len(self.members) - 1,
            by_member={k: dict(v) for k, v in self.tokens.items()},
            repeated_actions=self.repetitions,
            manuscript_errors=dict(self.preflight_errors),
            review_rounds=len(self.reviews),
        )

    def observe(self, member, request, action, usage):
        # Reserve room for a summary before the next observation expands the prompt.
        if (
            self.context_length
            and member in self.members
            and usage.get("total_tokens", 0) >= self.context_length * 0.8
        ):
            self.members[member].compact = True
        # Distinguish missing usage from an actual zero-token response.
        totals = self.tokens[member]
        for key in ("prompt_tokens", "completion_tokens"):
            if usage.get(key) is not None:
                totals[key] += usage[key]
                totals[key + "_reports"] += 1
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        if cached is not None:
            totals["cached_tokens"] += cached
            totals["cache_reports"] += 1
        previous, count = self.last_action.get(member, (None, 0))
        count = count + 1 if action == previous else 1
        self.last_action[member] = action, count
        if count >= 3:
            self.repetitions += 1
            self.event("repeated_action", member, request=request, consecutive=count)

    def spawn_member(self, name, role, goal, reads=()):
        if name in self.members:
            raise ValueError("Member already exists")
        for item in reads:
            self.evidence.current(item)
        self.members[name] = Member(role, goal, set(reads))
        self.event("spawn_member", name, role=role, goal=goal, reads=reads)

    def inputs(self, member, names):
        missing = set(names) - self.members[member].reads
        if missing and member == "lead":
            raise PermissionError(
                f"Unpublished artifacts: {sorted(missing)}. Check experiment status "
                "and use names from successful experiments or published notes."
            )
        if missing:
            raise PermissionError("Request a handoff for these artifacts")
        return {k: self.evidence.current(k)["content"] for k in names}

    def artifacts(self, member):
        """Only list publications accessible to the requesting member."""
        result = {}
        for name in sorted(self.members[member].reads):
            node = self.evidence.nodes[name]
            result[name] = dict(stale=node["stale"], receipt=node["receipt_id"])
        return result

    def depth(self, member):
        actor = self.members.get(member)
        return max((self.evidence.nodes[k]["depth"] for k in actor.reads), default=0) if actor else 0

    def artifact(self, member, name=None):
        entries = self.artifacts(member)
        if name is None:
            return entries
        if name not in entries:
            name = next((k for k, v in entries.items() if v["receipt"] == name), name)
        return self.inputs(member, [name])

    def check_name(self, name):
        if (
            name in DOCUMENTS
            or name.startswith(("review.", "paper.", "handoff."))
            or name in self.evidence.nodes
            or name in self.pending
        ):
            raise ValueError(
                f"Choose a fresh artifact name: {name} is reserved or in use"
            )

    def publish_artifact(self, member, name, content, inputs=()):
        self.check_name(name)
        self._publish(member, name, content, inputs)

    def _publish(self, member, name, content, inputs, receipt=None):
        self.inputs(member, inputs)
        self.evidence.publish(name, member, content, inputs, receipt)
        self.members[member].reads.add(name)
        self.members["lead"].reads.add(name)
        self.event(
            "publish_artifact", member, name=name, inputs=inputs, receipt=receipt
        )

    def inspect_figure(self, member, receipt):
        node = self.evidence.producer(receipt)
        self.inputs(member, [node])
        self.event("inspect_figure", member, receipt=receipt)
        return self.evidence.inspect_figure(receipt)

    def visible_receipts(self, member, scope):
        if member == "reviewer":
            return scope
        return {
            node["receipt_id"]
            for k in self.members[member].reads
            if (node := self.evidence.nodes[k])["receipt_id"] and not node["stale"]
        }

    def task_evidence(self, member, delegate, output):
        """Append signed measurements from this child, within the parent's read grants."""
        if delegate not in self.members or delegate == "lead":
            return []
        allowed = self.visible_receipts(member, None)
        mentioned = defaultdict(set)
        for rid, key in INSERT.findall(output) + REFERENCE.findall(output):
            mentioned[rid].add(key)
        summary = []
        for name, node in self.evidence.nodes.items():
            rid = node["receipt_id"]
            if node["member"] != delegate or rid not in allowed:
                continue
            receipt = self.evidence.receipts[rid]
            if (receipt["member"] != delegate or receipt["status"] != "completed"
                    or not self.evidence.verify(rid)):
                self.event("task_evidence_rejected", member, receipt=rid)
                continue
            metrics = receipt["metrics"]
            # Show all referenced values. For other artifacts give a small preview.
            keys = [k for k in metrics if k in mentioned[rid]] or list(metrics)[:3]
            summary.append(dict(name=name, receipt=rid, metrics={key: metrics[key] for key in keys},
                                metric_count=len(metrics)))
        return summary

    def measurements(self, member, query="", offset=0, *, receipt=None, metric=None):
        """Search only granted measurements, retaining distinct producers and slices."""
        if not isinstance(query, str) or type(offset) is not int or offset < 0:
            raise ValueError("Use a text query and nonnegative integer offset")
        filters = {k: v for k, v in (("receipt", receipt), ("metric", metric)) if v is not None}
        if any(not isinstance(v, str) or not v.strip() for v in filters.values()):
            raise ValueError("Use an exact receipt ID or metric key")
        book = self.evidence
        allowed = self.visible_receipts(member, None)
        if receipt is not None:
            allowed = allowed.intersection({receipt})
        labels = defaultdict(list)
        for target, aspects in book.ledger.items():
            for aspect, entries in aspects.items():
                for item in entries:
                    if item["receipt"] in allowed and not item["stale"]:
                        labels[item["receipt"], item["metric"]].append(
                            dict(target_id=target, aspect=aspect, slice=item["slice"])
                        )
        matches = []
        # Pasted references select exact signed measurements, never near matches.
        requested = set(INSERT.findall(query) + REFERENCE.findall(query))
        terms = set(re.findall(r"[^\W_]+", query.casefold()))
        for name, node in book.nodes.items():
            rid = node["receipt_id"]
            if rid not in allowed:
                continue
            for key, value in book.receipts[rid]["metrics"].items():
                if metric is not None and key != metric:
                    continue
                tags = labels.get((rid, key), [])
                if requested:
                    if (rid, key) in requested:
                        matches.append((1, rid, name, key, value, tags))
                    continue
                fields = [name, rid, node["member"], key]
                fields.extend(v for t in tags for v in t.values())
                text = " ".join(fields).casefold()
                score = sum(term in text for term in terms)
                if score or not terms:
                    matches.append((score, rid, name, key, value, tags))
        # Stable ties keep pagination in publication order, including empty queries.
        matches.sort(key=lambda item: item[0], reverse=True)
        sources = {}
        page = matches[offset:offset + MEASUREMENT_PAGE_SIZE]
        for _, rid, name, key, value, tags in page:
            if rid not in sources:
                if not book.verify(rid):
                    raise ValueError("Evidence integrity " + rid)
                sources[rid] = dict(name=name, member=book.nodes[name]["member"], results=[])
            row = dict(insert=f"[[{rid}:{key}]]", value=value)
            if tags:
                row["labels"] = tags
            sources[rid]["results"].append(row)
        end = offset + len(page)
        self.event("measurements", member, query=query, offset=offset, receipts=list(sources), **filters)
        return dict(sources=sources, total=len(matches),
                    next=dict(query=query, offset=end, **filters) if end < len(matches) else None)

    def register_evidence(
        self, member, target_id, aspect, receipt, metric, slice="", *, scope=None
    ):
        """Bind an authorized fact to a study question as soon as it is measured."""
        if receipt not in self.visible_receipts(member, scope):
            raise PermissionError("Select an authorized receipt")
        self.evidence.producer(receipt)
        if not self.evidence.verify(receipt):
            raise ValueError("Evidence integrity " + receipt)
        ledger_key(target_id, aspect, slice)
        value = self.evidence.measurement(receipt, metric)
        item = dict(
            receipt=receipt, metric=metric, value=value, slice=slice, excerpt=""
        )
        self.evidence.add_evidence({target_id: {aspect: [item]}}, "member." + member)
        self.event(
            "register_evidence", member, target_id=target_id, aspect=aspect, **item
        )
        return item

    def lookup(self, member, target_id, aspect=None, *, scope=None):
        records = self.evidence.ledger.get(target_id, {})
        allowed = self.visible_receipts(member, scope)
        self.event("ledger", member, target_id=target_id, aspect=aspect)
        return {
            key: [
                item
                for item in entries
                if item["receipt"] in allowed and not item["stale"]
            ]
            for key, entries in records.items()
            if aspect is None or key == aspect
        }

    def invalidate(self, name, reason):
        affected = self.evidence.invalidate(name)
        self.event("invalidate", name=name, reason=reason, affected=affected)
        return affected

    def sleep(self, name):
        self.members[name].state = "sleeping"
        self.event("sleep", name)

    def reopen_member(self, name, context):
        member = self.members[name]
        if member.state != "sleeping":
            raise ValueError("Reopen a sleeping member")
        member.state = "active"
        member.inbox.append(context)
        self.event("reopen_member", name, context=context)

    def merge_handoff(self, sources, target, mode, summary=""):
        member = self.members[target]
        if mode not in {"continue", "summary"}:
            raise ValueError(mode)
        for item in sources:
            self.evidence.current(item)
        # Preserve pending tool results and wake-up messages. Compact at the next turn.
        if mode == "summary":
            member.compact = True
        member.reads.update(sources)
        handoff = f"handoff.{len(self.evidence.nodes)}"
        self._publish(
            "lead", handoff, dict(note=summary, target=target, mode=mode), sources
        )
        member.reads.add(handoff)
        member.inbox.append(dict(handoff=handoff, artifacts=sources, note=summary))
        self.event("merge_handoff", target, sources=sources, handoff=handoff, mode=mode)
        return handoff

    async def cancel_member(self, name, reason):
        member = self.members[name]
        member.state = "cancelled"
        self.event("cancel_member", name, reason=reason)
        if member.task and not member.task.done():
            member.task.cancel()
            await asyncio.gather(member.task, return_exceptions=True)

    async def experiment(self, member, name, script, inputs=(), predict=None):
        self.check_name(name)
        material = self.inputs(member, inputs)
        files = self.evidence.exports(inputs)
        self.calls["experiments"] += 1
        self.pending.add(name)
        self.event("tool_start", member, name=name, inputs=inputs)
        try:
            result = await self.pool.run(script, self.data, material, files)
        except asyncio.CancelledError as exc:
            usage = exc.usage if isinstance(exc, ExperimentCancelled) else {}
            self.event("tool_cancelled", member, name=name, **usage)
            raise
        finally:
            self.pending.remove(name)
        usage = {k: result[k] for k in ("queue_s", "elapsed_s", "cpu_s", "peak_rss_kib", "init_s", "script_s")
                 if k in result}
        # A concurrent invalidation makes the completed calculation obsolete.
        if any(self.evidence.nodes[k]["stale"] for k in inputs):
            self.event("tool_obsolete", member, name=name, inputs=inputs, **usage)
            raise ValueError("Inputs changed while the experiment ran")
        receipt = self.evidence.issue(
            member, script, self.snapshot, material, result, predict
        )
        rid = receipt["receipt_id"]
        self.event(
            "tool_end",
            member,
            receipt=rid,
            status=receipt["status"],
            name=name,
            **usage,
        )
        if receipt["status"] == "completed":
            self._publish(member, name, receipt["metrics"], inputs, rid)
        elif receipt["status"] != "explored":
            return dict(receipt=receipt, stderr=(self.run / rid / "stderr").read_text())
        return receipt

    def research(self, member, action, **params):
        params = library_params(action, params)
        return self.library_result(member, action, params, self.query_library(action, params))

    def query_library(self, action, params):
        tools = {
            "search": self.library.search,
            "read": self.library.page,
            "info": self.library.info,
            "contents": self.library.contents,
        }
        return tools[action](**params)

    def library_result(self, member, action, params, result):
        if action == "read" and result.get("text"):
            self.read_papers[member].add(params["paper_id"])
        if action == "search":
            self.empty_searches[member] = (
                0 if result else self.empty_searches[member] + 1
            )
            if self.empty_searches[member] >= 3:
                self.event(
                    "empty_search_streak",
                    member,
                    consecutive=self.empty_searches[member],
                )
        self.event(
            "library", member, action=action, params=params, size=len(encode(result))
        )
        return result

    async def decide(self, agent, member, messages, *, purpose=None):
        self.calls[{"reviewer": "review", "judge": "judge"}.get(member, "team")] += 1
        self.tokens[member]["calls"] += 1
        request = uuid.uuid4().hex
        actor = self.members.get(member)
        role = actor.role if actor else member
        depth = self.depth(member)
        # Store a reusable prefix length and the new suffix instead of copying every turn.
        previous, old = self.logged.get(member, (None, []))
        prefix = 0
        for before, now in zip(old, messages, strict=False):
            if before != now:
                break
            prefix += 1
        self.logged[member] = (request, list(messages))
        self.event(
            "inference_start",
            member,
            request=request,
            parent=previous,
            prefix=prefix,
            suffix=messages[prefix:],
            purpose=purpose,
            role=role,
            depth=depth,
        )
        token = request_metadata.set(
            {"run": self.run.name, "member": member, "role": role, "depth": str(depth)}
        )
        try:
            action, usage = await agent.decide(messages, request)
        except asyncio.CancelledError:
            try:
                await agent.cancel(request)
            except Exception as exc:
                self.event("abort_error", member, request=request, error=str(exc))
            self.event("inference_cancelled", member, request=request)
            raise
        except ValueError as exc:
            usage = getattr(exc, "usage", {})
            reply = getattr(exc, "content", str(exc))
            self.observe(member, request, reply, usage)
            self.event(
                "invalid_response",
                member,
                request=request,
                error=str(exc),
                usage=usage,
                content=reply,
            )
            raise
        finally:
            request_metadata.reset(token)
        self.observe(member, request, action, usage)
        self.event("inference_end", member, request=request, action=action, usage=usage)
        return action

    def close(self):
        self.data.unlink()
        self.log.close()
