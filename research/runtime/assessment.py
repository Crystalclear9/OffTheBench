"""Link published evidence to each manuscript and independently replay its sources."""

import ast
import asyncio
import csv
import hashlib
import json
import math
import re
import tempfile
import time
from collections import Counter
from decimal import Decimal
from pathlib import Path

from .charts import plot_keys
from .evidence import (
    INSERT,
    MEASUREMENT_PAGE_SIZE,
    METRIC_NAME,
    REFERENCE,
    encode,
    export_info,
    ledger_key,
    read_result,
    save,
)
from .sandbox import file_io

MEASUREMENT = (
    r"(?<![A-Za-z0-9_.,+−-])([+−-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][+−-]?\d{1,4})?)"
    r"[ \t]*(?:(%|％|percentage points?|pp|个百分点)|"
    r"hours?|hrs?|seconds?|ms|minutes?|days?|years?|rows?|records?|samples?|people|"
    r"小时|分钟|秒|年|人|条|行|个|mV)?[ \t]*"
)
TAG = re.compile(MEASUREMENT + rf"\[@(r[0-9a-f]+):({METRIC_NAME})\]")
BEFORE_INSERT = re.compile(MEASUREMENT + r"$")
CALENDAR_YEAR = re.compile(r"(?:19|20)\d{2}[ \t]*年[ \t]*")
FIG = re.compile(r"!\[.*?\]\((.*?)\)")
CITE = re.compile(r"\[@?((?:arxiv|doi|repec):[^\[\]\r\n]+)\]")


def cited_papers(text):
    # Existing arXiv IDs are bare. Keep other namespaces for lookup and credit.
    return {
        tag.removeprefix("arxiv:") if tag.count(":") == 1 else tag
        for tag in CITE.findall(text)
    }


# Leave bracketed citations and metric names intact.
BARE_ARXIV = re.compile(
    r"\[[^\[\]\r\n]*\]|(?<![A-Za-z0-9_/@:])(?i:arxiv):(\d{4}\.\d{4,5})(?![A-Za-z0-9_]|\.\d)"
)


def citation(receipt, metric, value):
    """Render the signed value in the decimal notation used by manuscript tags."""
    return f"{Decimal(str(value)):f} [@{receipt}:{metric}]"


def expand_measurements(project, text, errors, unknown):
    """Expand an explicit reference to a published value, never guess a metric."""
    book = project.evidence
    allowed = project.visible_receipts("lead", None)
    verified = set()

    def reject(match, reason):
        line = text.count("\n", 0, match.start()) + 1
        errors.append(f"Line {line} — {reason}")
        # Keep line numbers stable while checking the rest of this invalid draft.
        return " "

    def render(match):
        rid, key = match.groups()
        if rid not in allowed:
            # Never rebind a mistyped ID. Only point to currently visible
            # candidates with the identical key, for the author to check.
            candidates = [r for r in sorted(allowed) if key in book.receipts[r]["metrics"]]
            hint = ""
            if len(candidates) == 1:
                hint = f" Check the sample and source of [[{candidates[0]}:{key}]]."
            elif candidates:
                hint = f" Compare {len(candidates)} sources with evidence(metric={key!r})."
            return reject(match, f"Unknown or stale evidence {match[0]}.{hint}")
        if rid not in verified:
            if not book.verify(rid):
                raise ValueError("Evidence integrity " + rid)
            verified.add(rid)
        if key not in book.receipts[rid]["metrics"]:
            line = text.count("\n", 0, match.start()) + 1
            unknown.setdefault(rid, {}).setdefault(key, set()).add(line)
            return " "
        value = book.measurement(rid, key)
        # If the author also supplied a number, keep it for the usual precision
        # and scale checks. Never silently replace a contradictory measurement.
        if re.match(r"[ \t]*(?:%|％|个百分点|percentage points?\b|pp\b)", text[match.end():]):
            return reject(match, f"Use {match[0]} alone for the signed value ({value}). Put the unit in the heading or before the insert. For a converted percentage use a number and % followed by [@{rid}:{key}].")
        # In "2016 年 [[r:n]] 行" the year identifies the sample. A duration,
        # an unqualified number or an explicit [@...] tag still binds as usual.
        preceding = BEFORE_INSERT.search(text, 0, match.start())
        if preceding and not CALENDAR_YEAR.fullmatch(preceding[0]):
            return f"[@{rid}:{key}]"
        before = text[match.start() - 1] if match.start() else ""
        separator = " " if re.match(r"[A-Za-z_.,+−-]", before) else ""
        return separator + citation(rid, key, value)

    result = INSERT.sub(render, text)
    if re.search(r"\[\[@?r[\w-]*:", result):
        errors.append("Incomplete measurement. Copy the complete [[receipt:metric]] from evidence.")
    return result


def unbound_tags(project, text):
    """Identify misplaced measurements and unprefixed library references."""
    book = project.evidence
    bound = {match.start(3) - 2 for match in TAG.finditer(text)}
    literature = {match.start() for match in CITE.finditer(text)}
    current = {n["receipt_id"] for n in book.nodes.values() if not n["stale"]}
    references, notes = {}, {}
    line_no, previous = 1, 0
    for match in re.finditer(r"\[@([^\[\]\r\n]*)", text):
        if match.start() in bound or match.start() in literature:
            continue
        line_no += text.count("\n", previous, match.start())
        previous = match.start()
        tag = match[1]
        rid, _, metric = tag.partition(":")
        if tag in references:
            continue
        if ":" not in tag and rid not in current:
            try:
                paper = project.library.info(tag)
            except KeyError:
                hint = f"Unknown [@{tag}]. Copy citation from search or citations from an experiment."
            else:
                hint = f"Cite [@{tag}] as {paper['citation']}."
            references[tag] = f"Line {line_no} — {hint}"
            continue
        if rid in current and metric in book.receipts[rid]["metrics"]:
            hint = citation(rid, metric, book.measurement(rid, metric))
        else:
            hint = f"[@{match[1]}] needs a value and metric from citations"
        notes.setdefault(hint, []).append(line_no)
    feedback = list(references.values())
    if notes:
        feedback.append(
            "Place each evidence tag immediately after its number. "
            "Or use [[receipt:metric]] in place of each number, e.g. A = [[r123:a]], "
            "B = [[r123:b]]. Check the scope of each metric. Never group tags."
        )
        for hint, lines in notes.items():
            locations = ", ".join(map(str, dict.fromkeys(lines)))
            feedback.append(f"Line {locations} — {hint}")
    return "\n".join(feedback)


def prepare_manuscript(project, manuscript_markdown, sources=()):
    """Build a tentative draft so independent checks can report together."""
    errors = []
    manuscript_markdown = BARE_ARXIV.sub(
        lambda m: f"[arxiv:{m[1]}]" if m[1] else m[0], manuscript_markdown
    )
    # A published artifact wins if its name happens to be a paper ID.
    cited = cited_papers(manuscript_markdown)
    sources = [s for s in sources if s in project.evidence.nodes or s not in cited]
    unknown = {}
    if "[[" in manuscript_markdown:
        manuscript_markdown = expand_measurements(project, manuscript_markdown, errors, unknown)
    pairs = dict.fromkeys((rid, key) for _, _, rid, key in TAG.findall(manuscript_markdown))
    book = project.evidence
    # Later ledger annotations by the reviewer belong to their own targets.
    # Keep the manuscript's first binding for each previously reviewed result.
    reviewed = {}
    for version in project.reviews:
        for claim in version["claims"]:
            reviewed.setdefault((claim["receipt"], claim["metric"]), claim)
    labels = {}
    for target, aspects in book.ledger.items():
        for aspect, rows in aspects.items():
            for row in rows:
                pair = row["receipt"], row["metric"]
                if pair in pairs and not row["stale"]:
                    labels.setdefault(pair, set()).add((target, aspect, row["slice"]))

    # Preserve first citation order. The manuscript retains every displayed precision.
    experiments = {
        node["receipt_id"]: name
        for name, node in book.nodes.items()
        if node["receipt_id"] and not node["stale"]
    }
    claims = []
    for rid, key in pairs:
        # probes reports missing measurements at their original line numbers.
        if rid not in experiments or key not in book.receipts[rid]["metrics"]:
            continue
        value = book.receipts[rid]["metrics"][key]
        if (rid, key) in reviewed:
            claims.append(reviewed[rid, key].copy())
            continue
        matches = labels.get((rid, key), ())
        # Only a unique ledger entry identifies the author's intended slice.
        target, aspect, sample = (
            next(iter(matches)) if len(matches) == 1 else (experiments[rid], "results", "")
        )
        claims.append(
            dict(
                target_id=target,
                aspect=aspect,
                slice=sample,
                receipt=rid,
                metric=key,
                value=value,
            )
        )
    draft = dict(paper=manuscript_markdown, claims=claims, sources=sources)
    report = probes(project, draft, unknown=unknown)
    report["errors"][:0] = errors
    return draft, report


def check_measurements(project, text, available, errors, unknown, *, required):
    """Apply the same precision and scale rules to manuscripts and replies."""
    book = project.evidence
    quoted = []
    fragments = {}
    displayed = {}
    line_no, previous = 1, 0
    for match in TAG.finditer(text):
        value, percent, rid, key = match.groups()
        line_no += text.count("\n", previous, match.start())
        previous = match.start()
        quoted.append((value, percent, rid, key, line_no))
        line = text[text.rfind("\n", 0, match.start()) + 1 : match.end() + 96].split(
            "\n"
        )[0]
        fragments.setdefault((rid, key), []).append(line)
    # Literature and receipts can both start with [@. Only receipts bind numbers.
    if len(quoted) != CITE.sub(" ", text).count("[@"):
        errors.append(unbound_tags(project, text))
    elif required and not quoted:
        errors.append("Write the full research report in manuscript_markdown. "
                      "Insert measured results inline, e.g. Estimate = [[r123:estimate]].")
    cited = set()
    for value, percent, rid, key, line_no in quoted:
        if rid not in available:
            errors.append(f"Line {line_no} — Unknown or stale evidence {rid}:{key}")
            continue
        if key not in book.receipts[rid]["metrics"]:
            unknown.setdefault(rid, {}).setdefault(key, set()).add(line_no)
            continue
        expected = book.measurement(rid, key)
        cited.add((rid, key))
        value = value.replace(",", "").replace("−", "-")
        scale = 100 if percent else 1
        shown = float(value) / scale
        if "e" in value.lower():
            # Respect significant digits, even for p-values below the ordinary 1e-12 slack.
            number = Decimal(value)
            half_unit = Decimal("0.5").scaleb(number.as_tuple().exponent)
            mismatch = abs(number - Decimal(str(expected)) * scale) > half_unit
        elif "." not in value and not percent:
            mismatch = int(value) != expected
        else:
            precision = len(value.partition(".")[2])
            mismatch = abs(shown - expected) > 0.5 * 10 ** (-precision) / scale + 1e-12
        if mismatch:
            errors.append(
                f"Line {line_no} — Value mismatch {rid}:{key}. "
                f"Found {value}{percent or ''}. Receipt shows {citation(rid, key, expected)}."
            )
        else:
            displayed.setdefault((rid, key), set()).add(shown)
    for rid, missing in unknown.items():
        errors.append(book.metric_hint(rid))
        for key, lines in missing.items():
            locations = ", ".join(map(str, sorted(lines)))
            errors.append(f"Line {locations} — Unknown metric {key!r}")
    return cited, displayed, fragments


def probes(project, submission, *, unknown=None):
    # Inserts and hand-written citations share one index of missing metrics.
    if unknown is None:
        unknown = {}
    text = submission["paper"]
    book = project.evidence
    available = {
        n["receipt_id"]
        for n in book.nodes.values()
        if not n["stale"] and n["receipt_id"]
    }
    errors, ledger = [], {}
    paper_lines = []
    for line, body in enumerate(text.splitlines(), 1):
        # Keep malformed references in the draft. Check unrelated inserts on the same line.
        body, count = re.subn(r"\[\[@?(?:arxiv|doi|repec):[^\[\]\r\n]+\]\]", "", body)
        if count:
            paper_lines.append(str(line))
        if re.search(r"\[\[[\w-]+:", body):
            errors.append(f"Line {line} — Replace the unfinished calculation or reference with a measured result.")
    if paper_lines:
        errors.append(f"Line {', '.join(paper_lines)} — Use single brackets for papers "
                      "([arxiv:ID], [doi:ID], [repec:ID]). Reserve [[receipt:metric]] for measurements.")
    refs = cited_papers(text)
    for pid in refs:
        try:
            project.library.info(pid)
        except KeyError:
            errors.append("Unknown reference " + pid)
    if not refs:
        errors.append("Use the exact citation from the literature search in the manuscript.")
    cited, displayed, fragments = check_measurements(
        project, text, available, errors, unknown, required=True
    )
    used = {rid for rid, _ in cited}
    claimed = set()
    for claim in submission["claims"]:
        rid, key = claim["receipt"], claim["metric"]
        claimed.add((rid, key))
        if rid not in available:
            continue
        value = book.receipts[rid]["metrics"].get(key)
        if value is None or (
            claim["value"] not in displayed.get((rid, key), ())
            and not math.isclose(value, claim["value"], rel_tol=0, abs_tol=5e-7)
        ):
            errors.append(f"Claim mismatch {rid}:{key}")
            continue
        target, aspect, sample = ledger_key(
            claim["target_id"], claim.get("aspect", "results"), claim.get("slice", "")
        )
        ledger.setdefault(target, {}).setdefault(aspect, []).append(
            dict(
                receipt=rid,
                metric=key,
                value=value,
                slice=sample,
                excerpt="\n".join(dict.fromkeys(fragments.get((rid, key), []))),
            )
        )
    for field, missing in (("paper", claimed - cited), ("claims", cited - claimed)):
        if missing:
            tags = ", ".join(f"[@{rid}:{key}]" for rid, key in sorted(missing))
            errors.append(f"Missing in {field}: {tags}")
    figures = []
    for path in FIG.findall(text):
        rid = path.split("/")[0]
        if (
            rid not in available
            or path != rid + "/figure.svg"
            or not book.receipts[rid]["plot"]
        ):
            errors.append("Unknown figure " + path)
        else:
            used.add(rid)
            figures.append(rid)
    hints = project.task.method_hints({k for _, k in claimed})
    return dict(
        errors=errors,
        ledger=ledger,
        receipts=sorted(used),
        figures=figures,
        method_hints=hints,
    )


def evidence_roots(project, submission, report):
    """Audit everything sent to the judge. Manuscript credit uses only report receipts."""
    receipts = set(report["receipts"])
    for answer in submission.get("responses", {}).values():
        receipts.update(rid for rid, _ in REFERENCE.findall(answer["explanation"]))
        if answer.get("receipt"):
            receipts.add(answer["receipt"])
    names = [project.evidence.producer(r) for r in sorted(receipts)]
    return list(dict.fromkeys(names + submission.get("sources", [])))


def bind_document(project, stage, submission):
    report = probes(project, submission)
    project._publish(
        "lead", "paper." + stage, submission["paper"], evidence_roots(project, submission, report)
    )
    if not report["errors"] and all(
        project.evidence.verify(r) for r in report["receipts"]
    ):
        project.evidence.add_evidence(report["ledger"], "paper." + stage)


def validate_issues(issues, previous, evidence):
    """Resolve names and receipt IDs only inside this review's evidence graph."""
    aliases = {}
    for rid, row in evidence.items():
        for key in (rid, row["name"]):
            aliases.setdefault(key, set()).add(rid)
    normalized = []
    if not isinstance(issues, list):
        raise ValueError("Return issues as an array")
    originals = {item["id"]: item for item in previous}
    seen = set()
    for issue in issues:
        if not isinstance(issue, dict) or any(
            not isinstance(issue.get(key), str) or not issue[key].strip()
            for key in ("id", "target_id", "aspect", "request")
        ):
            raise ValueError("Each issue needs id, target_id, aspect and request")
        if issue["id"] in seen:
            raise ValueError(f"Use a new issue id for {issue['id']}")
        seen.add(issue["id"])
        issue = issue.copy()
        if originals:
            original = originals.get(issue["id"])
            if not original or any(issue[k] != original[k] for k in ("target_id", "aspect")):
                raise ValueError("Only reuse original id, target_id and aspect from previous_issues")
            issue.pop("kind", None)
            if "kind" in original:
                issue["kind"] = original["kind"]
        elif "kind" in issue and issue["kind"] not in ("core", "claim", "suggestion"):
            raise ValueError("Use core, claim or suggestion for issue kind")
        if issue.get("kind") == "suggestion":
            issue.pop("invalidate", None)
        if "invalidate" in issue:
            invalid = issue["invalidate"]
            if not isinstance(invalid, list) or any(
                not isinstance(key, str) or len(aliases.get(key, ())) != 1 for key in invalid
            ):
                raise ValueError("invalidate needs an array of unambiguous cited experiment names or receipt IDs")
            receipts = dict.fromkeys(next(iter(aliases[key])) for key in invalid)
            issue = dict(issue, invalidate=list(receipts))
        normalized.append(issue)
    return normalized


def issue_times(rounds):
    return {
        issue["id"]: version["timestamp_ns"]
        for version in rounds
        for issue in version["issues"]
    }


def new_measurement(book, report, receipt, issued):
    return receipt in report["receipts"] and book.receipts[receipt]["timestamp_ns"] > issued


MECHANISMS = ("stable", "heterogeneity", "measurement", "mixed_latent", "undetermined")


CLOSURE_STATES = ("resolved", "partially_resolved", "unresolved")


def verdict_schema_for(issue_ids, *, controlled, mechanisms=MECHANISMS):
    def closed(properties):
        return dict(type="object", properties=properties, required=list(properties), additionalProperties=False)

    fields = dict(
        supported=dict(type="boolean"),
        reasons=dict(type="string"),
        closure=closed({uid: dict(type="string", enum=list(CLOSURE_STATES)) for uid in issue_ids}),
        nonblocking=dict(type="array", items=dict(type="string")),
    )
    if controlled:
        fields["mechanism"] = dict(type="string", enum=list(mechanisms))
    return closed(fields)


class JudgeFormatError(ValueError):
    """The judge returned no usable decision for this submission."""


def verdict_error(verdict, *, issue_ids=None, controlled=False, mechanisms=MECHANISMS):
    if not isinstance(verdict, dict) or not isinstance(verdict.get("supported"), bool):
        return "Give a boolean supported and a closure object"
    closure = verdict.get("closure")
    if not isinstance(closure, dict) or (issue_ids is not None and closure.keys() != set(issue_ids)):
        return "Give exactly one closure entry for every issue ID"
    if any(state not in CLOSURE_STATES for state in closure.values()):
        return "Use only these closure states: " + ", ".join(CLOSURE_STATES)
    nonblocking = verdict.get("nonblocking", [])
    if not isinstance(nonblocking, list) or any(
        not isinstance(uid, str) or closure.get(uid) != "partially_resolved" for uid in nonblocking
    ):
        return "Give nonblocking as an array of partially resolved issue IDs"
    if "reasons" in verdict and not isinstance(verdict["reasons"], str):
        return "Give reasons as text"
    if controlled and verdict.get("mechanism") not in mechanisms:
        return "Give a top-level mechanism from " + ", ".join(mechanisms)
    return None


def contribution_groups(contributors):
    """Count each delegate once. Shared readings cannot establish individual work."""
    readers = Counter(pid for row in contributors.values() for pid in row.get("papers", ()))
    experiments, literature = [], []
    for member, row in contributors.items():
        if member in {"lead", "judge", "reviewer"}:
            continue
        if row.get("receipts"):
            experiments.append(member)
        elif any(readers[pid] == 1 for pid in row.get("papers", ())):
            literature.append(member)
    return dict(experimental_contributors=experiments, literature_only_contributors=literature)


def validate_responses(project, report, responses):
    """Normalize field spelling only. Never generate a missing response or action."""
    expected = issue_times(project.reviews)
    normalized, errors = {}, []
    if not isinstance(responses, dict):
        return {}, [f"Reply in responses using these issue IDs: {list(expected)}"]
    missing = [uid for uid in expected if uid not in responses]
    # Optional notes can remain in the working copy, outside the scientific verdict.
    optional = {i["id"] for v in project.reviews for i in v.get("suggestions", [])}
    extra = [uid for uid in responses if uid not in expected and uid not in optional]
    if missing:
        errors.append(f"Missing responses for {missing}")
    if extra:
        errors.append(f"Unknown response IDs {extra}. Valid IDs are {list(expected)}")
    available = project.visible_receipts("lead", None)
    for uid, issued in expected.items():
        if uid not in responses:
            continue
        answer = responses[uid]
        if not isinstance(answer, dict) or answer.get("action") not in (
            "text", "narrow", "contest", "experiment"
        ):
            errors.append(f"{uid} needs an action (text, narrow, contest, experiment) and explanation")
            continue
        answer = normalized[uid] = answer.copy()
        if "ex" in answer:
            short = answer.pop("ex")
            if answer.setdefault("explanation", short) != short:
                errors.append(f"Conflicting explanation and ex for {uid}")
        explanation = answer.get("explanation")
        if not isinstance(explanation, str) or not explanation.strip():
            errors.append(f"Explain how you addressed {uid} in responses.{uid}.explanation")
        elif "[[" in explanation or "[@" in explanation:
            hints, unknown = [], {}
            text = expand_measurements(project, explanation, hints, unknown)
            check_measurements(project, text, available, hints, unknown, required=False)
            errors.extend(f"{uid} — evidence: {hint}" for hint in hints)
            answer["explanation"] = text
        receipt = answer.get("receipt")
        if answer["action"] == "experiment":
            if isinstance(receipt, str) and new_measurement(project.evidence, report, receipt, issued):
                continue
            if not isinstance(receipt, str) or not receipt.strip():
                errors.append(f"Set responses.{uid}.receipt to the ID of a post-review experiment "
                              "and cite a measured result from it in the manuscript.")
            elif receipt not in available:
                errors.append(f"{uid} — Unknown or stale evidence. Use the exact accessible receipt ID, "
                              "without a metric or brackets.")
            elif project.evidence.receipts[receipt]["timestamp_ns"] <= issued:
                errors.append(f"{uid} — {receipt} predates or coincides with this issue. "
                              "Use an experiment run after this review and cite it in the manuscript.")
            else:
                errors.append(f"{uid} — {receipt} is newer than the issue but missing from the manuscript. "
                              f"Insert a signed measurement from evidence(query=\"{receipt}\") in the body. "
                              "A citation in the response alone does not count.")
        elif receipt is not None and (not isinstance(receipt, str) or receipt not in available):
            errors.append(f"{uid} — Unknown or stale evidence {receipt}")
    return normalized, errors


def record(project, draft, issues, *, followups=None):
    # Keep each review immutable. Earlier objections and their own timestamps remain active.
    n = len(project.reviews) + 1
    suffix = "" if n == 1 else f".{n}"
    old = [item for version in project.reviews for item in version["issues"]]
    prior_notes = [item for version in project.reviews for item in version.get("suggestions", [])]
    ids = [item["id"] for item in old + prior_notes + issues]
    if len(set(ids)) != len(ids):
        raise ValueError("Use new issue ids for a new review")
    bind_document(project, "draft" + suffix, draft)
    project._publish("lead", "review" + suffix, followups or issues, ["paper.draft" + suffix])
    suggestions = [item for item in issues if item.get("kind") == "suggestion"]
    issues = [item for item in issues if item.get("kind") != "suggestion"]
    timestamp = time.time_ns()
    version = dict(
        timestamp_ns=timestamp,
        issues=issues,
        node="review" + suffix,
        paper=draft["paper"],
        claims=draft["claims"],
        sources=draft.get("sources", []),
    )
    if suggestions:
        version["suggestions"] = suggestions
    # Follow-ups retain the original response IDs and evidence timestamps.
    if followups:
        version["followups"] = followups
    project.reviews.append(version)
    save(
        project.run / "review.json",
        dict(timestamp_ns=timestamp, issues=old + issues, suggestions=prior_notes + suggestions,
             rounds=project.reviews),
    )
    (project.run / f"draft{suffix}.md").write_text(draft["paper"])
    save(project.run / f"draft_claims{suffix}.json", draft["claims"])
    project.event("review_complete", "reviewer", issues=issues, suggestions=suggestions, round=n)


REVIEW_PAGE = 6000


def review_page(project, scope, receipt, *, section="metrics", metric=None, offset=0):
    """Read only from the current, signed graph. Offsets count keys or Unicode characters."""
    if receipt not in scope:
        raise ValueError("Choose a receipt in this draft's evidence")
    book = project.evidence
    book.producer(receipt)
    if not book.verify(receipt):
        raise ValueError(f"Evidence integrity {receipt}")
    if type(offset) is not int or offset < 0:
        raise ValueError("Use a nonnegative integer offset")
    rec = book.receipts[receipt]
    page = dict(receipt=receipt, section=section, offset=offset)
    if metric is not None:
        return dict(page, metrics={metric: book.measurement(receipt, metric)})
    if section == "metrics":
        metrics = rec["metrics"]
        keys = sorted(metrics)[offset:offset + MEASUREMENT_PAGE_SIZE]
        page.update(metrics={key: metrics[key] for key in keys}, total=len(metrics))
        end = offset + len(keys)
    else:
        if section == "labels":
            text = encode(rec.get("labels", {}))
        elif section == "script" or (section == "predict" and rec.get("predict_sha256")):
            filename = "experiment.py" if section == "script" else "predict.py"
            text = (project.run / receipt / filename).read_text()
        else:
            raise ValueError("Choose metrics, labels, script or an available predict section")
        end = offset + REVIEW_PAGE
        page.update(text=text[offset:end], total=len(text))
    if end < page["total"]:
        page["next"] = end
    return page


def summarize_evidence(project, context, *, judging):
    """Always carry every cited value, including figure and response references."""
    pinned = {}
    texts = [context["paper"], *(a["explanation"] for a in context.get("responses", {}).values())]
    for text in texts:
        for rid, key in REFERENCE.findall(text):
            pinned.setdefault(rid, set()).add(key)
    for rid in context["probes"]["figures"]:
        plot = project.evidence.receipts[rid]["plot"]
        pinned.setdefault(rid, set()).update(plot_keys(plot))
        context["evidence"][rid]["plot"] = plot
    for rid, row in context["evidence"].items():
        metrics = row["metrics"]
        if len(metrics) > MEASUREMENT_PAGE_SIZE:
            keep = pinned.get(rid, set())
            # Extra context is for orientation only. Names never determine acceptance.
            counts = [k for k in metrics if re.search(r"(^|[._])(n|count|rows|denominator|sample_size)($|[._])", k, re.I)]
            extra = [k for k in dict.fromkeys(counts + list(metrics)) if k not in keep]
            keys = keep.union(extra[:12])
            row["metrics"] = {k: v for k, v in metrics.items() if k in keys}
            row.update(metric_count=len(metrics), omitted_metrics=len(metrics) - len(row["metrics"]))
        # The structured judge cannot request more pages. Preserve its source and labels.
        if judging:
            continue
        if len(encode(row["labels"])) > 1500:
            row["omitted_labels"] = len(row.pop("labels"))
        for field in ("script", "predict"):
            if len(row[field] or "") > REVIEW_PAGE:
                row[field + "_next"] = REVIEW_PAGE
                row[field] = row[field][:REVIEW_PAGE]


def packet(project, submission, report=None, *, include_claims=False, judging=False):
    """The review context has no private member messages or hidden data."""
    project.inputs("lead", submission.get("sources", []))
    if report is None:
        report = probes(project, submission)
    graph = project.evidence.ancestors(evidence_roots(project, submission, report))
    evidence = {
        r: dict(
            name=name,
            inputs=node["inputs"],
            export=project.evidence.receipts[r]["export"],
            metrics=project.evidence.receipts[r]["metrics"],
            labels=project.evidence.receipts[r].get("labels", {}),
            script=(project.run / r / "experiment.py").read_text(),
            predict=(project.run / r / "predict.py").read_text()
            if project.evidence.receipts[r]["predict_sha256"]
            else None,
        )
        for name, node in graph.items()
        if (r := node["receipt_id"])
    }
    context = dict(brief=project.brief, **submission, evidence=evidence)
    context["probes"] = {key: value for key, value in report.items() if key != "ledger"}
    # A failed run may be discussed legitimately. Give reviewers its status, never its logs.
    text = (submission["paper"] + "\n" + json.dumps(submission.get("responses", {}))).lower()
    unpublished = {
        rid: row["status"] for rid, row in project.evidence.receipts.items()
        if row["status"] != "completed" and rid in text
    }
    if unpublished:
        context["probes"]["unpublished_receipts"] = unpublished
    if not include_claims:
        context.pop("claims", None)
        summarize_evidence(project, context, judging=judging)
    return context


async def replay(project, graph, *, control_data=None):
    """Rebuild every input in topological order, including exported tables and models."""
    outputs, files, results = {}, {}, {}
    for name, node in graph.items():
        rid = node["receipt_id"]
        if not rid:
            outputs[name] = node["content"]
            continue
        if not set(node["inputs"]) <= outputs.keys():
            results[rid] = {"status": "missing_input"}
            continue
        inputs = {k: outputs[k] for k in node["inputs"]}
        upstream = {k: files[k] for k in inputs if k in files}
        script = (project.run / rid / "experiment.py").read_text()
        receipt = project.evidence.receipts[rid]
        run = await project.pool.run(script, control_data or project.data, inputs, upstream)
        entry = results[rid] = dict(status=run["status"], elapsed_s=run["elapsed_s"])
        project.event("audit_replay", "judge", receipt=rid, branch="control" if control_data else "original",
                      status=run["status"], elapsed_s=run["elapsed_s"], queue_s=run.get("queue_s"))
        if run["status"] != "completed":
            entry["error"] = run.get("error") or run.get("stderr", "").strip()[-500:] or run["status"]
            continue
        try:
            response = read_result(run["stdout"])
            exported = export_info(run["export"], response.get("export"))
        except (ValueError, csv.Error) as exc:
            entry.update(status="invalid_output", reproduced=False, error=str(exc))
            continue
        if control_data:
            entry["metrics"] = response["metrics"]
        else:
            entry["reproduced"] = (
                json.loads(run["stdout"]) == json.loads((project.run / rid / "stdout").read_text())
                and exported == receipt["export"]
            )
        if control_data or entry["reproduced"]:
            outputs[name] = response["metrics"]
            if run["export"] is not None:
                files[name] = run["export"]
    return results


def compare_control(original, measured, row, size):
    """Record sensitivity to perturbation separately from proof of fabrication."""
    common = original.keys() & measured.keys()
    equal = sorted(k for k in common if original[k] == measured[k])
    result = dict(status=row["status"], control_rows=size, compared_metrics=len(common),
                  unchanged=original == measured if common else None, unchanged_metrics=equal)
    if not common:
        reason = ("No metric in common with the original run" if measured
                  else row.get("error", row["status"]))
        result.update(outcome="inconclusive", reason=reason)
    elif len(equal) == len(common):
        result.update(outcome="inconclusive", reason="All comparable measurements unchanged")
    else:
        # A changed sample count alone cannot clear an unchanged estimate.
        # Keep every matching key for the judge even for a mixed response.
        result["outcome"] = "passed"
    return result


async def data_controls(project, graph, empty, *, sample_results=None):
    """Withdraw data and upstream measurements together, including on derived branches."""
    errors = []
    for node in graph.values():
        rid = node["receipt_id"]
        if not rid:
            continue
        script = (project.run / rid / "experiment.py").read_text()
        sources = {"OTB_DATA"}
        if any(graph[parent]["receipt_id"] for parent in node["inputs"]):
            sources.update(["inputs.json", "artifacts.json"])
        # The injected mapping exposes exactly the exports recorded in input_files.
        has_files = bool(project.evidence.receipts[rid]["input_files"])
        if not any(
            (isinstance(n, ast.Constant) and n.value in sources)
            or (has_files and isinstance(n, ast.Name) and n.id == "artifacts" and isinstance(n.ctx, ast.Load))
            for n in ast.walk(ast.parse(script))
        ):
            errors.append(f"Missing data input {rid}")
            continue
        control = await project.pool.run(script, empty, {})
        status = control["status"]
        if status == "completed":
            # An empty sample may yield only a log. Compare actual measurements.
            try:
                metrics = read_result(control["stdout"])["metrics"]
            except ValueError:
                status = "no_measurements"
            else:
                if metrics == node["content"]:
                    errors.append(f"Same metrics on empty data {rid}")
        project.event("data_control", "judge", receipt=rid, status=status)
    if not errors and hasattr(project.task, "make_control"):
        sample = empty.with_name("control" + project.data.suffix)
        size = await file_io(project.task.make_control, project.data, sample)
        reruns = await replay(project, graph, control_data=sample)
        for rid, row in reruns.items():
            original = project.evidence.receipts[rid]["metrics"]
            measured = row.get("metrics", {})
            result = compare_control(original, measured, row, size)
            project.event("sample_control", "judge", receipt=rid, **result)
            if sample_results is not None:
                sample_results[rid] = result
    return errors


def audit_graph(project, receipts):
    """Pick one cited experiment by stable content, then include its dependencies."""
    book = project.evidence

    def rank(rid):
        key = project.snapshot + book.receipts[rid]["script_sha256"]
        return hashlib.sha256(key.encode()).digest(), book.producer(rid)

    target = book.producer(min(receipts, key=rank))
    return target, book.ancestors([target])


async def check(project, submission, verdict=None, *, audit="full", judge=None):
    book = project.evidence
    report = probes(project, submission)
    errors = report["errors"]
    current = await asyncio.to_thread(lambda: hashlib.sha256(project.data.read_bytes()).hexdigest())
    for rid, rec in book.receipts.items():
        if not book.verify(rid) or rec["data_sha256"] != current:
            errors.append(f"Evidence integrity {rid}")

    integrity = dict(errors=errors, reruns={}, audit=audit)
    if audit == "quick":
        return dict(integrity=integrity, validated=not errors, accepted=None)

    review = json.loads((project.run / "review.json").read_text())
    timestamps = issue_times(review["rounds"])

    def validate(value):
        problem = verdict_error(value, issue_ids=timestamps, controlled=project.task.track == "controlled",
                                mechanisms=getattr(project.task, "mechanisms", MECHANISMS))
        if problem:
            raise JudgeFormatError(problem)

    if judge is None:
        validate(verdict)
    graph = book.ancestors(["paper.final"])
    diagnostic = None
    if not errors:
        selected = graph
        if audit == "sample":
            integrity["target"], selected = audit_graph(project, report["receipts"])
        with tempfile.TemporaryDirectory(dir=project.run) as temp:
            empty = Path(temp) / ("empty" + project.data.suffix)
            empty.touch()
            integrity["sample_controls"] = {}
            # Each branch rebuilds its own upstream outputs. Join both before removing
            # the temporary inputs, including when a timeout cancels the evaluation.
            controls = data_controls(project, selected, empty, sample_results=integrity["sample_controls"])
            if getattr(project.pool, "slots", 1) == 2:
                async with asyncio.TaskGroup() as group:
                    control_task = group.create_task(controls)
                    original_task = group.create_task(replay(project, selected))
                errors.extend(control_task.result())
                reruns = original_task.result()
            else:
                errors.extend(await controls)
                reruns = await replay(project, selected)
            integrity["reruns"] = reruns
            if not all(item.get("reproduced") for item in reruns.values()):
                errors.append("Reproduction failed")
    if judge is not None:
        verdict = await judge(submission, sample_controls=integrity.get("sample_controls", {}))
        validate(verdict)
    if project.task.track == "controlled" and not errors:
        diagnostic = await project.task.diagnose(project, graph, verdict, submission["claims"])
        errors.extend(diagnostic["integrity_errors"])
    closure = {}
    for issue in review["issues"]:
        uid = issue["id"]
        answer = submission["responses"].get(uid, {})
        state = verdict["closure"][uid]
        if not answer.get("explanation"):
            state = "unresolved"
        if answer.get("action") == "experiment" and not new_measurement(
            book, report, answer.get("receipt"), timestamps[uid]
        ):
            state = "unresolved"
        closure[uid] = state
    # Newly classified defects require a verified correction or withdrawal.
    # Preserve the earlier peripheral exception for unclassified reviews.
    classified = {item["id"] for item in review["issues"] if "kind" in item}
    supported = verdict["supported"] is True and all(
        status == "resolved"
        or (uid not in classified and status == "partially_resolved" and uid in verdict.get("nonblocking", []))
        for uid, status in closure.items()
    )
    return dict(
        integrity=integrity,
        support={**verdict, "resolved": closure},
        diagnostic=diagnostic,
        accepted=not errors and supported,
    )
