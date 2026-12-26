"""Replay the first archived judge request once, outside the original evaluation."""

import argparse
import asyncio
import json
from pathlib import Path
from uuid import uuid4

from scenarios import CASES

from .adapter import ChatCompletions, InvalidReply, JsonAgent, verdict_schema
from .assessment import MECHANISMS, issue_times, verdict_error, verdict_schema_for
from .evidence import digest, encode


def archived_request(run):
    summary = json.loads((run / "summary.json").read_text())
    with (run / "events.jsonl").open() as stream:
        event = next((e for e in map(json.loads, stream)
                      if e["event"] == "inference_start" and e["member"] == "judge"), None)
    if not event or event["prefix"] or event["run"] != summary["id"]:
        raise ValueError("Missing complete first judge request for this run")
    messages = event["suffix"]
    context = json.loads(messages[-1]["content"])
    reviews = json.loads((run / "review.json").read_text())["rounds"]
    if (context["paper"].strip() != (run / "paper.md").read_text().strip()
            or context["responses"] != json.loads((run / "responses.json").read_text())
            or context["reviews"] != [dict(round=i, timestamp_ns=r["timestamp_ns"], issues=r["issues"],
                                           **({"followups": r["followups"]} if r.get("followups") else {}))
                                      for i, r in enumerate(reviews, 1)]):
        raise ValueError("Archived submission or review differs from judge request")
    task = CASES[summary["instance"]]
    settings = dict(issue_ids=list(issue_times(reviews)), controlled=summary["track"] == "controlled",
                    mechanisms=getattr(task, "mechanisms", MECHANISMS))
    return summary, messages, settings


async def replay(run, service):
    summary, messages, settings = archived_request(run)
    schema = verdict_schema_for(**settings)
    request = uuid4().hex
    token = verdict_schema.set(schema)
    try:
        reply, usage = await JsonAgent(service).decide(messages, request)
        error = verdict_error(reply, **settings)
    except InvalidReply as exc:
        reply, usage, error = exc.content, exc.usage, str(exc)
    finally:
        verdict_schema.reset(token)
    return dict(diagnostic_only=True, run=summary["id"], original_status=summary["status"],
                request=request, messages_sha256=digest(encode(messages)), model=service.model,
                verdict=reply, format_error=error, usage=usage)


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path, help="New diagnostic JSON outside the original run")
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(args.run.resolve()) or args.output.exists():
        parser.error("Choose a new file outside the original run")
    service = ChatCompletions.from_env("judge")
    async with service.client:
        result = await replay(args.run, service)
    with args.output.open("x") as output:
        output.write(encode(result) + "\n")
    if result["format_error"]:
        raise SystemExit(result["format_error"])


if __name__ == "__main__":
    asyncio.run(main())
