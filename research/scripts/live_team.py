"""Exercise an A01 team with a live endpoint and the production research tools."""

import asyncio
import json
from collections import Counter

from runtime.adapter import ChatCompletions, JsonAgent
from runtime.batch import deliver, evaluate
from runtime.evidence import save
from runtime.library import Library
from runtime.report import index
from runtime.project import Project
from runtime.sandbox import Pool
from runtime.team import Team


class Probe(Team):
    """Bound each role to a single deliverable to isolate transport and tool use."""

    async def ask(self, name, instruction, **context):
        actor = self.p.members[name]
        return await self.turn(
            name, self.factory(name), actor.messages, context, instruction
        )

    async def literature(self):
        prompt = 'Find the original Folktables paper using the query Folktables Retiring Adult. Return JSON {"query":"short English query"} first, then {"id":"retrieved arXiv ID","note":"one sentence"} after receiving hits.'
        query = await self.ask("reader", prompt, brief=self.p.brief)
        hits = self.p.research("reader", "search", query=query["query"], k=3)
        note = await self.ask("reader", prompt, hits=hits)
        if note["id"] not in {hit["id"] for hit in hits}:
            raise ValueError("Select a retrieved source")
        self.p.publish_artifact("reader", "source", note, [])
        self.p.sleep("reader")

    async def analysis(self):
        prompt = """Return JSON {"script":"executable Python code"} only. Read pandas CSV via os.environ["OTB_DATA"].
Split the CA 2015 dataframe once: train, test = train_test_split(ca2015, random_state=42,test_size=0.2), then fit sklearn LogisticRegression(max_iter=500) using AGEP, WKHP to predict Y. Evaluate accuracy on CA 2015 test, TX 2015 and CA 2019 respectively. Use the columns STATE and YEAR. End the script with print(json.dumps({"metrics":{"base":float(a),"state":float(b),"year":float(c),"n":int(n)}})) where n is the CA test size and a is accuracy on the held-out CA rows, b on all TX 2015 rows and c on all CA 2019 rows. Use model.fit(train[features],train['Y']) and model.score(frame[features],frame['Y']) on each evaluation frame."""
        context = dict(brief=self.p.brief)
        while True:
            action = await self.ask("analyst", prompt, **context)
            result = await self.p.experiment(
                "analyst", "transfer", action["script"], []
            )
            if result.get("status") == "completed":
                for key in result["metrics"]:
                    self.p.register_evidence(
                        "analyst", "table1", "results", result["receipt_id"], key
                    )
                self.p.sleep("analyst")
                return
            context = dict(revise=result)

    async def research(self):
        p = self.p
        p.spawn_member("reader", "literature", "Select one relevant publication", [])
        p.spawn_member("analyst", "analysis", "Run one transfer study", [])
        async with asyncio.TaskGroup() as group:
            group.create_task(self.literature())
            group.create_task(self.analysis())
        source = p.inputs("lead", ["source"])["source"]
        rows = p.lookup("lead", "table1", "results")["results"]
        script = (p.run / rows[0]["receipt"] / "experiment.py").read_text()
        # Bind exact signed measurements to the model's interpretation in both versions.
        table = "\n".join(
            f"- {r['metric']} {r['value']} [@{r['receipt']}:{r['metric']}]"
            for r in rows
        )

        def manuscript(answer):
            paper = answer["manuscript_markdown"] + "\n\n[arxiv:" + source["id"] + "]\n\n" + table
            return dict(manuscript_markdown=paper, sources=["source"])

        prompt = """Write a compact scientific report in Chinese on the supplied evidence. Explain the protocol, direction and magnitude of accuracy changes, test sizes, uncertainty, scope and relevance of the literature note. The publisher appends the reference and numeric evidence table. Return JSON {"manuscript_markdown":"Markdown prose","responses":{}}. When given reviewer issues, revise the entire report and answer each issue by ID in responses as {"R1":{"action":"narrow","explanation":"..."}}. Use text or narrow as action."""
        draft = await self.ask(
            "lead",
            prompt,
            brief=p.brief,
            source=source,
            measurements=rows,
            script=script,
        )
        issues = await self.act("lead", "review", manuscript(draft))
        final = await self.ask(
            "lead", prompt, issues=issues, task="Submit final paper with responses."
        )
        return self.submit(dict(manuscript(final), responses=final["responses"]))


async def main():
    service = ChatCompletions.from_env()
    project = Project("A01", Library(), Pool(2))
    run = project.run
    print(run, flush=True)
    team = Probe(project, lambda name: JsonAgent(service))
    try:
        # Use the same delivery and offline checks as a single-case live batch.
        (delivery,) = await asyncio.gather(
            deliver(project, team, 600), return_exceptions=True
        )
        record = await evaluate(project, team, delivery, 600, mode="connectivity")
    finally:
        await service.client.aclose()
    index([record])
    events = [
        json.loads(line) for line in (run / "events.jsonl").read_text().splitlines()
    ]
    actors = {name: row["calls"] for name, row in record["usage"]["by_member"].items()}
    metrics = dict(
        model=service.model,
        calls=actors,
        usage=record["usage"],
        events=Counter(e["event"] for e in events),
        status=record["status"],
    )
    save(run / "live.json", metrics)
    print(json.dumps(metrics))
    if not (
        {"lead", "reviewer", "judge"} <= actors.keys()
        and len(actors) >= 5
        and record["status"] == "accepted"
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(main())
