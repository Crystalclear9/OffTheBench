"""Run a single native game, preserving its clock, MCP tools and transfer semantics."""
import hashlib
import json
import math
import os
import time
from pathlib import Path

from runtime.cases import load_cases
from runtime.episode import CONTROLS, Episode, save
from runtime.tasks import ROOT


class MeasuredGame(Episode):
    def __init__(self, *args, emit, **kwargs):
        self.notify = emit
        self.offered, self.taken, self.plays = {}, {}, {}
        super().__init__(*args, **kwargs)

    def emit(self, kind, **fields):
        event_id = super().emit(kind, **fields)
        if kind == "game.submit":
            op, args, member = fields["op"], fields["args"], fields["player"]
            self.notify("tool.start", call_id=event_id, member=member, tool=op)
            if op == "play":
                self.plays[event_id] = (member, args.get("seat"))
        elif kind == "game.receipt":
            self.notify("tool.end", call_id=fields["action_id"], member=fields["player"],
                        tool=fields["op"], ok=fields["result"].get("ok", False))
        elif kind == "team.transfer":
            seat = fields["seat"]
            if seat in self.taken:
                self.notify("need.withdrawn", ref=self.taken.pop(seat)[0], reason="superseded_transfer")
            if seat in self.offered:
                self.taken[seat] = (self.offered.pop(seat), fields["player"])
            self.notify(kind, **fields)
        elif kind == "world.step":
            for seat, action in enumerate(fields["action_ids"]):
                if seat not in self.taken:
                    continue
                ref, who = self.taken[seat]
                if self.plays.get(action) == (who, seat):
                    self.notify("need.used", ref=ref, member=who, seat=seat,
                                action_id=action, tick=fields["tick"])
                    del self.taken[seat]
            if fields["done"]:
                self.notify("world.terminal", tick=fields["tick"], lag_s=fields["lag"])
        elif kind == "cli.tool_use":
            self.notify("client.tool", member=fields["player"], call=fields["call_id"],
                        session=fields["session_id"], action_id=fields["action_id"], tool=fields["tool"])
        elif kind in ("team.invite", "game.superseded", "cli.started", "cli.closed", "system.sample"):
            event = ("member.resume" if fields.get("resumed") else "member.join") if kind == "cli.started" else kind
            self.notify(event, **fields)
        elif kind == "evaluation.finished":
            self.notify(kind, **fields)
        return event_id

    def evaluate_world(self):
        status, score = super().evaluate_world()
        if status == "success":
            digest = hashlib.sha256((self.out / "evidence.json").read_bytes()).hexdigest()
            save(self.out / "receipt.json", dict(version=digest, accepted=True, case=self.task.task_id,
                 final_state="evidence.json", tick=self.world.tick, score=score,
                 config_sha256=hashlib.sha256((self.out/"config.json").read_bytes()).hexdigest(),
                 dataset_sha256=(self.service or {}).get("options", {}).get("dataset_sha256")))
            self.result = dict(status="accepted", evidence_ref="game/receipt.json", delivery_id=digest)
        else:
            self.result = dict(status="incomplete", reason="game.incomplete")
        if self.service is not None:
            self.notify("game.result", **self.result)
        return status, score

    def action(self, p, op, args, aid):
        result = super().action(p, op, args, aid)
        if op == "offer" and result.get("ok"):
            seat = args["seat"]
            if seat in self.offered:
                self.notify("need.withdrawn", ref=self.offered[seat])
            self.offered[seat] = str(aid)
            self.notify("need.open", ref=str(aid), trigger="seat_offer", seat=seat,
                        member=p, recipient=args["to"])
        return result


class Engine:
    async def run(self, spec, emit, submitted):
        opts = spec["options"]
        dataset = opts.get("dataset", "extension" if spec["case_ref"] == "flatland/rail-oncall" else "cases")
        packs = {name: str(ROOT / "queries" / (name + ".jsonl")) for name in ("extension", "cases", "levels")}
        if os.getenv("OTB_GAME_INDEX"):
            packs = json.loads(os.environ["OTB_GAME_INDEX"])
        if dataset not in packs:
            raise ValueError("unrecognized game dataset")
        path = Path(packs[dataset])
        cases = load_cases(path, expected=opts.get("dataset_sha256"))
        task = cases[spec["case_ref"].split("/")[-1]]
        if task.task_id != spec["case_ref"]:
            raise ValueError("game does not match case")
        period = opts.get("period_s", 0.85)
        client = opts.get("client", "opencode")
        if client not in ("opencode", "control") or not math.isfinite(period) or period < 0:
            raise ValueError("invalid game settings")
        control = client == "control"
        if (control and task.source_id not in CONTROLS) or (not control and not period):
            raise ValueError("invalid game control or period")
        out = Path(spec["workdir"]) / "game"
        episode = MeasuredGame(task, out, "control" if control else "online", period,
                               time.monotonic(), emit=emit, service=None if control else spec)
        status = await episode.run()
        if status not in ("success", "incomplete"):
            return dict(status=status, reason="game." + status)
        return episode.result
