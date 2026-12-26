"""Dataset adapter: trusted per-game parameters, no solver actions in the dataset."""

import json
import re
from collections import Counter
from importlib.metadata import version

from runtime.games import GAMES
from scripts.prepare import REV
from runtime.tasks import ROOT, Task


def load_cases(path=ROOT / "queries/cases.jsonl"):
    cases = {}
    for line in path.read_text(encoding="utf8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        game = r["game"]
        n = r["players"]
        key = r["id"]
        if (
            not re.fullmatch("[a-zA-Z0-9_-]+", key)
            or key in cases
            or game not in GAMES
            or type(n) != int
            or not 2 <= n <= 32
        ):
            raise ValueError(f"invalid case {key}")
        if game == "screeps" and n != 4 or game == "gym-cooking" and n > 4:
            raise ValueError(f"unsupported team size: {key}")
        owners = r["initial"].get("owners")
        if owners is not None and (
            not isinstance(owners, list)
            or len(owners) != n
            or any(p not in {f"P{i}" for i in range(n)} for p in owners)
        ):
            raise ValueError(f"invalid initial controllers: {key}")
        if not 1 <= r["initial"]["ticks"] <= 10000 or not 0 < r.get("timeout", 180) <= 3600:
            raise ValueError(f"bad time budget: {key}")
        source = {
            "gym-cooking": REV,
            "flatland": version("flatland-rl"),
            "kaz": version("pettingzoo"),
            "screeps": "bcd05b68acad023d3907d59212bfd45a3413413b",
        }[game]
        cases[key] = Task(
            game + "/" + key,
            game,
            key,
            source,
            game,
            r["goal"],
            n,
            r.get("timeout", 180),
            r["initial"],
            game,
            r["check"],
        )
    return cases


def judge(task, s, tick):
    check = task.evaluation_config
    game = task.evaluator
    if game == "screeps":
        score = sum(n >= 5 for n in s["got"])
        return score >= check["orders"], score
    if game == "gym-cooking":
        wanted = check["dishes"] if "dishes" in check else [check["dish"]]
        return s["completed"] and Counter(wanted) <= Counter(s["delivered"]), len(s["delivered"])
    if game == "flatland":
        score = sum(t is not None for t in s["arrival"])
        return score >= check["trains"], score
    if game == "kaz":
        return not s["failed"] and tick >= task.initial_state["ticks"] and s["kills"] >= check[
            "kills"
        ], s["kills"]
    raise ValueError(game)
