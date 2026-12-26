"""Dataset adapter: trusted per-game parameters, no solver actions in the dataset."""

from queries.catalog import read_pack
from collections import Counter
from importlib.metadata import version

from runtime.games import GAMES
from scripts.prepare import REV
from runtime.tasks import ROOT, Task


def load_cases(path=ROOT / "queries/cases.jsonl", *, expected=None):
    cases = {}
    _, entries = read_pack(path, expected)
    for key, r in entries.items():
        game, n = r["game"], r["players"]
        if game not in GAMES:
            raise ValueError(f"no simulator for {game}")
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
