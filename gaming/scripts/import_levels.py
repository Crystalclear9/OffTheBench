"""Import gym-cooking's native level files without copying layouts or solver traces."""

import argparse
import hashlib
import json
from pathlib import Path

from scripts.prepare import COOK, REV
from runtime.tasks import ROOT

RECIPES = {
    "SimpleTomato": ("a chopped tomato on a plate", "Plate-ChoppedTomato"),
    "SimpleLettuce": ("chopped lettuce on a plate", "ChoppedLettuce-Plate"),
    "Salad": ("chopped tomato and lettuce together on one plate", "ChoppedLettuce-Plate-ChoppedTomato"),
}


def convert(level: Path, players: int):
    raw = level.read_bytes()
    layout, menu, spawns = raw.decode().strip().replace("\r\n", "\n").split("\n\n")
    if len(layout.splitlines()) != 7 or not 2 <= players <= len(spawns.splitlines()):
        raise ValueError(f"invalid map or player count: {level}")
    recipes = [RECIPES[r.strip()] for r in menu.splitlines()]
    return {
        "id": level.stem,
        "game": "gym-cooking",
        "players": players,
        "goal": "Deliver " + " AND separately ".join(desc for desc, _ in recipes) + ".",
        "initial": {
            "level": level.stem,
            "ticks": 120,
            "seed": 1,
            "layout_sha256": hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest(),
            "revision": REV,
        },
        "check": {"dishes": [name for _, name in recipes]},
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--players", type=int, default=3)
    ap.add_argument("--out", type=Path, default=ROOT / "queries/levels.jsonl")
    args = ap.parse_args()
    rows = [convert(f, args.players) for f in sorted((COOK / "gym_cooking/utils/levels").glob("*.txt"))]
    if not rows:
        raise SystemExit("Run ./run.sh scripts.prepare first")
    args.out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf8")
    print(f"{len(rows)} native levels imported into {args.out}")
