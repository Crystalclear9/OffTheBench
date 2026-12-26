"""Standalone game runner. Use the repository entry point for mixed batches."""
import argparse
import asyncio
from pathlib import Path

from .episode import main
from .tasks import ROOT

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--harness", choices=["opencode", "codex", "copilot"], default="opencode")
    parser.add_argument("--dataset", type=Path, default=ROOT / "queries/cases.jsonl")
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--case", default="lab-3")
    parser.add_argument("--mode", choices=["control", "fixture", "free", "paid"], default="control")
    parser.add_argument("--period", type=float, default=0)
    raise SystemExit(0 if all(s == "success" for s in asyncio.run(main(parser.parse_args()))) else 1)
