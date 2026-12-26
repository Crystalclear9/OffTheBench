"""Identity and runtime parameters of one game instance."""
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".local"


@dataclass(frozen=True)
class Task:
    task_id: str
    dataset: str
    source_id: str
    source_version: str
    environment: str
    goal: str
    participants: int
    timeout: int
    initial_state: dict
    evaluator: str
    evaluation_config: dict
