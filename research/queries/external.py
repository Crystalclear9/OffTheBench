"""Operator-provided natural Research commissions, using the native review and audit.

OTB_RESEARCH_PACKS accepts os.pathsep-separated JSONL files. Each row contains
{"id":"sample-01", "question":"Compare the two groups.", "data":"observations.csv"}.
Optional fields: description, full_data and difficulty. Data paths are relative to
the manifest. Only data is imported. New execution rules belong in an adapter.
"""
import csv
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re

from .base import ResearchTask, describe_csv


@dataclass(frozen=True)
class Commission(ResearchTask):
    commission: str
    question: str
    data: Path
    full_data: Path
    description: str
    level: str
    live_only = True

    @property
    def difficulty(self):
        return self.level

    @property
    def data_description(self):
        return describe_csv(self.data)

    def brief(self):
        return f"{self.question}\n{self.description}\n{self.deliverable}\nRead the CSV through OTB_DATA."


def csv_file(root, value):
    if not isinstance(value, str) or not value.strip() or Path(value).is_absolute():
        raise ValueError("Expected a relative CSV path")
    file = (root / value).resolve()
    if not file.is_relative_to(root) or file.suffix.lower() != ".csv" or not file.is_file():
        raise ValueError("CSV must be a file inside the research pack")
    with file.open(encoding="utf8") as stream:
        reader = csv.reader(stream)
        header = next(reader, [])
        first = next(reader, [])
        if not header or len(header) != len(set(header)) or not all(x.strip() for x in header):
            raise ValueError("CSV needs unique, nonempty column names")
        if len(first) != len(header):
            raise ValueError("CSV must include a data row matching the header")
    return file, header


def load_packs(registry):
    result = dict(registry)
    for item in os.getenv("OTB_RESEARCH_PACKS", "").split(os.pathsep):
        if not item:
            continue
        manifest = Path(item).resolve()
        for pos, raw in enumerate(manifest.read_text(encoding="utf8").splitlines(), 1):
            if not raw.strip():
                continue
            row = json.loads(raw)
            allowed = {"id", "question", "description", "difficulty", "data", "full_data"}
            if not isinstance(row, dict) or set(row) - allowed:
                raise ValueError(f"Unexpected field at {manifest.name}:{pos}")
            key, text, desc = row.get("id"), row.get("question"), row.get("description", "")
            level = row.get("difficulty", "medium")
            if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", key):
                raise ValueError("Invalid Research case ID")
            if key in result or key in {"all", "core", "A", "B", "C"}:
                raise ValueError(f"Duplicate or reserved Research case ID: {key}")
            if (not isinstance(text, str) or not text.strip() or not isinstance(desc, str)
                    or level not in ("easy", "medium", "hard")):
                raise ValueError(f"Invalid Research commission: {key}")
            data, header = csv_file(manifest.parent, row.get("data"))
            full = data
            if "full_data" in row:
                full, other = csv_file(manifest.parent, row["full_data"])
                if header != other:
                    raise ValueError(f"Inconsistent short/full columns: {key}")
            result[key] = Commission(key, text, data, full, desc, level)
    return result
