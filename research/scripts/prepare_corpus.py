"""Rebuild the frozen broad-topic additions from arXiv shards and Europe PMC JATS."""

import csv
import gzip
import hashlib
import json
import re
import subprocess
import unicodedata
from collections import Counter
from pathlib import Path

import duckdb
from prepare_literature import ROOT, xml_sections

CACHE = ROOT / ".cache/library-expansion"
INPUTS = ROOT / "assets/inputs"
SCRIPTS = ROOT / "scripts"


def normalized(title):
    return re.sub(r"[\W_]", "", unicodedata.normalize("NFKC", title).casefold())


def fetch(path, url, expected):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".part")
        subprocess.run(
            ["curl", "-fsSL", "--retry", "2", "-o", str(temp), url], check=True
        )
        with temp.open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != expected:
                raise ValueError(f"Source changed at {url}")
        temp.replace(path)
    with path.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != expected:
            raise ValueError(f"Corrupt source {path}")
    return path


def arxiv():
    with (SCRIPTS / "corpus_arxiv.tsv").open() as stream:
        selection = {r["id"]: r for r in csv.DictReader(stream, delimiter="\t")}
    shards = json.loads((SCRIPTS / "corpus_shards.json").read_text())
    paths = []
    for name, (url, digest) in shards.items():
        folder = CACHE if "-part-" in name else CACHE.parent
        paths.append(str(fetch(folder / name, url, digest)))
    # Limit extraction to one shard at a time. Preserve a stable order across builds.
    with duckdb.connect(config={"threads": 2}) as db:
        for path in sorted(paths):
            ids = [pid for pid, r in selection.items() if r["shard"] == Path(path).name]
            if not ids:
                continue
            rows = db.execute(
                """
                SELECT arxiv_id AS id, title, authors, abstract, url, year, text
                FROM read_parquet(?) WHERE arxiv_id IN (SELECT unnest(?)) ORDER BY id
            """,
                [path, ids],
            )
            keys = [c[0] for c in rows.description]
            while row := rows.fetchone():
                paper = dict(zip(keys, row, strict=True))
                item = selection.pop(paper["id"])
                if (
                    paper["title"] != item["title"]
                    or paper["url"] != "https://arxiv.org/abs/" + paper["id"]
                ):
                    raise ValueError(paper["id"])
                yield {**paper, "topic": item["topic"]}
    if selection:
        raise ValueError(f"Missing arXiv records: {len(selection)}")


def journal(meta, path):
    sections = list(xml_sections(path, meta))
    if len(sections) < 5 or len(sections[-1][1]) < 500:
        raise ValueError(f"Incomplete article {meta['id']}")
    body = "".join(
        f"## {title}\n\n{content.strip()}\n\n"
        for title, content in sections
        if content.strip()
    )
    return {
        **meta,
        "abstract": sections[0][1],
        "text": f"# {meta['title']}\n\n{meta['authors']} ({meta['year']})\n\n" + body,
    }


def journals():
    with (SCRIPTS / "corpus_pmc.jsonl").open() as stream:
        for meta in map(json.loads, stream):
            path = fetch(
                CACHE / "xml" / (meta["pmcid"] + ".xml"), meta["url"], meta["sha256"]
            )
            yield journal(meta, path)


def build(name, papers, ids, titles):
    counts = Counter()
    target = INPUTS / (name + ".jsonl.gz")
    temp = target.with_suffix(".part")
    with (
        temp.open("wb") as raw,
        gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as out,
    ):
        for row in papers:
            pid, title = row["id"], normalized(row["title"])
            if pid in ids or title in titles:
                raise ValueError(f"Duplicate {pid}")
            if len(row["text"]) <= 12000 or not re.search(
                r"(?im)^#{1,3} .*?(references|bibliography)", row["text"]
            ):
                raise ValueError(f"Incomplete article {pid}")
            ids.add(pid)
            titles.add(title)
            counts[row["topic"]] += 1
            out.write((json.dumps(row, ensure_ascii=False) + "\n").encode())
    temp.replace(target)
    print(name, counts.total(), counts, flush=True)


def existing(*names):
    ids, titles = set(), set()
    for name in names:
        with gzip.open(INPUTS / (name + ".jsonl.gz"), "rt") as stream:
            for row in map(json.loads, stream):
                ids.add(row["id"])
                titles.add(normalized(row["title"]))
    return ids, titles


if __name__ == "__main__":
    ids, titles = existing("papers", "literature")
    build("corpus-arxiv", arxiv(), ids, titles)
    build("corpus-pmc", journals(), ids, titles)
