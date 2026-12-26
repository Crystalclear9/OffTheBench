"""Build compact portable inputs on a connected machine. No network at run time."""

import gzip
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

import duckdb
from bs4 import BeautifulSoup
from markdownify import markdownify

cache = Path(".cache")
out = Path("assets/inputs")
sources = json.loads(Path("scripts/sources.json").read_text())


def download():
    cache.mkdir(exist_ok=True)
    for name, (url, digest) in sources.items():
        path = cache / name
        if not path.exists():
            mirror = os.getenv("HF_ENDPOINT", "https://huggingface.co")
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    url.replace("https://huggingface.co", mirror),
                    "-o",
                    str(path),
                ],
                check=True,
            )
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Source snapshot changed: {name}")


def sample():
    # The upstream split was random. Recover state/year panels before subsampling.
    duckdb.sql("""
      copy (
        with ranked as (
          select STATE, YEAR, AGEP, COW, SCHL, MAR, OCCP, POBP, RELP, WKHP, SEX,
                 RAC1P, PINCP as Y, row_number() over (
                   partition by STATE, YEAR order by md5('otb-v0-' || __index_level_0__)
                 ) as draw
          from '.cache/t*.parquet'
          where YEAR between 2015 and 2019
          and STATE in ('CA','TX','NY','FL','IL','GA','WA','MA','OH','NC')
        )
        select * from ranked where draw <= 3000 order by STATE, YEAR, draw
      ) to 'assets/inputs/acs.parquet' (format parquet, compression zstd)
    """)


def folktables_paper():
    article = BeautifulSoup(
        (cache / "2108.04884.html").read_text(), "html.parser"
    ).article
    for math in article.find_all("math"):
        math.replace_with("$" + math["alttext"] + "$")
    return dict(
        id="2108.04884",
        title=article.h1.get_text(strip=True),
        authors="Frances Ding, Moritz Hardt, John Miller, Ludwig Schmidt",
        abstract=article.select_one(".ltx_abstract").get_text(" ", strip=True),
        url="https://arxiv.org/abs/2108.04884",
        year=2021,
        text=markdownify(str(article), heading_style="ATX", strip=["img"]),
    )


def literature():
    # Domain coverage, not a reading list. Rank on metadata before loading bodies.
    fields = [
        r"fairness|demographic parity|equalized odds|algorithmic bias|disparit",
        r"covariate shift|distribution(al)? shift|domain adaptation|generalization under|out.of.distribution|transfer learning",
        r"calibration|importance weight|reweight|propensity score|sample selection|sampling bias",
        r"causal inference|heterogeneous treatment|confound|missing data|measurement error",
        r"tabular data|random forests?|boosting|logistic regression|neural networks|subgroup|robustness",
    ]
    db = duckdb.connect()
    db.sql("""create view papers as select arxiv_id as id, title, authors, abstract, url, year, text
              from read_parquet(['.cache/cs-*.parquet','.cache/stat-*.parquet'])
              where word_count between 2400 and 30000 and length(text)>12000
              and len(regexp_extract_all(text,'(?m)^## ')) >= 4
              and regexp_matches(text,'(?mi)^#{1,3} .*?(references|bibliography)')""")
    pool = []
    for pid, title, abstract in db.sql(
        "select id,title,abstract from papers"
    ).fetchall():
        for i, field in enumerate(fields):
            score = 5 * bool(re.search(field, title, re.IGNORECASE)) + len(
                re.findall(field, abstract, re.IGNORECASE)
            )
            if score:
                pool.append((i, -score, pid, title.casefold()))
    selected = set()
    titles = set()
    counts = [0] * len(fields)
    for i, _score, pid, title in sorted(pool):
        if counts[i] < 200 and title not in titles and pid not in selected:
            counts[i] += 1
            selected.add(pid)
            titles.add(title)
            if len(selected) == 999:
                break
    if len(selected) != 999:
        raise ValueError(counts)
    print("domain counts", counts)
    rows = db.execute(
        "select * from papers where id in (select unnest(?)) order by id",
        [sorted(selected)],
    )
    keys = [column[0] for column in rows.description]
    with gzip.GzipFile(out / "papers.jsonl.gz", "wb", mtime=0) as stream:

        def emit(paper):
            stream.write((json.dumps(paper, ensure_ascii=False) + "\n").encode())

        emit(folktables_paper())
        while row := rows.fetchone():
            emit(dict(zip(keys, row, strict=True)))


if __name__ == "__main__":
    out.mkdir(parents=True, exist_ok=True)
    download()
    sample()
    literature()
