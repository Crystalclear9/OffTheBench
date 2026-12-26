"""Immutable SQLite text store and shared, memory-mapped latent semantic index."""

import gzip
import json
import re
import sqlite3
import tempfile
import threading
from pathlib import Path

import numpy as np

from . import ASSETS, ROOT


def paper_citation(paper_id):
    if paper_id.startswith(("doi:", "repec:")):
        return f"[{paper_id}]"
    return f"[arxiv:{paper_id}]"


def library_params(action, params):
    """Normalize tool arguments before lookup and credit the same indexed paper."""
    if action == "read" and "next" in params:
        cursor = params["next"]
        if not isinstance(cursor, dict) or not {"paper_id", "offset"} <= cursor.keys():
            raise ValueError("Pass the next object from read, including paper_id and offset")
        if cursor.keys() - {"paper_id", "section", "part", "offset"}:
            raise ValueError("Unknown read cursor field")
        cursor = library_params(action, cursor)
        rest = {k: v for k, v in params.items() if k != "next"}
        if "paper_id" in rest:
            rest = library_params(action, rest)
        if any(cursor.get(k) != v for k, v in rest.items()):
            raise ValueError("Conflicting read parameters. Pass only the returned next object.")
        return cursor
    pid = params.get("paper_id")
    if action == "read" and (not isinstance(pid, str) or not pid.strip()):
        raise ValueError("Pass paper_id or the next object from a previous read")
    if not isinstance(pid, str):
        return params
    pid = pid.strip()
    if pid.startswith("[") and pid.endswith("]"):
        pid = pid[1:-1].removeprefix("@")
    # Only spelling changes. Do not drop version suffixes or look up a similar paper.
    if pid.lower().startswith("arxiv:"):
        pid = pid[6:]
    elif re.match(r"^10\.[0-9]{4,9}/", pid):
        pid = "doi:" + pid
    elif pid.lower().startswith(("doi:", "repec:")):
        prefix, rest = pid.split(":", 1)
        pid = prefix.lower() + ":" + rest
    return {**params, "paper_id": pid}


# Translate domain terms, never a commission number or a target paper ID.
TERMS = {
    "最低工资": "minimum wage",
    "餐饮": "restaurant",
    "就业": "employment",
    "调薪": "minimum wage",
    "州界": "state borders",
    "邻县": "contiguous counties",
    "平行趋势": "parallel trends",
    "双重差分": "difference in differences",
    "事件研究": "event studies",
    "溢出": "spillovers",
    "空间": "spatial",
    "野火": "wildfire",
    "山火": "wildfire",
    "烟雾": "smoke",
    "卫星": "satellite",
    "空气污染": "air pollution",
    "颗粒物": "particulate matter",
    "监测": "monitoring",
    "传感器": "sensor",
    "高温": "heat",
    "校准": "calibration",
    "分布漂移": "distribution shift",
    "公平性": "fairness",
    "重加权": "reweighting",
}


def articles():
    for name in (
        "papers.jsonl.gz",
        "literature.jsonl.gz",
        "corpus-arxiv.jsonl.gz",
        "corpus-pmc.jsonl.gz",
    ):
        with gzip.open(ASSETS / "inputs" / name, "rt") as stream:
            yield from map(json.loads, stream)


def build_library(output: Path):
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import normalize

    output.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(output / "papers.sqlite")
    db.executescript("""
        PRAGMA journal_mode=MEMORY;
        PRAGMA temp_store=MEMORY;
        CREATE TABLE paper(id TEXT PRIMARY KEY, meta TEXT);
        CREATE VIRTUAL TABLE sections USING fts5(id UNINDEXED, title, heading, body,
            tokenize='porter unicode61', detail=column);
    """)
    documents = []
    for paper in articles():
        text = paper.pop("text")
        db.execute("INSERT INTO paper VALUES (?,?)", (paper["id"], json.dumps(paper)))
        for section in re.split(r"(?m)(?=^## )", text):
            if not section.strip():
                continue
            heading = section.split("\n", 1)[0].lstrip("# ")
            db.execute(
                "INSERT INTO sections VALUES (?,?,?,?)",
                (paper["id"], paper["title"], heading, section),
            )
            documents.append(paper["title"] + " " + section)
    db.execute("INSERT INTO sections(sections) VALUES ('optimize')")
    db.commit()
    db.close()

    # Ties at the 16,000-term cutoff can select different words across platforms.
    vocabulary = json.loads((ROOT / "scripts/library_terms.json").read_text())
    vectorizer = TfidfVectorizer(
        stop_words="english", vocabulary=vocabulary, sublinear_tf=True, dtype=np.float32
    )
    vectors = vectorizer.fit_transform(documents)
    svd = TruncatedSVD(n_components=96, random_state=42)
    sections = normalize(svd.fit_transform(vectors))
    terms = svd.components_.T * vectorizer.idf_[:, None]
    if not np.isfinite(sections).all() or not np.isfinite(terms).all():
        raise ValueError("Non-finite values in the literature index")
    np.save(output / "sections.npy", sections)
    np.save(output / "terms.npy", terms)
    (output / "terms.json").write_text(
        json.dumps(vectorizer.get_feature_names_out().tolist())
    )
    print(f"Indexed {len(documents)} sections")


class Library:
    def __init__(self, path=ASSETS / "library"):
        self.path = path
        self.connections = threading.local()
        self.words = {
            w: i for i, w in enumerate(json.loads((path / "terms.json").read_text()))
        }
        self.terms = np.load(path / "terms.npy", mmap_mode="r")
        self.sections = np.load(path / "sections.npy", mmap_mode="r")
        # SQLite row ids index vectors. The public section number is local to a paper.
        self.paper_rows = {}
        for pid, row in self.db.execute("SELECT id,rowid FROM sections ORDER BY rowid"):
            self.paper_rows.setdefault(pid, []).append(row)

    @property
    def db(self):
        # Immutable index, one SQLite connection per worker thread.
        if not hasattr(self.connections, "db"):
            self.connections.db = sqlite3.connect(
                f"file:{self.path}/papers.sqlite?mode=ro&immutable=1", uri=True
            )
            self.connections.db.execute("PRAGMA mmap_size=536870912")
        return self.connections.db

    def info(self, paper_id):
        row = self.db.execute(
            "SELECT meta FROM paper WHERE id=?", (paper_id,)
        ).fetchone()
        if row is None:
            raise KeyError(paper_id)
        return {**json.loads(row[0]), "citation": paper_citation(paper_id)}

    def search(self, query, k=6, paper_id=None):
        """Fuse section rankings, then keep the best hit per paper for global search."""
        if type(k) is not int or k < 1:
            raise ValueError("Use a positive integer for k")
        if paper_id is not None and paper_id not in self.paper_rows:
            raise ValueError(f"Unknown paper {paper_id}. Choose an ID from search.")
        for term, english in TERMS.items():
            query = query.replace(term, " " + english + " ")
        tokens = re.findall(r"\w+", query.lower())
        if not tokens:
            return []
        condition = " AND id=?" if paper_id else ""
        params = [" OR ".join(f'"{w}"' for w in tokens)]
        if paper_id:
            params.append(paper_id)
        hits = self.db.execute(
            "SELECT rowid FROM sections WHERE sections MATCH ?"
            + condition
            + " ORDER BY bm25(sections,0,6,3,1) LIMIT 150",
            params,
        )
        scores = {r: 1 / (40 + i) for i, (r,) in enumerate(hits)}
        indices = [self.words[w] for w in tokens if w in self.words]
        if indices:
            rows = self.paper_rows[paper_id] if paper_id else None
            vectors = self.sections[np.asarray(rows) - 1] if rows else self.sections
            sims = np.einsum("ij,j->i", vectors, self.terms[indices].sum(axis=0))
            for i, pos in enumerate(np.argsort(-sims, kind="stable")[:150]):
                r = rows[pos] if rows else int(pos) + 1
                scores[r] = scores.get(r, 0) + 1 / (40 + i)
        seen, results = set(), []
        for row in sorted(scores, key=scores.get, reverse=True):
            pid, title, heading = self.db.execute(
                "SELECT id,title,heading FROM sections WHERE rowid=?", (row,)
            ).fetchone()
            if (paper_id and pid != paper_id) or (not paper_id and pid in seen):
                continue
            seen.add(pid)
            # Ask FTS for context only on the final hits. A vector-only match
            # can have no lexical overlap, so show the start of that section.
            match = self.db.execute(
                "SELECT snippet(sections,3,'','','…',32) FROM sections WHERE rowid=? AND sections MATCH ?",
                (row, params[0]),
            ).fetchone()
            if not match:
                match = self.db.execute("SELECT substr(body,1,240) FROM sections WHERE rowid=?", (row,)).fetchone()
            results.append(
                dict(
                    id=pid,
                    snippet=" ".join(match[0].split())[:240],
                    title=title,
                    section=self.paper_rows[pid].index(row) + 1,
                    heading=heading,
                    citation=paper_citation(pid),
                )
            )
            if len(results) == k:
                break
        return results

    def contents(self, paper_id):
        rows = self.paper_rows.get(paper_id)
        if not rows:
            return {}
        # The builder inserts each paper's sections consecutively. FTS5 does
        # not index the paper ID, so use the row range for whole-paper reads.
        headings = self.db.execute(
            "SELECT heading FROM sections WHERE rowid BETWEEN ? AND ? ORDER BY rowid",
            (rows[0], rows[-1]),
        )
        return dict(enumerate((title for (title,) in headings), 1))

    def page(self, paper_id, section=None, part="text", offset=0):
        """Return a contiguous excerpt and the exact arguments for the next read."""
        text = self.read(paper_id, section, part)
        if part == "tables":
            text = "\n".join(text)
        if type(offset) is not int or offset < 0 or (offset and offset >= len(text)):
            raise ValueError(f"Choose an offset within the {len(text)} characters.")
        # Stay within the native tool result window, including line-heavy tables.
        chunk = text[offset : offset + 12000]
        if chunk.count("\n") > 1000:
            chunk = "".join(chunk.splitlines(keepends=True)[:1000])
        end = offset + len(chunk)
        page = dict(text=chunk)
        if end < len(text):
            page["next"] = dict(paper_id=paper_id, part=part, offset=end)
            if section is not None:
                page["next"]["section"] = section
        return page

    def read(self, paper_id, section=None, part="text"):
        rows = self.paper_rows.get(paper_id)
        if not rows:
            raise ValueError(f"Unknown paper {paper_id}. Choose an ID from search.")
        if part not in ("text", "references", "tables"):
            raise ValueError("Choose text, references or tables")
        if section is None:
            bodies = self.db.execute(
                "SELECT body FROM sections WHERE rowid BETWEEN ? AND ? ORDER BY rowid",
                (rows[0], rows[-1]),
            )
            text = "".join(body for (body,) in bodies)
        else:
            if type(section) is not int or not 1 <= section <= len(rows):
                raise ValueError(
                    f"Choose a section of {paper_id} from 1 to {len(rows)} using contents."
                )
            (text,) = self.db.execute(
                "SELECT body FROM sections WHERE rowid=?", (rows[section - 1],)
            ).fetchone()
        if part == "references":
            # Converted manuscripts may repeat the heading or include it in a TOC.
            for match in re.finditer(
                r"(?im)^(#{1,3}) (?:.*?\b(?:references|bibliography)\b.*|reference)[ \t]*$",
                text,
            ):
                refs = re.split(
                    rf"(?m)^#{{1,{len(match[1])}}} (?=\S)",
                    text[match.end() :],
                    maxsplit=1,
                )[0]
                if refs.strip():
                    return refs
            return ""
        if part == "tables":
            return re.findall(
                r"(?m)(?:^\|.*\n)+|(?s:<table.*?</table>|\\begin\{tabular\}.*?\\end\{tabular\})",
                text,
            )
        return text


if __name__ == "__main__":
    destination = ASSETS / "library"
    if destination.is_symlink():
        raise ValueError(
            "Build the index in a project with a local assets/library directory"
        )
    destination.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ASSETS) as staging:
        build_library(Path(staging))
        for file in Path(staging).iterdir():
            file.replace(destination / file.name)
