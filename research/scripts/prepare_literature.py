"""Build the pinned Research supplement from publisher XML and author PDFs."""

import gzip
import hashlib
import json
import re
import subprocess
import unicodedata
import xml.etree.ElementTree as ET
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache/lit"
TARGET = ROOT / "assets/inputs/literature.jsonl.gz"


def download(source):
    path = CACHE / source["sha256"]
    if not path.exists():
        temp = path.with_suffix(".part")
        subprocess.run(
            ["curl", "-fsSL", "--retry", "2", "-o", str(temp), source["url"]],
            check=True,
        )
        if hashlib.sha256(temp.read_bytes()).hexdigest() != path.name:
            raise ValueError(f"Recheck changed source {source['url']}")
        temp.replace(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != path.name:
        raise ValueError(f"Bad cached source {source['id']}")
    return path


def clean(text):
    return " ".join(unicodedata.normalize("NFKC", text).split())


def pdf_sections(path, source):
    with pymupdf.open(path, filetype="pdf") as pdf:
        pages = [
            unicodedata.normalize("NFKC", pdf[i].get_text()).strip()
            for i in range(source["last_page"])
        ]
    if any(not p for p in pages):
        raise ValueError(f"Missing PDF text for {source['id']}")
    refs = source["reference_page"]
    end = source["reference_end"]
    for index, page in enumerate(pages[: refs - 1], 1):
        yield f"Page {index}", page
    before, first = re.split(
        r"(?im)^ *(?:[0-9]+ +)?(?:references|bibliography) *$",
        pages[refs - 1],
        maxsplit=1,
    )
    yield f"Page {refs}", before
    bibliography = "\n\n".join([first, *pages[refs:end]])
    # Dube et al. begin an appendix on the last bibliography page.
    refs_text, marker, appendix = bibliography.partition("TABLE A")
    yield "References", refs_text
    if marker:
        yield "Appendix", marker + appendix
    for index, page in enumerate(pages[end:], end + 1):
        yield f"Page {index}", page


def xml_sections(path, source):
    root = ET.parse(path)
    doi = root.findtext("./front/article-meta/article-id[@pub-id-type='doi']")
    if source["id"] != "doi:" + doi.lower():
        raise ValueError(doi)

    def text(node):
        return clean("".join(node.itertext()))

    def paragraphs(node):
        for child in node:
            if child.tag == "sec":
                if child.find("title") is not None:
                    yield "### " + text(child.find("title"))
                yield from paragraphs(child)
            elif child.tag == "table-wrap":
                if child.find("caption") is not None:
                    yield text(child.find("caption"))
                for row in child.iter("tr"):
                    yield "| " + " | ".join(text(cell) for cell in row) + " |"
            elif child.tag not in ("title", "ref-list", "label"):
                yield text(child)

    yield (
        "Abstract",
        "\n\n".join(paragraphs(root.find("./front/article-meta/abstract"))),
    )
    for section in root.findall("./body/sec"):
        title = section.find("title")
        body = "\n\n".join(paragraphs(section))
        if body:
            yield text(title) if title is not None else "Notes", body
    yield "References", "\n".join(text(ref) for ref in root.findall(".//ref-list/ref"))


def paper(source):
    path = download(source)
    parse = xml_sections if source["format"] == "jats" else pdf_sections
    sections = list(parse(path, source))
    if len(dict(sections)["References"]) < 100:
        raise ValueError(f"Missing references for {source['id']}")
    body = "".join(
        f"## {title}\n\n{content.strip()}\n\n"
        for title, content in sections
        if content.strip()
    )
    if len(body) < 12000 or len(sections) < 5:
        raise ValueError(f"Truncated article {source['id']}")
    return {
        **source,
        "text": f"# {source['title']}\n\n{source['authors']} ({source['year']})\n\n"
        + body,
    }


if __name__ == "__main__":
    CACHE.mkdir(parents=True, exist_ok=True)
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    sources = json.loads((ROOT / "scripts/literature_sources.json").read_text())
    papers = [paper(src) for src in sources]
    with (
        TARGET.open("wb") as target,
        gzip.GzipFile(filename="", fileobj=target, mode="wb", mtime=0) as stream,
    ):
        for row in papers:
            print(row["id"], len(row["text"]))
            stream.write((json.dumps(row, ensure_ascii=False) + "\n").encode())
