"""Check offline retrieval, stable identifiers and the panel pilot's actual readings."""

import json
import re
import unicodedata
import unittest
from collections import Counter

import numpy as np

from otb import ROOT
from otb.assessment import cited_papers
from otb.library import Library, articles
from scenarios.research.panels.briefs import QUESTIONS
from scenarios.research.panels.reference import readings


class SharedLiterature(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.library = Library()
        cls.sources = json.loads((ROOT / "scripts/literature_sources.json").read_text())

    def test_index_integrity(self):
        lib = self.library
        self.assertEqual(len(lib.paper_rows), 6000)
        vocabulary = json.loads((ROOT / "scripts/library_terms.json").read_text())
        self.assertEqual(len(vocabulary), 16000)
        self.assertEqual(lib.words, {word: i for i, word in enumerate(vocabulary)})
        self.assertEqual(
            lib.sections.shape, (sum(map(len, lib.paper_rows.values())), 96)
        )
        for vectors in (lib.sections, lib.terms):
            self.assertTrue(np.isfinite(vectors).all())
        titles = set()
        groups = Counter()
        for row in articles():
            self.assertEqual(lib.info(row["id"])["title"], row["title"])
            self.assertEqual(lib.read(row["id"]).strip(), row["text"].strip())
            key = re.sub(
                r"[\W_]", "", unicodedata.normalize("NFKC", row["title"]).casefold()
            )
            self.assertNotIn(key, titles)
            titles.add(key)
            groups[row["topic"][0] if "topic" in row else "prior"] += 1
            self.assertTrue(lib.read(row["id"], part="references").strip(), row["id"])
            self.assertEqual(cited_papers(lib.info(row["id"])["citation"]), {row["id"]})
        self.assertEqual(
            groups, {"prior": 1017, "A": 1048, "B": 1453, "C": 1322, "M": 1160}
        )

    def test_chinese_and_english_search(self):
        for q, pid in [
            ("最低工资 州界", "doi:10.1162/rest_a_00039"),
            ("minimum wage employment", "repec:cep:cepdps:dp1531"),
            ("空间溢出", "2105.03737"),
            ("野火烟雾 卫星", "doi:10.3390/ijerph17218164"),
            ("HMS smoke satellite", "doi:10.3390/ijerph17218164"),
            ("Folktables retiring adult", "2108.04884"),
            (
                "importance weighting correction covariate shift adaptation",
                "2303.04020",
            ),
        ]:
            with self.subTest(query=q):
                hits = self.library.search(q)
                self.assertIn(pid, [h["id"] for h in hits])
                self.assertTrue(all(0 < len(h["snippet"]) <= 240 for h in hits))
                self.assertEqual(len(hits), len({h["id"] for h in hits}))

    def test_supplement_full_text_and_citations(self):
        for src in self.sources:
            pid = src["id"]
            info = self.library.info(pid)
            self.assertEqual({k: info[k] for k in src}, src)
            self.assertEqual(cited_papers(info["citation"]), {pid})
            self.assertGreater(
                len(self.library.read(pid, part="references")), 1200, pid
            )
            page = self.library.page(pid)
            chunks = [page["text"]]
            while "next" in page:
                page = self.library.page(**page["next"])
                chunks.append(page["text"])
            self.assertGreater(len(chunks), 1)
            self.assertEqual("".join(chunks), self.library.read(pid))

    def test_reference_uses_substantive_sections(self):
        for case in QUESTIONS:
            for pid, section, _ in readings(case):
                self.assertGreater(section, 1)
                self.assertGreater(len(self.library.read(pid, section)), 1000)
