"""Natural study extensions use the existing review process and frozen inputs."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from queries.external import load_packs
from runtime.project import Project


class ExternalCommissions(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=os.getenv("OTB_TMPDIR"))
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        d = self.root/"data"
        d.mkdir()
        self.dataset = d/"observations.csv"
        self.dataset.write_text("group,y\nA,1\nB,2\n")
        self.manifest = d/"queries.jsonl"
        self.row = dict(id="survey", question="Count rows.", data="observations.csv")
        env = patch.dict(os.environ, OTB_RESEARCH_PACKS=str(self.manifest))
        env.start()
        self.addCleanup(env.stop)

    def load(self,*rows):
        self.manifest.write_text("\n".join(map(json.dumps,rows)))
        return load_packs({"A01":None})

    def test_as_data_only_no_reference_answer_injection(self):
        for bad in [
            dict(id="A01"),dict(id="all"),dict(id=""),dict(question=" "),
            dict(data="missing.csv"),dict(data=str(self.dataset)),
            dict(data="../outside.csv"),dict(full_data="other.csv"),
            dict(difficulty="custom"),dict(pilot="answer"),dict(script="x")]:
            (self.root/"outside.csv").write_text("x,z\n1,2\n")
            (self.manifest.parent/"other.csv").write_text("x,z\n1,2\n")
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.load(dict(self.row, **bad))
        with self.assertRaises(ValueError):
            self.load(self.row,self.row)

    def test_data_and_brief_are_frozen_for_active_session(self):
        cases = self.load(self.row)
        study = cases["survey"]
        self.assertEqual(study.track,"natural")
        self.assertTrue(study.live_only)
        self.assertIn("group,y",study.data_description)
        self.assertIn(self.row["question"],study.brief())
        with patch.dict("runtime.project.CASES", cases):
            project = Project("survey",None,None,key=b"k"*32,run_dir=self.root/"project")
        try:
            self.dataset.write_text("group,y\nA,42\n")
            self.assertEqual(hashlib.sha256(project.data.read_bytes()).hexdigest(),project.snapshot)
            self.assertNotEqual(project.data.read_bytes(),self.dataset.read_bytes())
        finally:
            project.close()
        self.assertTrue(self.dataset.exists())
