"""Fetch pinned upstream code without installing the old gym-cooking training stack."""

import json
import subprocess
import sys

from runtime.tasks import CACHE, ROOT

COOK = CACHE / "cooking"
REV = "74570c1f1a88fabf8fb7d3ddec10aaf2274a2403"
LAB = ROOT / "runtime/screeps"
SOURCES = CACHE / "screeps"


def prepare():
    CACHE.mkdir(exist_ok=True)
    if not COOK.exists():
        subprocess.run(
            ["git", "clone", "--no-checkout", "https://github.com/rosewang2008/gym-cooking.git", COOK],
            check=True,
        )
        subprocess.run(["git", "-C", COOK, "checkout", "--detach", REV], check=True)
    if subprocess.check_output(["git", "-C", COOK, "rev-parse", "HEAD"], text=True).strip() != REV:
        raise ValueError("gym-cooking revision mismatch")
    sys.path.insert(0, str(LAB))
    import lab_orders

    refs = json.loads((LAB / "lab-sources.json").read_text())
    for path, key in [("src/utils.js", "engine"), ("constants.js", "common")]:
        url = refs[path]["url"].split("/src/" if key == "engine" else "/lib/")[0] + "/LICENSE.txt"
        SOURCES.mkdir(exist_ok=True)
        dest = SOURCES / (key + ".LICENSE.txt")
        if not dest.exists():
            subprocess.run(["curl", "-fsSL", "--retry", "2", url, "-o", dest], check=True)
    lab_orders.materials(SOURCES, download=True)


if __name__ == "__main__":
    prepare()
