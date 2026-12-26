"""Fetch the Click base and two CooperBench changes; never fetch a model."""
import argparse
import hashlib
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen

from .release import BASE, HASHES, source

COOPER = "63b9d44d9f39a02fccf5bf0052db48a917a011fd"


def address(name):
    if name == "base.tgz":
        return f"https://codeload.github.com/pallets/click/tar.gz/{BASE}"
    feature, filename = name.split("-", 1)
    return (f"https://raw.githubusercontent.com/CooperBench/CooperBench/{COOPER}"
            f"/dataset/pallets_click_task/task2800/feature{feature}/{filename}")


def prepare(folder, offline=False):
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        for name, expected in HASHES.items():
            path = folder / name
            if not path.exists() and not offline:
                partial = Path(tmp) / name
                with urlopen(address(name), timeout=45) as response, partial.open("xb") as output:
                    shutil.copyfileobj(response, output)
                if hashlib.sha256(partial.read_bytes()).hexdigest() != expected:
                    raise ValueError(f"upstream hash mismatch: {name}")
                partial.replace(path)
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError(f"missing or incorrect input: {path}")
            print(f"OK  {name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="verify an existing input directory")
    prepare(source(), parser.parse_args().offline)
