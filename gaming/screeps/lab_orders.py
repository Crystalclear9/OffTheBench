"""Validate and fetch the pinned Screeps runtime sources."""
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

HERE=Path(__file__).resolve().parent
DRIVER=b"exports.constants=require('./constants');exports.clearMarketIntents=()=>Promise.resolve();"


def materials(folder,download=False):
    files=json.loads((HERE/"lab-sources.json").read_bytes())
    for name,record in files.items():
        path=folder/name
        if download and not path.exists():
            with urlopen(record["url"],timeout=25) as r:
                data=r.read(1<<21)
            if hashlib.sha256(data).hexdigest()!=record["sha256"]:
                raise ValueError(f"invalid download: {name}")
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(data)
        if hashlib.sha256(path.read_bytes()).hexdigest()!=record["sha256"]:
            raise ValueError(f"invalid input: {name}")
    driver=folder/"driver.cjs"
    if download and not driver.exists():
        driver.write_bytes(DRIVER)
    if driver.read_bytes().strip()!=DRIVER:
        raise ValueError("unrecognized storage driver")
