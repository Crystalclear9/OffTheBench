"""Pure input validation shared by the controller and the isolated game worker."""
from hashlib import sha256
import json
import math
import re


def integer(value, lo, hi):
    return type(value) is int and lo <= value <= hi


def valid_target(game, initial, check, n):
    if not isinstance(check, dict):
        return False
    if game == "screeps":
        cool = initial.get("cool")
        return (n == 4 and isinstance(cool, list) and len(cool) == 2
                and all(type(x) is int and x >= 0 for x in cool)
                and integer(check.get("orders"), 1, 3))
    if game == "flatland":
        rate = initial.get("fault_rate")
        return (type(rate) in (float, int) and 0 <= rate <= 1
                and integer(check.get("trains"), 1, n))
    if game == "kaz":
        return (integer(initial.get("spawn_delay"), 1, 10000)
                and type(check.get("kills")) is int and check["kills"] >= 0)
    if game == "gym-cooking":
        level = initial.get("level")
        dishes = check.get("dishes", [check.get("dish")])
        return (n <= 4 and isinstance(level, str)
                and re.fullmatch(r"(full|partial|open)-divider_(tomato|tl|salad)", level)
                and isinstance(dishes, list) and dishes and all(isinstance(d, str) and d.strip() for d in dishes))
    return False


def read_pack(path, expected=None):
    raw = path.read_bytes()
    digest = sha256(raw).hexdigest()
    if expected is not None and digest != expected:
        raise ValueError("gaming dataset changed")
    rows = {}
    for line in raw.decode("utf8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if not isinstance(r, dict):
            raise ValueError("game row must be an object")
        key, n, initial, goal = (r.get(f) for f in ("id", "players", "initial", "goal"))
        if (not isinstance(key, str) or not re.fullmatch("[a-zA-Z0-9_-]+", key)
                or key in rows or not integer(n, 2, 32) or not isinstance(initial, dict)
                or not isinstance(goal, str) or not goal.strip()):
            raise ValueError(f"invalid or duplicate game case {key}")
        timeout = r.get("timeout", 180)
        if (not integer(initial.get("ticks"), 1, 10000) or type(timeout) not in (int, float)
                or not 0 < timeout <= 3600 or not math.isfinite(timeout)):
            raise ValueError(f"bad time budget: {key}")
        owners = initial.get("owners")
        if owners is not None and (
                not isinstance(owners, list) or len(owners) != n
                or any(not isinstance(p, str) or p not in {f"P{i}" for i in range(n)} for p in owners)):
            raise ValueError(f"invalid initial controllers: {key}")
        if not valid_target(r.get("game"), initial, r.get("check"), n):
            raise ValueError(f"invalid game environment or acceptance target: {key}")
        rows[key] = r
    if not rows:
        raise ValueError("empty game pack")
    return digest, rows
