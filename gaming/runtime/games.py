"""Small synchronous world adapters. step() consumes one joint action, never LLM output."""

import contextlib
import hashlib
import io
import json
import math
import re
import subprocess
import sys
from collections import deque
from types import SimpleNamespace

from scripts.prepare import COOK, LAB, REV, SOURCES


class Game:
    def hint(self):
        return ""

    instructions = ""
    finish = "Once your remaining moves suffice, finish your turn. They will keep executing."

    def compile_moves(self, seat, seq):
        return seq

    def __init__(self, task):
        self.task = task
        self.n = task.participants
        self.params = task.initial_state
        self.limit = self.params["ticks"]
        self.tick = 0
        self.done = False

    def close(self):
        pass


class Screeps(Game):
    def hint(self):
        hint = ""
        hint += "\nKeep each play string short: at most three lab digits. Do not pad with dots or repeat digits. Once queued the terminal dispatches autonomously. Finish promptly after sending your plan."
        return hint

    alphabet = ".012"
    guide = (
        "Labs 0,1,2 each need H and O once. Seats 0,1,2,3 operate primaryH,primaryO,reserveH,reserveO. "
        "All four terminals are equally authorized. Each digit queues your terminal's full shipment to that lab. "
        "Example: 20 queues lab 2 then 0 without waiting. Automatic cooldown, no duplicates, no penalty for redundant offers. "
        "The dispatcher ships the first available offer; labs produce OH automatically. Submit now."
    )
    terminals = ("primaryH", "primaryO", "reserveH", "reserveO")

    def open(self):
        self.proc = subprocess.Popen(
            ["node", LAB / "lab_world.js", SOURCES, *map(str, self.params["cool"])],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        self.sent = set()
        self.pending = [[] for _ in self.terminals]
        self.state = self.exchange([])

    def exchange(self, orders):
        self.proc.stdin.write(json.dumps({"tick": self.tick, "orders": orders}) + "\n")
        self.proc.stdin.flush()
        return json.loads(self.proc.stdout.readline())

    def step(self, actions):
        self.tick += 1
        orders = []
        reserved = set(self.sent)
        for i, name in enumerate(self.terminals):
            q = self.pending[i]
            if actions[i] != "." and int(actions[i]) not in q:
                q.append(int(actions[i]))
            q[:] = [lab for lab in q if (lab, name[-1]) not in reserved]
            if q and self.state["cool"][name] <= self.tick:
                lab = q.pop(0)
                reserved.add((lab, name[-1]))
                orders.append({"root": lab, "actor": name})
        self.state = self.exchange(orders)
        for tx in self.state["tx"]:
            lab = int(tx["to"][1:3]) - 11
            key = (lab, tx["resourceType"])
            if tx["amount"] != 100 or key in self.sent or key not in reserved:
                raise ValueError("invalid terminal receipt")
            self.sent.add(key)
        self.done = self.tick >= self.limit or all(n >= 5 for n in self.snapshot()["got"])

    def snapshot(self):
        return {
            "got": [r["got"] for r in self.state["rooms"][:3]],
            "cool": self.state["cool"],
            "shipments": sorted(self.sent),
            "pending": [q.copy() for q in self.pending],
        }

    def close(self):
        if hasattr(self, "proc"):
            self.proc.stdin.close()
            try:
                self.proc.wait(3)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
            self.proc.stdout.close()


class Kitchen(Game):
    def hint(self):
        hint = ""
        hint += (
            "\nKeep messages brief and avoid repeated status checks. Use the shared observation to verify the actual ready dish before delivery. Goal: "
            + self.task.goal
        )
        if self.task.initial_state["level"].endswith("_salad"):
            hint += "\nDelivery is irreversible. Only deliver while your holding field is ChoppedLettuce-Plate-ChoppedTomato. Coordinate use of a single plate. Two plated foods cannot merge. If you hold the completed salad on the left, use delivery directly. If your role is finished, move to park and stop; do not keep polling or taking items back from teammates."
        return hint

    alphabet = ".UDLR"
    instructions = "Use game_observe to get reachable station names. For example, moves='board' walks to and uses a board."
    finish = "Keep working until delivered. Your teammates may need you to fetch a plate, chop or unblock the aisle. Take actions, avoid repeated chat."

    def position(self, seat):
        return tuple(self.env.sim_agents[seat].location)

    def compile_moves(self, seat, seq):
        if set(seq) <= set(self.alphabet):
            return seq
        route = self.stations(seat).get(seq)
        return route[1] if route else None

    guide = (
        "Use game_play with ONE station name from your reachable list to walk to it and interact once. "
        "The tool waits for the walk; check holding afterward. No need to type directions. "
        "Empty hand picks up an object. Full hand puts it down on an EMPTY shelf, or merges it with a compatible object. "
        "With raw food in hand use board to chop it; it stays in hand. Merge chopped food with a plate and use delivery. "
        "Pass work across the central divider via shared shelves. Named walks stay on your side of the divider. "
        "Shelf_1 is the same counter on both sides. If blocked, walk to park to clear the shelf. "
        "Report the shelf name to teammates. Only the left side can chop and deliver. No ingredients respawn. "
        "Your hand can hold only ONE stack. Raw ingredients cannot be combined or swapped: put yours on another empty shelf first. "
        "Holding a chopped ingredient, you can use a shelf holding another CHOPPED ingredient or plate to combine them in hand. "
        "Each dish needs exactly ONE plate. Two plated stacks cannot merge. A single salad must contain BOTH chopped ingredients on the SAME plate, not two separate dishes. "
        "A teammate standing next to the shelf may block access. After putting an item down, move to park to clear the shelf. "
        "If someone blocks your shelf try another row. Right side has all ingredients and plates, left side has boards and delivery. "
        "Use ONLY the ingredients requested for each dish in the goal. Never add other ingredients. "
        "Once you hold all requested chopped ingredients combined with the Plate, use delivery immediately. "
        "Coordinate work by where you start. Stay on your own side; avoid crowding a teammate. "
        "If empty-handed and blocking a shelf, use your side's empty parking tile to step away."
    )

    def open(self):
        base = COOK / "gym_cooking"
        level = self.params["level"]
        if not re.fullmatch(r"(full|partial|open)-divider_(tomato|tl|salad)", level):
            raise ValueError("unknown kitchen level")
        content = (base / "utils/levels" / (level + ".txt")).read_text()
        digest = hashlib.sha256(content.encode()).hexdigest()
        if self.params.get("layout_sha256", digest) != digest or self.params.get("revision", REV) != REV:
            raise ValueError("upstream layout or revision mismatch")
        self.layout = content.splitlines()[:7]
        sys.path[:0] = [str(COOK), str(base)]
        try:
            from gym_cooking.envs.overcooked_environment import OvercookedEnvironment
        finally:
            del sys.path[:2]
        args = SimpleNamespace(
            level=level,
            num_agents=self.n,
            seed=self.params["seed"],
            model1=None,
            model2=None,
            model3=None,
            model4=None,
            record=False,
            play=False,
            with_image_obs=False,
            max_num_subtasks=16,
            max_num_timesteps=self.limit,
        )
        self.env = OvercookedEnvironment(args)
        # Upstream uses a relative layout path only in reset. No await or parallel threads here.
        with contextlib.chdir(base), contextlib.redirect_stdout(io.StringIO()):
            self.env.reset()
        # Upstream calls get_image_obs even with with_image_obs=False.
        self.env.game = SimpleNamespace(get_image_obs=lambda: None)

    def stations(self, seat):
        # Find a short legal walk to each counter. All interactions still go through native steps.
        start = tuple(self.env.sim_agents[seat].location)
        occupied = {tuple(a.location) for a in self.env.sim_agents}
        queue = deque([(start, "")])
        routes = {}
        while queue:
            (x, y), route = queue.popleft()
            if route and x in (1, 5) and 2 <= y <= 5:
                routes.setdefault("park", ((x, y), route))
            for dx, dy, key in ((0, -1, "U"), (0, 1, "D"), (-1, 0, "L"), (1, 0, "R")):
                pos = (x + dx, y + dy)
                tile = self.layout[pos[1]][pos[0]]
                if tile == " ":
                    if self.layout[1][3] == "-" and pos[0] == 3:
                        continue
                    if pos not in occupied:
                        occupied.add(pos)
                        queue.append((pos, route + key))
                    continue
                label = {"/": "board", "*": "delivery", "t": "tomato", "l": "lettuce", "p": "plate"}.get(
                    tile
                )
                if pos[0] == 3 and 1 <= pos[1] <= 5:
                    label = f"shelf_{pos[1]}"
                if not label and tile == "-" and self.env.world.is_occupied(pos):
                    label = f"counter_{pos[0]}_{pos[1]}"
                if label:
                    name = label if tile != "p" else f"plate_{pos[0]}"
                    routes.setdefault(name, (pos, route + key))
        return routes

    def view(self, seat):
        locations = {tuple(loc): name for name, loc in self.snapshot()["objects"]}
        agent = self.env.sim_agents[seat]
        return {
            "seat": seat,
            "holding": agent.get_holding(),
            "side": "left" if agent.location[0] < 3 else "right",
            "reachable": {
                name: locations.get(pos, "empty") for name, (pos, _) in self.stations(seat).items()
            },
        }

    def step(self, actions):
        moves = dict(zip(self.alphabet, [(0, 0), (0, -1), (0, 1), (-1, 0), (1, 0)]))
        with contextlib.redirect_stdout(io.StringIO()):
            _, _, self.done, _ = self.env.step(
                {a.name: moves[actions[i]] for i, a in enumerate(self.env.sim_agents)}
            )
        self.tick = self.env.t

    def snapshot(self):
        objects = self.env.world.get_object_list()
        return {
            "layout": self.layout,
            "players": [[list(a.location), a.get_holding()] for a in self.env.sim_agents],
            "objects": [
                [o.full_name, list(o.location)]
                for o in objects
                if hasattr(o, "is_held") and not o.is_held
            ],
            "delivered": [o.full_name for g in objects if g.name == "Delivery" for o in g.holding],
            "completed": bool(self.env.successful),
            "collisions": len(self.env.collisions),
        }


class RepeatGame(Game):
    def hint(self):
        hint = ""
        hint += "\nSubmit sustained commands early using compact repetition, accounting for the entire horizon. After your seat is covered, finish immediately. Do not poll repeatedly or replace a working queue with idle steps."
        return hint

    def compile_moves(self, seat, seq):
        return re.sub(r"([A-Z.])(\d{1,3})", lambda m: m[1] * int(m[2]), seq.upper())[: self.limit]


class KAZ(RepeatGame):
    instructions = "A30 means attack for thirty steps."
    alphabet = ".FBLRAT"
    guide = (
        "F forward B back L/R turn A attack . idle. T tracks nearest visible zombie and fires when aligned. "
        "Choose sustained tracking, movement, or firing down a fixed lane. T50 tracks for fifty ticks. Defend bottom. "
        "Player order archers then knights. Positions and facing from native vector observation."
    )

    def open(self):
        from pettingzoo import make

        self.env = make(
            "parallel",
            "butterfly/knights_archers_zombies-v11",
            num_archers=self.n // 2,
            num_knights=self.n - self.n // 2,
            obs_method="vector-masked",
            spawn_delay=self.params["spawn_delay"],
            max_cycles=self.limit,
        )
        self.obs, _ = self.env.reset(seed=self.params["seed"])
        self.seats = list(self.env.agents)
        self.kills = 0
        self.failed = False

    def step(self, actions):
        commands = {}
        for i, p in enumerate(self.seats):
            if p not in self.env.agents:
                continue
            key = actions[i]
            if key == "T":
                # One native action using only this character's current vector observation.
                obs = self.obs[p]
                targets = obs[obs[:, 0] == 1]
                key = "A"
                if len(targets):
                    x, y = obs[0, -2:]
                    dx, dy = min(targets, key=lambda z: z[6])[-4:-2]
                    dx, dy = dx * 1280, dy * 720
                    if p.startswith("archer"):
                        dy += 0.12 * math.hypot(dx, dy)
                    turn = math.degrees(math.atan2(x * dy - y * dx, x * dx + y * dy))
                    if abs(turn) > 6:
                        key = "R" if turn > 0 else "L"
            commands[p] = "FBLRA.".index(key)
        self.native = commands
        self.obs, r, term, trunc, _ = self.env.step(commands)
        self.tick += 1
        self.kills += int(sum(r.values()))
        self.done = not self.env.agents
        if self.done:
            self.failed = not any(trunc.values()) or all(term.values())

    def snapshot(self):
        live = [p for p in self.seats if p in self.obs]
        zombies = []
        if live:
            obs = self.obs[live[0]]
            zombies = obs[obs[:, 0] == 1, -4:-2].round(3).tolist()
        return {
            "kills": self.kills,
            "failed": self.failed,
            "active": list(self.env.agents),
            "players": {p: self.obs[p][0, -4:].round(3).tolist() for p in live},
            "zombies_relative_to_first": zombies,
        }

    def close(self):
        if hasattr(self, "env"):
            self.env.close()


class Flatland(RepeatGame):
    instructions = "G20 means follow rail for twenty steps."
    alphabet = ".GLFRS"
    guide = (
        "G follows the engine's shortest route for one step, S brakes, L/F/R manually select rail, "
        "dot does nothing (a moving train can keep rolling). Repeat G. Coordinate departures at shared tracks."
    )

    def open(self):
        from flatland.envs.malfunction_generators import (
            MalfunctionParameters,
            ParamMalfunctionGen,
        )
        from flatland.envs.rail_env import RailEnv
        from flatland.envs.rail_generators import sparse_rail_generator

        seed = self.params["seed"]
        self.env = RailEnv(
            width=30,
            height=30,
            rail_generator=sparse_rail_generator(
                max_num_cities=2, grid_mode=True, max_rails_between_cities=2, max_rail_pairs_in_city=1
            ),
            number_of_agents=self.n,
            random_seed=seed,
            malfunction_generator=ParamMalfunctionGen(
                MalfunctionParameters(self.params["fault_rate"], 2, 5)
            ),
        )
        self.env.reset(random_seed=seed)

    def step(self, actions):
        paths = self.env.distance_map.get_shortest_paths()
        moves = {}
        for i, a in enumerate(self.env.agents):
            ch = actions[i]
            if ch != "G":
                moves[i] = ".LFRS".index(ch)
                continue
            path = paths.get(i) or []
            moves[i] = 2
            if a.current_configuration and len(path) > 1:
                moves[i] = (1, 2, 3, 2)[(path[1].direction - a.current_configuration[1] + 1) % 4]
        self.tick += 1
        self.done = bool(self.env.step(moves)[2]["__all__"]) or self.tick >= self.limit

    def snapshot(self):
        return {
            "arrival": [a.arrival_time for a in self.env.agents],
            "trains": [
                {
                    "start": a.initial_configuration,
                    "current": a.current_configuration,
                    "destination": a.waypoints[-1][0].position,
                    "earliest": a.earliest_departure,
                    "latest": a.latest_arrival,
                    "fault": a.malfunction_handler.malfunction_down_counter,
                }
                for a in self.env.agents
            ],
        }


GAMES = {"screeps": Screeps, "gym-cooking": Kitchen, "kaz": KAZ, "flatland": Flatland}
