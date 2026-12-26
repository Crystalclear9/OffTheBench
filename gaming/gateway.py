"""Local streaming gateway. Fixture responses never contact an inference service."""

import asyncio
import hashlib
import json
import os
import time
from pathlib import Path

from aiohttp import ClientSession, web

FREE = "deepseek-v4.1-flash-free"
FREE_URL = "https://opencode.ai/inference/openai/v1/chat/completions"
FIXTURE = "fixture"
PAID = "deepseek-flash"
DEEPSEEK = "https://api.deepseek.com/v1"


def deepseek_key():
    if os.environ.get("DEEPSEEK_API_KEY"):
        return os.environ["DEEPSEEK_API_KEY"]
    raise RuntimeError("Set DEEPSEEK_API_KEY explicitly to use paid mode")


def confirm_version(models):
    entry = next((m for m in models if m["id"] == PAID), {})
    badge = entry.get("client_metadata", {}).get("deepseek-harness", {}).get("badge", {}).get("text")
    if entry.get("name") != "DeepSeek-V4.1-Flash" or badge != "1214":
        raise RuntimeError("Cannot confirm DeepSeek V4.1 Flash 1214. No fallback.")
    return {"model": PAID, "name": entry["name"], "badge": badge}


# Scripted controls for the adapter and the transport only. Never used in free mode.
CONTROLS = {
    "lab-3": ["012"] * 4,
    "delayed": ["012"] * 4,
    "four-defenders": ["A" * 160] * 4,
    "eight-defenders": ["A" * 200] * 8,
    "divider": ["....RLLRDDRLL", "RULL", "RDRUULL"],
    "salad": ["....RLLRRDRLLRURDDDRULL", "RULL", "UURURDLL", "DRRRDLLLURL"],
    "rail-3": ["G" * 64] * 3,
    "rail-fault": ["G" * 64] * 3,
}


def fixture_reply(task, player, request):
    """Serve deterministic tool calls through the real OpenCode streaming parser."""
    names = [m.get("name") for m in request["messages"] if m["role"] == "tool"]
    i = int(player[1:])
    turns = [
        ("observe", {}),
        ("tell", {"to": f"P{(i + 1) % task.participants}", "message": f"Fixture: {player} ready"}),
        ("play", {"seat": i, "moves": CONTROLS[task.source_id][i]}),
    ]
    if task.source_id == "delayed":
        if i == 0:
            turns[-1] = ("offer", {"to": "P1", "seat": 0})
        elif i == 1:
            turns.extend([("accept", {"seat": 0}), ("play", {"seat": 0, "moves": "012"})])
    idx = len(names)
    if idx < len(turns):
        name, args = turns[idx]
        delta = {
            "role": "assistant",
            "tool_calls": [
                {
                    "index": 0,
                    "id": f"call_{player}_{idx}",
                    "type": "function",
                    "function": {"name": "game_" + name, "arguments": json.dumps(args)},
                }
            ],
        }
    else:
        delta = {"role": "assistant", "content": "Offline control submitted."}
    frames = []
    for payload, finish in [(delta, None), ({}, "tool_calls" if idx < len(turns) else "stop")]:
        chunk = {
            "id": f"offline-{player}-{idx}",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": FIXTURE,
            "choices": [{"index": 0, "delta": payload, "finish_reason": finish}],
        }
        frames.append("data: " + json.dumps(chunk) + "\n\n")
    return ("".join(frames) + "data: [DONE]\n\n").encode()


class Gateway:
    def __init__(self, episode):
        self.ep = episode
        self.requests = 0
        self.quota = False

    async def start(self):
        app = web.Application()
        app.router.add_post("/{token}/v1/chat/completions", self.handle)
        app.router.add_post("/{token}/v1/responses", self.handle)
        self.runner = web.AppRunner(app, access_log=None, shutdown_timeout=3)
        await self.runner.setup()
        await web.TCPSite(self.runner, "127.0.0.1", 0).start()
        self.port = self.runner.addresses[0][1]
        self.client = ClientSession()
        if self.ep.mode == "paid":
            self.auth = {"Authorization": "Bearer " + deepseek_key()}
            async with self.client.get(
                DEEPSEEK + "/models", headers=self.auth, allow_redirects=False
            ) as r:
                r.raise_for_status()
                self.ep.emit("inference.version", **confirm_version((await r.json())["data"]))

    async def close(self):
        await self.runner.cleanup()
        await self.client.close()

    async def handle(self, req):
        p = self.ep.tokens.get(req.match_info["token"])
        if not p:
            raise web.HTTPForbidden()
        data = await req.json()
        responses = req.path.endswith("/responses")
        if responses != (self.ep.harness == "codex"):
            raise web.HTTPBadRequest(text="invalid API for harness")
        expected = {"fixture": FIXTURE, "paid": PAID, "free": FREE}[self.ep.mode]
        if data.get("model") != expected or not data.get("stream"):
            raise web.HTTPBadRequest(text="unexpected model or non-streaming request")
        self.requests += 1
        if expected == PAID:
            if responses:
                data["store"] = False
                data["reasoning"] = {"effort": "none"}
                data["max_output_tokens"] = 1024
                data["tools"] = [
                    t for t in data.get("tools", []) if t.get("name", "").startswith("mcp__game")
                ]
            else:
                data["thinking"] = {"type": "disabled"}
                data["max_tokens"] = 1024
                if self.ep.harness == "copilot":
                    data.pop("reasoning_effort", None)
                    data["tools"] = [
                        t
                        for t in data.get("tools", [])
                        if t.get("function", {}).get("name", "").startswith("game-")
                    ]
            if self.ep.harness != "opencode" and not data.get("tools"):
                self.ep.emit("inference.no_game_tools", player=p)
            if self.requests > 32 * self.ep.task.participants:
                self.ep.error = "request budget exhausted"
                self.ep.stop.set()
                raise web.HTTPTooManyRequests()
        raw = json.dumps(data, sort_keys=True).encode()
        rid = self.ep.emit(
            "inference.request",
            player=p,
            model=expected,
            protocol="responses" if responses else "chat.completions",
            reasoning="none" if expected == PAID else None,
            size=len(raw),
            sha256=hashlib.sha256(raw).hexdigest(),
        )
        start = time.monotonic()
        status = 500
        total = 0
        try:
            if expected == FIXTURE:
                if self.requests > 10 * self.ep.task.participants:
                    raise web.HTTPBadRequest(text="fixture request guard")
                body = fixture_reply(self.ep.task, p, data)
                if b"game_accept" in body:
                    # Synchronize this single synthetic handover test, never a live team.
                    async with asyncio.timeout(8):
                        while self.ep.offers.get(0) != p:
                            await asyncio.sleep(0.02)
                # Only synthetic test prompts are retained for fixed-work replay.
                with (self.ep.out / "requests.jsonl").open("a", encoding="utf8") as f:
                    f.write(
                        json.dumps(
                            {
                                "player": p,
                                "request_id": rid,
                                "request": data,
                                "response_sha256": hashlib.sha256(body).hexdigest(),
                            }
                        )
                        + "\n"
                    )
                status = 200
                total = len(body)
                return web.Response(body=body, content_type="text/event-stream")
            if self.quota:
                raise web.HTTPTooManyRequests()
            # Preserve built-in client authentication. Credentials never enter the trace.
            headers = {
                k: v
                for k, v in req.headers.items()
                if k.lower() in ("authorization", "user-agent", "accept") or k.lower().startswith("x-")
            }
            url = FREE_URL
            if expected == PAID:
                headers = self.auth
                url = DEEPSEEK + ("/responses" if responses else "/chat/completions")
            async with self.client.post(url, json=data, headers=headers, allow_redirects=False) as src:
                status = src.status
                if status != 200:
                    self.quota = status == 429
                    self.ep.error = f"{expected} HTTP {status}"
                    self.ep.stop.set()
                    body = await src.read()
                    self.ep.emit("inference.rejected", status=status, request_id=rid)
                    return web.Response(status=status, body=body, content_type="application/json")
                sink = web.StreamResponse(status=status, headers={"Content-Type": "text/event-stream"})
                try:
                    await sink.prepare(req)
                except ConnectionError:
                    self.ep.emit("inference.cancelled", request_id=rid)
                    return sink
                confirmed = False
                async for chunk in src.content:
                    if expected == PAID and not confirmed and chunk.startswith(b"data: {"):
                        meta = json.loads(chunk[6:])
                        if responses:
                            meta = meta.get("response", {})
                        if meta.get("model") != PAID:
                            self.ep.error = "Unexpected response model"
                            self.ep.stop.set()
                            raise ValueError(self.ep.error)
                        self.ep.emit(
                            "inference.provider",
                            request_id=rid,
                            model=meta["model"],
                            fingerprint=meta.get("system_fingerprint"),
                            provider_id=meta.get("id"),
                        )
                        confirmed = True
                    if not total:
                        self.ep.emit(
                            "inference.first_chunk", request_id=rid, elapsed=time.monotonic() - start
                        )
                    total += len(chunk)
                    try:
                        await sink.write(chunk)
                    except ConnectionError:
                        self.ep.emit("inference.cancelled", request_id=rid)
                        return sink
                try:
                    await sink.write_eof()
                except ConnectionError:
                    self.ep.emit("inference.cancelled", request_id=rid)
                    # The downstream CLI closed its stream before the HTTP trailer.
                    sink.force_close()
                    return web.Response(status=204)
                return sink
        finally:
            self.ep.emit(
                "inference.end",
                request_id=rid,
                status=status,
                bytes=total,
                elapsed=time.monotonic() - start,
            )


async def replay(folder, task, events):
    """Replay captured fixture HTTP payloads at recorded offsets against a loopback endpoint."""
    calls = [
        json.loads(line) for line in (folder / "requests.jsonl").read_text(encoding="utf8").splitlines()
    ]
    index = {e["event_id"]: e for e in events if e["type"] == "inference.request"}
    if not calls or set(index) != {c["request_id"] for c in calls} or len(index) != len(calls):
        raise ValueError("incomplete request trace")

    async def answer(r):
        return web.Response(body=fixture_reply(task, r.match_info["p"], await r.json()))

    app = web.Application()
    app.router.add_post("/{p}", answer)
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", 0).start()
    base = min(e["time"] for e in index.values())
    start = time.monotonic()
    try:
        async with ClientSession() as client:

            async def send(c):
                e = index[c["request_id"]]
                if (
                    e["player"] != c["player"]
                    or hashlib.sha256(json.dumps(c["request"], sort_keys=True).encode()).hexdigest()
                    != e["sha256"]
                ):
                    raise ValueError("request mismatch")
                await asyncio.sleep(max(0, e["time"] - base - (time.monotonic() - start)))
                async with client.post(
                    f"http://127.0.0.1:{runner.addresses[0][1]}/{e['player']}", json=c["request"]
                ) as r:
                    if hashlib.sha256(await r.read()).hexdigest() != c["response_sha256"]:
                        raise ValueError("response mismatch")

            await asyncio.gather(*(send(c) for c in calls))
        return len(calls)
    finally:
        await runner.cleanup()
