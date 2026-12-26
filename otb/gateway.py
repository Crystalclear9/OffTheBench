"""A per-run loopback relay. Only the two supported JSON inference routes are forwarded."""
import asyncio
import json
import secrets
from contextlib import AsyncExitStack
from hashlib import sha256
from urllib.parse import unquote, urlsplit

from aiohttp import ClientError, ClientSession, ClientTimeout, TCPConnector, web


class StreamMeter:
    """Observe SSE frames without changing the stream or counting role-only events."""
    def __init__(self):
        self.buf = b""
        self.tokens = {}
        self.calls = set()
        self.new_calls = []
        self.builders = {}
        self.ready = []
        self.first = False
        self.failed = False

    def observe_usage(self, item):
        response = item.get("response")
        if (item.get("error") or item.get("type") in ("error", "response.failed")
                or item.get("status") == "failed"
                or (isinstance(response, dict) and response.get("error"))):
            self.failed = True
        usage = item.get("usage") or (response.get("usage") if isinstance(response, dict) else None)
        if not isinstance(usage, dict):
            return
        for key, alt in [("prompt_tokens","input_tokens"), ("completion_tokens","output_tokens")]:
            amount = usage.get(key, usage.get(alt))
            if type(amount) is int and amount >= 0:
                self.tokens[key] = amount
        details = usage.get("prompt_tokens_details") or usage.get("input_tokens_details")
        cached = details.get("cached_tokens") if isinstance(details, dict) else None
        if type(cached) is int and cached >= 0:
            self.tokens["cached_tokens"] = cached

    def feed(self, chunk):
        if self.buf is None:
            return False
        self.buf += chunk
        lines = self.buf.split(b"\n")
        self.buf = lines.pop()
        if len(self.buf) > 2**21:
            self.buf = None
        found = False
        for line in lines:
            if not line.startswith(b"data:"):
                continue
            try:
                item = json.loads(line[5:])
            except (ValueError, UnicodeError):
                continue
            if not isinstance(item, dict):
                continue
            self.observe_usage(item)
            for choice in item.get("choices") or []:
                delta = choice.get("delta") or {}
                for call in delta.get("tool_calls") or []:
                    if not isinstance(call, dict):
                        continue
                    index = call.get("index", 0)
                    if type(index) is not int or not 0 <= index <= 255:
                        continue
                    key = (choice.get("index", 0), index)
                    part = self.builders.setdefault(key, dict(id="", name="", args="", done=False))
                    if part["done"]:
                        continue
                    cid = call.get("id")
                    if isinstance(cid, str) and cid and not part["id"]:
                        if cid in self.calls:
                            continue
                        part.update(id=cid, ordinal=len(self.calls))
                        self.new_calls.append((cid, len(self.calls)))
                        self.calls.add(cid)
                    func = call.get("function") or {}
                    if isinstance(func.get("name"), str):
                        part["name"] += func["name"]
                    if isinstance(func.get("arguments"), str):
                        part["args"] += func["arguments"]
                    if len(part["args"]) > 2**21:
                        part.update(done=True, args="")
                    if part["id"] and part["name"] and part["args"].rstrip().endswith("}"):
                        try:
                            obj = json.loads(part["args"])
                        except (ValueError, RecursionError):
                            continue
                        if isinstance(obj, dict):
                            self.ready.append((part["id"], part["ordinal"], part["name"]))
                            part.update(done=True, args="")
                if any(delta.get(k) for k in ("content", "reasoning_content", "reasoning", "tool_calls")):
                    found = True
            if str(item.get("type", "")).endswith(".delta") and item.get("delta"):
                found = True
        if found and not self.first:
            self.first = True
            return True
        return False


class Gateway:
    def __init__(self, upstream, model, api_key=None, defaults=None, forward_metadata=False):
        url = urlsplit(upstream)
        if (url.scheme not in {"http", "https"} or not url.hostname or url.username is not None
                or url.query or url.fragment or not url.path.rstrip("/").endswith("/v1")):
            raise ValueError("Use an HTTP(S) base ending in /v1 without credentials or query")
        self.upstream = upstream.rstrip("/")
        self.model = model
        self.defaults = defaults or {}
        self.forward_metadata = forward_metadata
        if not isinstance(self.defaults, dict) or set(self.defaults) - {"chat_template_kwargs", "temperature", "max_tokens", "stream_options"}:
            raise ValueError("unsupported model defaults")
        self.headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.routes = {}
        self.pending = {}

    async def __aenter__(self):
        async with AsyncExitStack() as stack:
            self.http = await stack.enter_async_context(ClientSession(
                connector=TCPConnector(limit=0), timeout=ClientTimeout(total=None)))
            app = web.Application(client_max_size=64 * 1024 * 1024)
            for route in ("chat/completions", "responses"):
                app.router.add_post("/{key}/v1/" + route, self.forward)
            runner = web.AppRunner(app, access_log=None, handler_cancellation=True)
            await runner.setup()
            stack.push_async_callback(runner.cleanup)
            await web.TCPSite(runner, "127.0.0.1", 0).start()
            self.origin = f"http://127.0.0.1:{runner.addresses[0][1]}"
            self.stack = stack.pop_all()
        return self

    async def __aexit__(self, *_):
        await self.stack.aclose()

    def bind(self, ctx, member):
        key = secrets.token_urlsafe(24)
        self.routes[key] = ctx, member
        return f"{self.origin}/{key}/v1"

    async def detach(self, ctx):
        for key, (owner, _) in list(self.routes.items()):
            if owner is ctx:
                del self.routes[key]
        running = [task for task, owner in self.pending.items() if owner is ctx]
        for task in running:
            task.cancel()
        await asyncio.gather(*running, return_exceptions=True)

    async def forward(self, req):
        key = req.match_info["key"]
        if key not in self.routes:
            raise web.HTTPForbidden()
        raw = await req.read()
        if key not in self.routes:
            raise web.HTTPGone()
        ctx, member = self.routes[key]
        try:
            body = json.loads(raw)
        except (ValueError, UnicodeError):
            raise web.HTTPBadRequest(text="Expected JSON") from None
        if not isinstance(body, dict) or body.get("model") != self.model or req.query_string:
            ctx._log("gateway.rejected", member=member)
            raise web.HTTPBadRequest(text="Model or request parameters do not match this run")
        if ctx.phase == "online":
            if ctx.request_limit and ctx.model_requests >= ctx.request_limit:
                ctx.request_limit_hit = True
                ctx._log("gateway.rejected", member=member, reason="request_limit")
                raise web.HTTPTooManyRequests()
            ctx.model_requests += 1
        route = "responses" if req.path.endswith("/responses") else "chat/completions"
        if self.defaults and route == "chat/completions":
            for k, value in self.defaults.items():
                if k != "stream_options" or body.get("stream"):
                    body.setdefault(k, value)
            raw = json.dumps(body, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
        rid = secrets.token_hex(12)
        if ctx.capture and ctx.phase == "online":
            folder = ctx.workdir / "requests"
            folder.mkdir(mode=0o700, exist_ok=True)
            with (folder / (rid + ".json")).open("xb") as f:
                f.write(raw)
        task = asyncio.current_task()
        self.pending[task] = ctx
        meta = dict(member=member, request_id=rid, service_id=ctx.service_id)
        labels = {k: unquote(req.headers["X-OTB-" + k])[:200]
                  for k in ("session", "role", "depth", "turn", "run", "member")
                  if "X-OTB-" + k in req.headers}
        # Never trust a client-provided route, API key or common episode identifier.
        forwarded = {("X-OTB-" + k.title()): req.headers["X-OTB-" + k] for k in labels
                     if self.forward_metadata and len(req.headers["X-OTB-" + k]) <= 512}
        if hasattr(ctx, "fixed_work"):
            ref = req.headers.get("X-OTB-Replay-Source")
            node = ctx.fixed_work.get(ref)
            if not node or sha256(raw).hexdigest() != node["sha"]:
                self.pending.pop(task, None)
                raise web.HTTPBadRequest(text="replay source mismatch")
            meta.update(source_id=ref, expected_prompt=node["prompt"], expected_output=node["output"])
        meter = StreamMeter()
        ctx._log("inference.request", **meta, protocol=route, model=self.model, native=labels,
                 stream=body.get("stream") is True,
                 body_sha256=sha256(raw).hexdigest(), body_bytes=len(raw))
        outcome, status, size = "error", None, 0
        try:
            async with asyncio.timeout(ctx.remaining_s()):
                async with self.http.post(self.upstream + "/" + route, data=raw,
                                          headers={**self.headers, **forwarded, "Content-Type": "application/json"},
                                          allow_redirects=False) as response:
                    status = response.status
                    if 300 <= status < 400:
                        raise web.HTTPBadGateway(text="Unexpected upstream redirect")
                    reply = web.StreamResponse(status=status, headers={
                        "Content-Type": response.headers.get("Content-Type", "application/json")})
                    await reply.prepare(req)
                    plain = None if body.get("stream") else bytearray()
                    async for chunk in response.content.iter_any():
                        if plain is not None:
                            if len(plain) + len(chunk) <= 2**21:
                                plain.extend(chunk)
                            else:
                                plain = None
                        if not size:
                            ctx._log("inference.first_bytes", **meta)
                        if body.get("stream") and meter.feed(chunk):
                            ctx._log("inference.first_delta", **meta)
                        for call, ordinal in meter.new_calls:
                            ctx._log("inference.tool_delta", **meta, call=call, ordinal=ordinal)
                        meter.new_calls.clear()
                        for call, ordinal, tool in meter.ready:
                            ctx._log("inference.tool_ready", **meta, call=call, ordinal=ordinal, tool=tool)
                            if hasattr(ctx, "on_tool_delta"):
                                ctx.on_tool_delta(meta["source_id"], ordinal, tool)
                        meter.ready.clear()
                        size += len(chunk)
                        await reply.write(chunk)
                    if plain:
                        try:
                            item = json.loads(plain)
                        except (ValueError, RecursionError):
                            pass
                        else:
                            if isinstance(item, dict):
                                meter.observe_usage(item)
                    await reply.write_eof()
                    if not 200 <= status < 300:
                        outcome = "http_error"
                    elif not size or meter.failed:
                        outcome = "response_error"
                    else:
                        outcome = "ok"
                    return reply
        except asyncio.CancelledError:
            outcome = "cancelled"
            raise
        except TimeoutError:
            outcome = "timeout"
            raise web.HTTPGatewayTimeout() from None
        except (ClientError, ConnectionError):
            raise web.HTTPBadGateway() from None
        finally:
            self.pending.pop(task, None)
            if outcome == "ok" and ctx.phase == "online":
                ctx.successful_requests += 1
                if "source_id" in meta:
                    ctx.replay_successes.add(meta["source_id"])
            ctx._log("inference.end", **meta, status=status, outcome=outcome, response_bytes=size,
                     tool_call_ids=sorted(meter.calls), **meter.tokens)
