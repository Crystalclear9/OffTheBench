"""Agents exchange one JSON action per turn. Inference transports only handle messages."""

import json
import os
import re
import time
from contextvars import ContextVar
from typing import Protocol
from urllib.parse import quote

import httpx

request_metadata = ContextVar("request_metadata", default=None)
# Several projects can use the same HTTP client concurrently.
verdict_schema = ContextVar("verdict_schema", default=None)


class Inference(Protocol):
    async def generate(self, messages: list, request_id: str) -> tuple[str, dict]: ...
    async def cancel(self, request_id: str) -> None: ...


class Agent(Protocol):
    async def decide(self, messages: list, request_id: str) -> tuple[dict, dict]: ...
    async def cancel(self, request_id: str) -> None: ...


class InferenceError(RuntimeError):
    """The service returned an error or no response to decode."""


class ChatCompletions:
    def __init__(
        self,
        url,
        model,
        key=None,
        abort_url=None,
        *,
        stream=True,
        structured=True,
        metadata=False,
        timeout=120,
        generation=None,
    ):
        self.model, self.abort_url = model, abort_url
        self.stream, self.structured, self.metadata = stream, structured, metadata
        self.generation = generation or {}
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        self.client = httpx.AsyncClient(
            base_url=url.rstrip("/") + "/",
            headers=headers,
            timeout=timeout,
            trust_env=False,
        )

    @classmethod
    def from_env(cls, role=None):
        if role not in {None, "reviewer", "judge"}:
            raise ValueError("Unknown service role")
        prefix = f"OTB_{role.upper()}_" if role else "OTB_"
        url = os.getenv(prefix + "BASE_URL") or os.environ["OTB_BASE_URL"]
        # Never forward the measured server's secrets or aborts to another host.
        shared = url.rstrip("/") == os.environ["OTB_BASE_URL"].rstrip("/")

        def setting(key):
            return os.getenv(prefix + key, os.getenv("OTB_" + key) if shared else None)

        return cls(
            url,
            os.getenv(prefix + "MODEL") or os.environ["OTB_MODEL"],
            setting("API_KEY"),
            setting("ABORT_URL"),
            stream=os.getenv("OTB_STREAM", "1") == "1",
            structured=os.getenv("OTB_JSON", "1") == "1",
            metadata=os.getenv("OTB_METADATA", "0") == "1",
            timeout=float(os.getenv("OTB_HTTP_TIMEOUT", "120")),
            generation=json.loads(os.getenv(prefix + "GENERATION", os.getenv("OTB_GENERATION", "{}"))),
        )

    async def generate(self, messages, request_id):
        headers = {"X-Request-Id": request_id}
        if self.metadata:
            headers.update(
                {
                    f"X-OTB-{k}": quote(v, safe="")
                    for k, v in (request_metadata.get() or {}).items()
                }
            )
        body = dict(
            self.generation, model=self.model, messages=messages, stream=self.stream
        )
        if self.structured:
            schema = verdict_schema.get()
            body["response_format"] = (
                {"type": "json_schema", "json_schema": {"name": "verdict", "strict": True, "schema": schema}}
                if schema is not None else {"type": "json_object"}
            )
        started = time.monotonic()
        if not self.stream:
            response = await self.client.post(
                "chat/completions", headers=headers, json=body
            )
            response.raise_for_status()
            data = response.json()
            if not data.get("choices"):
                raise InferenceError("Inference returned no choices")
            return data["choices"][0]["message"]["content"], {
                **(data.get("usage") or {}),
                "elapsed_s": time.monotonic() - started,
            }

        body["stream_options"] = {"include_usage": True}
        chunks, usage = [], {}
        first = last = None
        async with self.client.stream(
            "POST", "chat/completions", headers=headers, json=body
        ) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                part = json.loads(payload)
                if part.get("error"):
                    raise InferenceError(str(part["error"]))
                usage.update(part.get("usage") or {})
                for item in part.get("choices", []):
                    delta = item["delta"]
                    if delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning") or delta.get("tool_calls"):
                        last = time.monotonic()
                        if first is None:
                            first = last
                    if delta.get("content"):
                        chunks.append(delta["content"])
        if not chunks and not usage:
            raise InferenceError("Inference stream returned no content or usage")
        usage["elapsed_s"] = time.monotonic() - started
        # Use token counts supplied by the service. A chunk can contain many tokens.
        if first is not None:
            usage["ttft_s"] = first - started
            count = usage.get("completion_tokens")
            if count and count > 1:
                usage["tpot_s"] = (last - first) / (count - 1)
        return "".join(chunks), usage

    async def cancel(self, request_id):
        # Cancelling the awaiting task closes its HTTP request. Some servers also expose abort.
        if self.abort_url:
            reply = await self.client.post(
                self.abort_url, json={"request_id": request_id}
            )
            reply.raise_for_status()


class JsonReply(dict):
    """Use the original visible text for assistant history and the parsed fields for tools."""

    def __init__(self, action, content):
        super().__init__(action)
        self.content = content


class InvalidReply(ValueError):
    """Keep the actual model text for the next correction turn."""

    def __init__(self, message, content, usage):
        self.usage = usage
        super().__init__(message)
        self.content = content


class JsonAgent:
    def __init__(self, service: Inference):
        self.service = service

    async def decide(self, messages, request_id):
        text, usage = await self.service.generate(messages, request_id)
        visible = re.sub(r"^\s*<think>.*?</think>", "", text or "", flags=re.S)
        payload = visible.strip()
        if not payload:
            raise InvalidReply(
                "Expected a JSON object in the response content", visible, usage
            )
        fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", payload, re.I | re.S)
        try:
            action = json.loads(fence[1] if fence else payload)
        except json.JSONDecodeError as exc:
            raise InvalidReply(
                f"Expected one JSON object at position {exc.pos}", visible, usage
            ) from exc
        if not isinstance(action, dict):
            raise InvalidReply("Expected a JSON object", visible, usage)
        return JsonReply(action, visible), usage

    async def cancel(self, request_id):
        await self.service.cancel(request_id)
