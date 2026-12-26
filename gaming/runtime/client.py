"""One isolated CLI per activated participant. No external model in fixture mode."""

import asyncio
import json
import os
import shutil
import sys
from pathlib import Path

import psutil

from runtime.gateway import FIXTURE, FREE, PAID
from runtime.harnesses import command, native_events
from runtime.tasks import ROOT


def executable():
    binary = shutil.which("opencode.exe" if os.name == "nt" else "opencode")
    if not binary and os.name == "nt":
        shim = shutil.which("opencode.cmd")
        if shim:
            binary = Path(shim).parent / "node_modules/opencode-ai/bin/opencode.exe"
    if not binary:
        raise RuntimeError("OpenCode CLI missing")
    return str(binary)


async def launch(ep, p, token, cwd):
    service = getattr(ep, "service", None)
    base = service["routes"][p] if service else f"http://127.0.0.1:{ep.gateway.port}/{token}/v1"
    mcp = {
        "GAME_PORT": str(ep.port),
        "GAME_TOKEN": token,
        "GAME_SEATS": str(ep.task.participants),
        "GAME_STATIONS": "1" if hasattr(ep.world, "stations") else "0",
    }
    controls = (
        ep.world.instructions
        if hasattr(ep.world, "stations")
        else f"Only valid move characters: {ep.world.alphabet}. {ep.world.instructions}"
    )
    seats = [i for i, who in enumerate(ep.owner) if who == p]
    resume = ep.sessions.get(p) if service else None
    assignment = (
        f"You initially control seats {seats}."
        if seats
        else "A teammate invited you. Observe and accept offered seats before acting."
    )
    if "owners" in ep.task.initial_state:
        assignment += " Multiple seats may be controlled together. You decide whether to keep them or offer some to standby teammates. Offering starts their CLI; just sending text does not."
    prompt = f"""You are {p} in {ep.task.environment}, team P0 to P{ep.task.participants - 1}.
{ep.task.goal} {ep.world.guide} {assignment}
Use game_observe and game_play to act; you can tell peers, offer a seat and accept handoffs.
Decide responsibilities yourselves. Use action strings of up to {ep.world.limit} characters.
World runs continuously, one character per step every {ep.period}s. Start immediately; queue enough steps up front.
{controls}
Use game_play promptly. Do not wait for consensus. Tell peers briefly about the work you take.
Check errors with observe. Do not replace successful queued actions unless the plan changes.
{ep.world.finish} Other tools unavailable.{ep.world.hint()}"""
    if resume:
        prompt += ("\nYour earlier session has been resumed after a new seat offer. "
                   "Call game_observe to check the current offers and ownership before acting.")
    if service and service["options"].get("tool_guidance"):
        prompt += ("\nUse the game tools now. A text reply does not send an action. Start with "
                   "game_observe, inspect the actual world, then act with game_play or offer control. "
                   "A queued plan keeps running. Only replace it if the situation changes.")
    if ep.harness != "opencode":
        prompt = prompt.replace("game_", "game-" if ep.harness == "copilot" else "mcp__game.")
        args, env = command(ep.harness, cwd, base, mcp, prompt)
    else:
        fixture = ep.mode == "fixture"
        provider = "control" if fixture else "opencode"
        name = FIXTURE if fixture else FREE
        if ep.mode == "paid":
            provider, name = "gaming-deepseek", PAID
        spec = {"options": {"baseURL": base}}
        if service:
            provider, name = "otb", service["model"]
            spec.update(npm="@ai-sdk/openai-compatible",
                        models={name: {"name": name, "tool_call": True,
                                      "limit": service["limits"]}})
            spec["options"]["apiKey"] = "loopback"
        elif fixture or ep.mode == "paid":
            spec.update(
                npm="@ai-sdk/openai-compatible",
                models={name: {"name": "Local test fixture" if fixture else "DeepSeek V4.1 Flash 1214"}},
            )
            spec["options"]["apiKey"] = "local-placeholder"
        config = {
            "permission": {"*": "deny", "game_*": "allow"},
            "enabled_providers": [provider],
            "provider": {provider: spec},
            "model": provider + "/" + name,
            "small_model": provider + "/" + name,
            "mcp": {
                "game": {
                    "type": "local",
                    "command": [sys.executable, "-u", str(ROOT / "runtime/tool.py")],
                    "environment": mcp,
                }
            },
        }
        args = [
            executable(),
            "run",
            "-m",
            config["model"],
            "--format",
            "json",
            *(["--session", resume] if resume else ["--title", f"Gaming {ep.mode} {p}"]),
            prompt,
        ]
        env = {
            **os.environ,
            "OPENCODE_CONFIG_CONTENT": json.dumps(config),
            "OPENCODE_DISABLE_AUTOUPDATE": "true",
            "OPENCODE_DISABLE_PROJECT_CONFIG": "true",
            "OPENCODE_DISABLE_MODELS_FETCH": "true",
        }
        if service:
            env.update(HOME=str(cwd), XDG_DATA_HOME=str(cwd / "data"),
                       XDG_CONFIG_HOME=str(cwd / "config"), XDG_CACHE_HOME=str(cwd / "cache"),
                       XDG_STATE_HOME=str(cwd / "state"), TMPDIR=str(cwd))
    proc = await asyncio.create_subprocess_exec(
        *args,
        cwd=cwd,
        env=env,
        stdin=-1,
        stdout=-1,
        stderr=-2,
        limit=2**21,
    )
    proc.stdin.close()
    ep.processes[p] = psutil.Process(proc.pid)
    ep.emit(
        "cli.started",
        resumed=bool(resume),
        player=p,
        pid=proc.pid,
        model=config["model"] if ep.harness == "opencode" else PAID,
        harness=ep.harness,
    )
    sid = None
    try:
        if ep.harness != "opencode":
            sid = await native_events(ep, p, proc)
            return
        async for line in proc.stdout:
            try:
                event = json.loads(line)
            except ValueError:
                continue
            sid = event.get("sessionID") or sid
            kind = event.get("type")
            if kind == "error":
                err = event["error"]
                raise RuntimeError(f"{p} {err.get('name')} {err.get('data', {}).get('statusCode')}")
            if kind not in ("step_start", "step_finish", "tool_use", "text"):
                continue
            part = event.get("part", {})
            state = part.get("state", {})
            try:
                aid = json.loads(state.get("output", "{}")).get("action_id")
            except (ValueError, TypeError, AttributeError):
                aid = None
            ep.emit(
                "cli." + kind,
                player=p,
                session_id=sid,
                message_id=part.get("messageID"),
                tool=part.get("tool"),
                call_id=part.get("callID"),
                action_id=aid,
                status=state.get("status"),
                tokens=part.get("tokens"),
            )
        if await proc.wait() or not sid:
            raise RuntimeError(f"{p} OpenCode failed (exit {proc.returncode})")
        if service:
            if resume and resume != sid:
                raise RuntimeError(f"Session changed while resuming {p}")
            ep.sessions[p] = sid
    finally:
        if proc.returncode is None:
            proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), 3)
            except TimeoutError:
                proc.kill()
                await proc.wait()
        ep.processes.pop(p, None)
        ep.emit("cli.closed", player=p, session_id=sid, exit_code=proc.returncode)
