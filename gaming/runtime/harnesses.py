"""Isolate the two native CLIs. Only the episode gateway has a provider key."""

import json
import os
import shutil
import sys
from pathlib import Path

from runtime.gateway import PAID
from runtime.tasks import ROOT


def binary(name):
    if os.name == "nt":
        if name == "codex":
            shim = shutil.which("codex.cmd")
            if shim:
                matches = list(
                    Path(shim).parent.glob(
                        "node_modules/@openai/codex/node_modules/@openai/codex-win32-*/vendor/*/bin/codex.exe"
                    )
                )
                if matches:
                    return str(matches[0])
        else:
            local = ROOT / ".local/copilot/node_modules/@github/copilot-win32-x64/copilot.exe"
            if local.exists():
                return str(local)
    path = shutil.which(name)
    if not path:
        raise FileNotFoundError(name)
    return path


def command(name, cwd, base, mcp, prompt):
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.upper().startswith(
            ("CODEX", "OPENAI", "COPILOT", "GH_", "GITHUB_", "DEEPSEEK", "OPENCODE", "ANTHROPIC")
        )
        and not k.upper().endswith(("_KEY", "_TOKEN", "_SECRET"))
    }
    home = cwd / "profile"
    home.mkdir()
    if name == "codex":
        env.update(CODEX_HOME=str(home), GAME_PROXY_KEY="local-only")
        (home / "config.toml").write_text(
            f"""
model = "{PAID}"
model_provider = "gaming"
approval_policy = "never"
sandbox_mode = "read-only"
web_search = "disabled"
model_reasoning_effort = "none"
[features]
shell_tool = false
plugins = false
remote_plugin = false
apps = false
[model_providers.gaming]
name = "Gaming"
base_url = "{base}"
env_key = "GAME_PROXY_KEY"
wire_api = "responses"
supports_websockets = false
[mcp_servers.game]
default_tools_approval_mode = "approve"
command = {json.dumps(sys.executable)}
args = ["-u", {json.dumps(str(ROOT / "runtime/tool.py"))}]
required = true
enabled_tools = ["play","observe","offer","accept","tell","wait"]
[mcp_servers.game.env]
"""
            + "".join(f"{k} = {json.dumps(v)}\n" for k, v in mcp.items()),
            encoding="utf8",
        )
        return [
            binary(name),
            "exec",
            "--ephemeral",
            "--json",
            "--skip-git-repo-check",
            "--ignore-rules",
            prompt,
        ], env
    env.update(
        COPILOT_HOME=str(home),
        COPILOT_OFFLINE="true",
        COPILOT_DISABLE_LOGIN_SHELL_ENV="true",
        COPILOT_MODEL=PAID,
        COPILOT_PROVIDER_TYPE="openai",
        COPILOT_PROVIDER_BASE_URL=base,
        COPILOT_PROVIDER_WIRE_API="completions",
        COPILOT_PROVIDER_API_KEY="local-only",
        COPILOT_PROVIDER_MAX_PROMPT_TOKENS="64000",
        COPILOT_PROVIDER_MAX_OUTPUT_TOKENS="1024",
    )
    config = {
        "mcpServers": {
            "game": {
                "type": "local",
                "command": sys.executable,
                "args": ["-u", str(ROOT / "runtime/tool.py")],
                "env": mcp,
                "tools": ["*"],
            }
        }
    }
    path = home / "game.json"
    path.write_text(json.dumps(config), encoding="utf8")
    return [
        binary(name),
        "--disable-builtin-mcps",
        "--disable-client-telemetry",
        "--no-auto-update",
        "--no-custom-instructions",
        "--no-ask-user",
        "--no-color",
        "--output-format",
        "json",
        "--additional-mcp-config",
        "@" + str(path),
        "--allow-tool=game",
        "--model",
        PAID,
        "-p",
        prompt,
    ], env


async def native_events(ep, p, proc):
    sid = None
    calls = {}
    async for line in proc.stdout:
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        typ = obj.get("type")
        data = obj.get("data", {})
        item = obj.get("item", {})
        if typ == "thread.started":
            sid = obj["thread_id"]
        if typ == "session.start":
            sid = data["sessionId"]
        if typ in ("thread.started", "session.start"):
            ep.emit("cli.session", player=p, session_id=sid)
        if typ in ("turn.failed", "session.error", "error"):
            msg = str(obj.get("message", obj.get("error", data))).lower()
            category = next(
                (
                    s
                    for s in (
                        "max_output_tokens",
                        "incomplete",
                        "stream",
                        "permission",
                        "approval",
                        "rate limit",
                    )
                    if s in msg
                ),
                "other",
            )
            ep.emit("cli.error", player=p, reason=typ, category=category)
        if typ == "tool.execution_start":
            calls[data["toolCallId"]] = data.get("mcpToolName")
        if typ == "item.completed" and item.get("type") == "mcp_tool_call":
            call_id = item["id"]
            name = item["tool"]
            result = item.get("result") or {}
            content = result.get("content", [])
            payload = content[0].get("text", "") if content else ""
            success = item["status"] == "completed"
        elif typ == "tool.execution_complete":
            call_id = data["toolCallId"]
            name = calls.pop(call_id, None)
            payload = (data.get("result") or {}).get("content", "")
            success = data.get("success", False)
        else:
            continue
        try:
            aid = json.loads(payload).get("action_id")
        except (TypeError, ValueError, AttributeError):
            aid = None
        ep.emit(
            "cli.tool_use",
            player=p,
            session_id=sid,
            call_id=call_id,
            action_id=aid,
            tool="game_" + str(name),
            status="completed" if success else "failed",
        )
    if await proc.wait() or not sid:
        raise RuntimeError(f"{p} {ep.harness} failed (exit {proc.returncode})")
    return sid
