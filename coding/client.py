"""Native OpenCode sessions and dynamic delegation, one private home per episode."""
import asyncio
import contextlib
import json
import os
from pathlib import Path
import signal
import tempfile

HERE = Path(__file__).resolve().parent


def config(model, opts, url):
    context, output = opts["context_tokens"], opts["max_tokens"]
    return {
        "model": "otb/" + model, "small_model": "otb/" + model,
        "enabled_providers": ["otb"], "autoupdate": False, "share": "disabled",
        "plugin": [(HERE / "tools.mjs").as_uri()],
        "permission": {"*": "deny", "task": "allow", "coding_*": "allow", "doom_loop": "allow"},
        "agent": {"general": {"mode": "subagent", "permission": {"task": "deny", "coding_submit": "deny"},
                              "prompt": "Use the shared coding_* tools. Return findings to the lead."}},
        "provider": {"otb": {"npm": "@ai-sdk/openai-compatible", "name": "OffTheBench",
                            "options": {"baseURL": url, "apiKey": "local"},
                            "models": {model: {"name": model, "tool_call": True, "limit": {
                                "context": context, "input": context-output, "output": output}}}}},
    }


async def launch(ctx, project, prompt):
    base = Path(os.environ.get("OTB_CODING_CLI_HOME", HERE.parent / "research/otb/opencode"))
    with tempfile.TemporaryDirectory(prefix="cc-", dir=os.getenv("OTB_TMPDIR")) as directory:
        home = Path(directory)
        socket = home / "t"
        cfg = home / ".config/opencode"
        cfg.mkdir(parents=True)
        (cfg / "node_modules").symlink_to((base / "node_modules").resolve())
        for name in ("package.json", "package-lock.json"):
            (cfg / name).write_bytes((base / name).read_bytes())
        env = dict(HOME=directory, TMPDIR=directory, PATH=os.environ["PATH"], OTB_SOCKET=str(socket),
                   OPENCODE_DISABLE_PROJECT_CONFIG="1", OPENCODE_DISABLE_DEFAULT_PLUGINS="1",
                   OPENCODE_DISABLE_MODELS_FETCH="1", OPENCODE_DISABLE_AUTOUPDATE="1",
                   OTB_TRACK=project.case["key"].partition("/")[0],
                   OTB_MAX=str(ctx.options["max_tokens"]),
                   OPENCODE_CONFIG_CONTENT=json.dumps(config(ctx.model, ctx.options, ctx.base_url("team"))))
        active = set()

        async def rpc(reader, writer):
            active.add(asyncio.current_task())
            try:
                request = json.loads(await reader.readline())
                result = await project.dispatch(**request)
                writer.write(json.dumps(result, ensure_ascii=False).encode())
                await writer.drain()
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as exc:
                project.fault = type(exc).__name__
                ctx.emit("client.error", reason=project.fault)
            finally:
                writer.close()
                active.discard(asyncio.current_task())

        async with await asyncio.start_unix_server(rpc, socket, limit=2**20) as server:
            try:
                with (ctx.workdir/"opencode.jsonl").open("wb") as out, (ctx.workdir/"opencode.log").open("wb") as log:
                    proc = await asyncio.create_subprocess_exec(
                        str(base / "node_modules/.bin/opencode"), "run", "--format", "json",
                        "--title", "Coding delivery", prompt, cwd=home, env=env,
                        stdin=-3, stdout=out, stderr=log, start_new_session=True)
                    try:
                        return await proc.wait()
                    finally:
                        if proc.returncode is None:
                            with contextlib.suppress(ProcessLookupError):
                                os.killpg(proc.pid, signal.SIGKILL)
                            await proc.wait()
            finally:
                server.close()
                jobs = list(active)
                for task in jobs:
                    task.cancel()
                await asyncio.gather(*jobs, return_exceptions=True)
