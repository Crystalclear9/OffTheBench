"""Private stdio protocol. Start in a scenario directory using that scene's Python."""
import asyncio
import json
import os
import sys
import traceback

sys.path.insert(0, os.getcwd())
import scene_bridge  # noqa: E402


def send(slot, kind, **fields):
    print("OTB\t" + json.dumps(dict(slot=slot, kind=kind, **fields),
                               ensure_ascii=False, allow_nan=False), flush=True)


async def main():
    engine = scene_bridge.Engine()
    jobs, reviews = {}, {}

    async def start(slot, command):
        def emit(event, **fields):
            send(slot, "event", event=event, fields=fields)

        async def submitted(version):
            send(slot, "submitted", version=version)
            return await reviews[slot]

        try:
            verdict = await engine.run(command, emit, submitted)
            send(slot, "verdict", **verdict)
        except asyncio.CancelledError:
            send(slot, "verdict", status="cancelled")
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            send(slot, "verdict", status="error", reason=type(exc).__name__)
        finally:
            jobs.pop(slot, None)
            reviews.pop(slot, None)

    if hasattr(engine, "describe"):
        command = json.loads(await asyncio.to_thread(sys.stdin.buffer.readline))
        if command["op"] != "prepare":
            raise ValueError("Expected a preflight request")
        send("", "ready", cases=engine.describe(command["cases"]))
    else:
        send("", "ready", cases=[])
    try:
        while line := await asyncio.to_thread(sys.stdin.buffer.readline):
            command = json.loads(line)
            slot, op = command["slot"], command["op"]
            if op == "run" and slot not in jobs:
                reviews[slot] = asyncio.get_running_loop().create_future()
                jobs[slot] = asyncio.create_task(start(slot, command))
            elif op == "verify" and slot in reviews and not reviews[slot].done():
                reviews[slot].set_result(command["url"])
            elif op == "cancel" and slot in jobs:
                jobs[slot].cancel()
    finally:
        active = list(jobs.values())
        for task in active:
            task.cancel()
        await asyncio.gather(*active, return_exceptions=True)


if __name__ == "__main__":
    asyncio.run(main())
