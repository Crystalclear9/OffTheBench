"""Protocol and session isolation tests; no remote calls or credentials."""

import asyncio
import json
import tempfile
import tomllib
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from runtime.gateway import PAID
from runtime.harnesses import command, native_events


class HarnessTests(unittest.IsolatedAsyncioTestCase):
    def test_isolated_configs(self):
        for name in ("codex", "copilot"):
            with tempfile.TemporaryDirectory() as d, patch("runtime.harnesses.binary", return_value=name):
                root = Path(d)
                url = "http://127.0.0.1:1234/test/v1"
                args, env = command(name, root, url, {"GAME_TOKEN": "test"}, "observe")
                self.assertNotIn("DEEPSEEK_API_KEY", env)
                self.assertNotIn("GITHUB_TOKEN", env)
                self.assertEqual(args[0], name)
                if name == "codex":
                    cfg = tomllib.loads((root / "profile/config.toml").read_text(encoding="utf8"))
                    self.assertEqual(cfg["model"], PAID)
                    self.assertEqual(cfg["model_providers"]["gaming"]["base_url"], url)
                    self.assertFalse(cfg["features"]["plugins"])
                    self.assertFalse(cfg["features"]["shell_tool"])
                else:
                    self.assertEqual(env["COPILOT_MODEL"], PAID)
                    self.assertEqual(env["COPILOT_PROVIDER_BASE_URL"], url)
                    self.assertEqual(env["COPILOT_OFFLINE"], "true")
                    self.assertIn("--allow-tool=game", args)

    async def test_same_action_from_two_native_transports(self):
        for events in [
            [
                {"type": "thread.started", "thread_id": "s"},
                {
                    "type": "item.completed",
                    "item": {
                        "type": "mcp_tool_call",
                        "id": "a",
                        "tool": "play",
                        "status": "completed",
                        "result": {"content": [{"text": '{"action_id":42}'}]},
                    },
                },
            ],
            [
                {"type": "session.start", "data": {"sessionId": "s"}},
                {"type": "tool.execution_start", "data": {"toolCallId": "a", "mcpToolName": "play"}},
                {
                    "type": "tool.execution_complete",
                    "data": {
                        "toolCallId": "a",
                        "success": True,
                        "result": {"content": '{"action_id":42}'},
                    },
                },
            ],
        ]:
            reader = asyncio.StreamReader()
            for event in events:
                reader.feed_data((json.dumps(event) + "\n").encode())
            reader.feed_eof()
            trace = []
            proc = SimpleNamespace(stdout=reader, wait=lambda: asyncio.sleep(0, result=0))
            ep = SimpleNamespace(emit=lambda kind, dest=trace, **fields: dest.append((kind, fields)))
            self.assertEqual(await native_events(ep, "P0", proc), "s")
            kind, row = trace[-1]
            self.assertEqual(
                (kind, row["session_id"], row["tool"], row["action_id"]),
                ("cli.tool_use", "s", "game_play", 42),
            )
