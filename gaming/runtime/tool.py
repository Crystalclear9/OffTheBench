"""Private stdio MCP entry point, one capability per player. Standard library only."""

import json
import os
import socket
import sys


def tool(name, description, **properties):
    return {
        "name": name,
        "description": description,
        "inputSchema": {
            "type": "object",
            "properties": properties,
            "required": list(properties),
            "additionalProperties": False,
        },
    }


string = {"type": "string"}
peer = {"type": "string", "enum": ["P0", "P1", "P2"]}
count = {"type": "integer", "minimum": 1, "maximum": 64}
TOOLS = [
    tool("observe", "Read your own Minecraft inventory, table block and all received messages."),
    tool("tell", "Send one short message to another player.", to=peer, message=string),
    tool(
        "give",
        "Transfer actual items from your inventory to a teammate via the chest.",
        to=peer,
        item=string,
        amount=count,
    ),
    tool("place_table", "Place your crafting_table at the shared work site."),
    tool(
        "craft",
        "Craft at least amount units from your inventory using the shared table.",
        item=string,
        amount=count,
    ),
    tool("wait", "Wait up to 6 seconds for new messages or items, then observe."),
]


def game_tools(seats):
    others = {"type": "string", "enum": [f"P{i}" for i in range(seats)]}
    seat = {"type": "integer", "minimum": 0, "maximum": seats - 1}
    return [
        tool("observe", "Read current public world, inbox, seat owners, pending proposals and clock."),
        tool("tell", "Send a private message to a teammate.", to=others, message=string),
        tool(
            "play",
            "Walk and interact once. moves must be one reachable station name."
            if os.getenv("GAME_STATIONS") == "1"
            else "Replace your seat's remaining input sequence. One character per tick.",
            seat=seat,
            moves=string,
        ),
        tool("offer", "Offer control of one of your seats to a teammate.", seat=seat, to=others),
        tool("accept", "Accept an offered seat and clear its previous inputs.", seat=seat),
        tool("wait", "Wait up to 2s for a new message or state change, then observe."),
    ]


if "GAME_SEATS" in os.environ:
    TOOLS = game_tools(int(os.environ["GAME_SEATS"]))


def request(args):
    name, fields = args["name"], args.get("arguments", {})
    schema = next(t["inputSchema"] for t in TOOLS if t["name"] == name)
    if set(fields) != set(schema["required"]):
        raise ValueError("unexpected arguments")
    with socket.create_connection(("127.0.0.1", int(os.environ["GAME_PORT"])), timeout=55) as sock:
        sock.sendall((json.dumps([os.environ["GAME_TOKEN"], name, fields]) + "\n").encode())
        reply = json.loads(sock.makefile("rb").readline())
    return {
        "content": [{"type": "text", "text": json.dumps(reply)}],
        "isError": not reply.get("ok", False),
    }


if __name__ == "__main__":
    for raw in sys.stdin.buffer:
        obj = json.loads(raw)
        if "id" not in obj:
            continue
        response = {"jsonrpc": "2.0", "id": obj["id"]}
        method = obj["method"]
        try:
            if method == "initialize":
                response["result"] = {
                    "protocolVersion": obj["params"]["protocolVersion"],
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "gaming", "version": "1.0"},
                }
            elif method == "tools/list":
                response["result"] = {"tools": TOOLS}
            elif method == "tools/call":
                response["result"] = request(obj["params"])
            elif method == "ping":
                response["result"] = {}
            else:
                response["error"] = {"code": -32601, "message": "unsupported method"}
        except (KeyError, ValueError, TypeError, OSError, StopIteration) as exc:
            response["error"] = {"code": -32603, "message": str(exc)}
        print(json.dumps(response), flush=True)
