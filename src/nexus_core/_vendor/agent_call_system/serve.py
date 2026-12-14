"""Minimal MCP stdio server (JSON-RPC 2.0, newline-delimited) exposing the one tool.

Standard library only. Each tools/call is self-contained: the server keeps no
system state between calls; the state rides in the arguments and the result.
"""

from __future__ import annotations

import json
import sys
from typing import Any, TextIO

from . import __version__
from .call import handle
from .schema import mcp_schema

PROTOCOL = "2025-06-18"


def _err(id_: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": id_, "error": {"code": code, "message": message}}


def handle_rpc(msg: Any) -> dict[str, Any] | None:
    if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0" or "method" not in msg:
        return _err(msg.get("id") if isinstance(msg, dict) else None, -32600, "invalid request")
    method, id_ = msg["method"], msg.get("id")
    if "id" not in msg:  # notification
        return None
    if method == "initialize":
        return {"jsonrpc": "2.0", "id": id_, "result": {
            "protocolVersion": PROTOCOL, "capabilities": {"tools": {}},
            "serverInfo": {"name": "agent-call-system", "version": __version__},
            "instructions": "Call agent_call_system with a program and the previous next_state (null to boot)."}}
    if method == "ping":
        return {"jsonrpc": "2.0", "id": id_, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": id_, "result": {"tools": [mcp_schema()]}}
    if method == "tools/call":
        return handle(msg)
    return _err(id_, -32601, f"method not found: {method}")


def serve(stdin: TextIO | None = None, stdout: TextIO | None = None) -> int:
    stdin = stdin or sys.stdin
    stdout = stdout or sys.stdout
    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            reply: dict[str, Any] | None = _err(None, -32700, "parse error")
        else:
            reply = handle_rpc(msg)
        if reply is not None:
            stdout.write(json.dumps(reply, ensure_ascii=False) + "\n")
            stdout.flush()
    return 0

