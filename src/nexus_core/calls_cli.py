"""`nexus-core calls graph` and `nexus-core calls run`: the agent-call layer from the command line."""
from __future__ import annotations

import argparse
import json
import sys

from .calls import CallLayer, LayerError, render


def _load(path: str | None):
    if path is None:
        return None
    text = sys.stdin.read() if path == "-" else open(path, encoding="utf-8").read()
    doc = json.loads(text)
    # accept a saved call result (plain, OpenAI tool message, or MCP tools/call answer)
    if isinstance(doc, dict) and doc.get("role") == "tool":
        doc = json.loads(doc["content"])
    if isinstance(doc, dict) and isinstance(doc.get("result"), dict) and "structuredContent" in doc["result"]:
        doc = doc["result"]["structuredContent"]
    if isinstance(doc, dict) and "next_state" in doc and "digest" not in doc:
        doc = doc["next_state"]
    return doc


def run(args: argparse.Namespace) -> int:
    try:
        if args.ccmd == "graph":
            state = _load(args.state)
            view = CallLayer().graph(state)
            print(render(view, args.format))
            return 0
        payload = _load_call(args.call)
        layer = CallLayer()
        if args.app_dir or args.config:
            from .config import load_config
            from .mcp.calls import make_layer
            from .mcp.tools import build_toolbox
            cfg = load_config(args.config, app_dir=args.app_dir)
            layer = make_layer(build_toolbox(cfg))
        print(json.dumps(layer.call(payload), indent=2, default=str))
        return 0
    except LayerError as exc:
        print(f"error: {exc.message} ({exc.code})", file=sys.stderr)
        return 1
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


def _load_call(path: str):
    text = sys.stdin.read() if path == "-" else open(path, encoding="utf-8").read()
    return json.loads(text)
