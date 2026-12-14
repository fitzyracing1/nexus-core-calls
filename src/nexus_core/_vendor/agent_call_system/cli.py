"""Command-line interface for agent-call-system."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence, TextIO

from . import TOOL_NAME, __version__
from .call import canonical, handle, loads_result, open_state, CallError
from .demo import run_demo
from .schema import all_schemas, mcp_schema, openai_schema
from .serve import serve


def _read_json(spec: str | None, stdin: TextIO) -> Any:
    """spec: None or '-' = stdin, '@file' = file, otherwise inline JSON."""
    if spec is None or spec == "-":
        text = stdin.read()
    elif spec.startswith("@"):
        text = Path(spec[1:]).read_text(encoding="utf-8")
    else:
        text = spec
    return json.loads(text)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="agent-call-system",
        description="System on an agent call: the whole system travels in one tool call's arguments and comes back in its result.",
    )
    p.add_argument("--version", action="version", version=f"agent-call-system {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    c = sub.add_parser("call", help="Run one call. Input: bare arguments, an OpenAI tool call, or an MCP tools/call.")
    c.add_argument("payload", nargs="?", default=None, help="JSON, @file, or - / omitted for stdin")
    c.add_argument("--call-id", default=None)
    c.add_argument("--program", "-p", action="append", default=None, help="goal text (repeatable)")
    c.add_argument("--state", default=None, help="previous next_state: @file or inline JSON (omit to boot)")
    c.add_argument("--compact", action="store_true", help="one-line JSON")

    ch = sub.add_parser("chain", help="Run goals in order, feeding each next_state into the next call.")
    ch.add_argument("goals", nargs="*", help="goals; if none, read one goal per line from stdin")
    ch.add_argument("--state", default=None, help="start from this state instead of booting")
    ch.add_argument("--envelope", choices=["plain", "openai", "mcp"], default="plain")
    ch.add_argument("--json", action="store_true", help="print each full result as JSON")
    ch.add_argument("--save-state", default=None, metavar="FILE", help="write the final next_state")

    s = sub.add_parser("schema", help="Print the tool schema.")
    s.add_argument("--style", choices=["all", "openai", "mcp"], default="all")

    sub.add_parser("serve", help="Run a minimal MCP stdio server exposing the agent_call_system tool.")
    sub.add_parser("demo", help="End-to-end demo with checks.")

    v = sub.add_parser("verify", help="Check a carried state's digest and shape.")
    v.add_argument("state", help="@file or inline JSON")

    i = sub.add_parser("inspect", help="Show what a carried state holds.")
    i.add_argument("state", help="@file or inline JSON")
    return p


def _dump(obj: Any, out: TextIO, compact: bool = False) -> None:
    out.write((canonical(obj) if compact else json.dumps(obj, indent=2, ensure_ascii=False)) + "\n")


def main(argv: Sequence[str] | None = None, out: TextIO | None = None, err: TextIO | None = None,
         stdin: TextIO | None = None) -> int:
    out = out or sys.stdout
    err = err or sys.stderr
    stdin = stdin or sys.stdin
    args = build_parser().parse_args(argv)

    if args.command == "call":
        try:
            if args.payload is None and (args.program is not None or args.call_id is not None or args.state is not None):
                payload: Any = {}
                if args.call_id is not None:
                    payload["call_id"] = args.call_id
                if args.program is not None:
                    payload["program"] = args.program if len(args.program) > 1 else args.program[0]
                if args.state is not None:
                    payload["state"] = _read_json(args.state, stdin)
            else:
                payload = _read_json(args.payload, stdin)
        except (json.JSONDecodeError, OSError) as exc:
            err.write(f"error: cannot read call JSON: {exc}\n")
            return 2
        answer = handle(payload)
        _dump(answer, out, args.compact)
        return 0 if loads_result(answer).get("ok") else 1

    if args.command == "chain":
        goals = args.goals or [ln.strip() for ln in stdin.read().splitlines() if ln.strip()]
        try:
            state = _read_json(args.state, stdin) if args.state is not None else None
        except (json.JSONDecodeError, OSError) as exc:
            err.write(f"error: cannot read state: {exc}\n")
            return 2
        ok_all = True
        for n, goal in enumerate(goals, 1):
            arguments = {"call_id": f"chain-{n}", "program": goal, "state": state}
            if args.envelope == "openai":
                payload = {"id": f"call_chain_{n}", "type": "function",
                           "function": {"name": TOOL_NAME, "arguments": json.dumps({k: v for k, v in arguments.items() if k != "call_id"})}}
            elif args.envelope == "mcp":
                payload = {"jsonrpc": "2.0", "id": n, "method": "tools/call",
                           "params": {"name": TOOL_NAME, "arguments": arguments}}
            else:
                payload = arguments
            res = loads_result(handle(payload))
            ok_all = ok_all and res["ok"]
            if args.json:
                _dump(res, out)
            else:
                ns = res["next_state"]
                tag = " replayed" if res["replayed"] else ""
                out.write(f"[{arguments['call_id']}] {goal}\n")
                for line in (res["output"] or "").splitlines() or [""]:
                    out.write(f"    {line}\n")
                out.write(f"    -> ok={res['ok']} seq={res['seq']}{tag} "
                          f"next_state={ns['digest'][:12] if ns else 'none'}\n")
            if res["next_state"] is not None:
                state = res["next_state"]
        if args.save_state and state is not None:
            Path(args.save_state).write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return 0 if ok_all else 1

    if args.command == "schema":
        obj = {"all": all_schemas, "openai": openai_schema, "mcp": mcp_schema}[args.style]()
        _dump(obj, out)
        return 0

    if args.command == "serve":
        return serve(stdin, out)

    if args.command == "demo":
        return run_demo(out)

    if args.command in ("verify", "inspect"):
        try:
            state = _read_json(args.state, stdin)
            body, d = open_state(state)
        except (json.JSONDecodeError, OSError) as exc:
            err.write(f"error: cannot read state: {exc}\n")
            return 2
        except CallError as exc:
            out.write(f"invalid: {exc.code}: {exc.message}\n")
            return 1
        if args.command == "verify":
            out.write(f"valid: seq={body['seq']} digest={d}\n")
        else:
            _dump({"seq": body["seq"], "digest": d, "facts": [f["text"] for f in body["facts"]],
                   "skills": body["skills"], "files": sorted(body["files"]),
                   "replay_log": [e["call_id"] for e in body["log"]],
                   "bytes": len(canonical(state).encode())}, out)
        return 0
    return 2

