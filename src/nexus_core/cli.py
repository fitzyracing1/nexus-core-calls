"""``nexus-core`` command line: review the approval queue and check an app's seeds."""
from __future__ import annotations

import argparse
import json
import sys

from . import __version__
from .approvals import ApprovalError, ApprovalQueue


def _db_path(args: argparse.Namespace) -> str:
    if args.db:
        return args.db
    from .config import ConfigError, load_config
    try:
        return str(load_config(getattr(args, "config", None)).queue_db)
    except ConfigError as exc:
        raise ApprovalError(str(exc)) from None


def _queue(args: argparse.Namespace) -> ApprovalQueue:
    """A dry-run view by default. ``approve --live`` (a human at a terminal) also runs the item."""
    live = bool(getattr(args, "live", False))
    queue = ApprovalQueue(_db_path(args), dry_run=not live)
    if live:
        # Only browser actions have a built-in executor, and it needs the nexus-ai bridge.
        # Anything else stays "approved": the human carries it out and nothing runs by itself.
        from .browser import BridgeDriver, GatedBrowser
        from .config import load_config
        cfg = load_config(getattr(args, "config", None))
        GatedBrowser(BridgeDriver(cfg.bridge_url), queue, source="cli")
    return queue


def _models(args: argparse.Namespace) -> int:
    from .models import ModelError, ModelPack, SecurityError, describe_model
    if args.mcmd == "describe":
        try:
            doc = describe_model(args.kind, args.file, seed_id=args.seed_id, expected_accuracy=args.accuracy,
                                 expected_metric=args.metric, leaderboard=args.leaderboard)
        except ModelError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(doc, indent=2) + "\n")
        print(f"wrote unsigned model seed {args.out}; now: uasp sign --key <key> {args.out}")
        return 0
    try:
        pack = ModelPack(args.dir, trust_path=args.trust)
    except SecurityError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    bad = 0
    for sid in pack.ids():
        try:
            info = pack.load(sid).info
            print(f"OK   {sid} {info['architecture']} {info['file_bytes']} bytes, {info['bits_per_weight']} b/w, "
                  f"expected {info['expected_accuracy']:.4f}")
        except (SecurityError, ModelError) as exc:
            bad += 1
            print(f"FAIL {sid} :: {str(exc).splitlines()[0]}")
    return 1 if bad else 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="nexus-core")
    p.add_argument("--version", action="version", version=f"nexus-core {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    q = sub.add_parser("queue", help="list, approve or reject queued outward actions")
    q.add_argument("--db", help="approval queue SQLite file (default: from the config / NEXUS_QUEUE_DB)")
    q.add_argument("--config", help="JSON config file (or set NEXUS_CORE_CONFIG)")
    qs = q.add_subparsers(dest="qcmd", required=True)
    ql = qs.add_parser("list")
    ql.add_argument("--status")
    qa = qs.add_parser("approve")
    qa.add_argument("id", type=int)
    qa.add_argument("--by", required=True, help="who approved it (a human)")
    qa.add_argument("--live", action="store_true",
                    help="also RUN the approved item (browser actions only, through the nexus-ai bridge). "
                         "Without --live approval is recorded and nothing runs.")
    qr = qs.add_parser("reject")
    qr.add_argument("id", type=int)
    qr.add_argument("--reason", default="")

    s = sub.add_parser("seeds", help="verify an app's signed seeds")
    s.add_argument("--dir", required=True)
    s.add_argument("--trust")

    mc_ = sub.add_parser("mcp", help="run the MCP server (stdio) so an AI agent can use nexus-core")
    from .mcp.cli import add_arguments as _mcp_args
    _mcp_args(mc_)

    cg = sub.add_parser("calls", help="agent-call layer: run calls and print the who-called-whom call graph")
    cgs = cg.add_subparsers(dest="ccmd", required=True)
    cgg = cgs.add_parser("graph", help="print the call graph in a saved state file (JSON state or call result)")
    cgg.add_argument("state", nargs="?", help="JSON file with the carried state (or a call result); '-' = stdin; "
                                              "omit for an empty graph")
    cgg.add_argument("--format", choices=["both", "table", "mermaid", "json"], default="both")
    cgr = cgs.add_parser("run", help="run one agent call from a JSON arguments file ('-' = stdin) and print the result")
    cgr.add_argument("call", nargs="?", default="-")
    cgr.add_argument("--app-dir", help="app folder, to let the call invoke this app's nexus-core tools")
    cgr.add_argument("--config", help="JSON config file (or set NEXUS_CORE_CONFIG)")

    m = sub.add_parser("models", help="describe or verify tiny signed model seeds (needs the models extra)")
    ms = m.add_subparsers(dest="mcmd", required=True)
    md = ms.add_parser("describe", help="write an UNSIGNED model-seed file (sign it with `uasp sign`)")
    md.add_argument("--kind", required=True, choices=["mnist-mlp", "ipv4-header-recovery"])
    md.add_argument("--file", required=True, help="packed model path inside nexus_ai_sub_nano, e.g. models/0.53.sbl1")
    md.add_argument("--id", required=True, dest="seed_id")
    md.add_argument("--accuracy", required=True, type=float, help="expected accuracy, 0-1")
    md.add_argument("--metric", required=True, help="what the accuracy measures")
    md.add_argument("--leaderboard", action="store_true", help="record the subbit-seeds leaderboard source")
    md.add_argument("--out", required=True)
    mc = ms.add_parser("check", help="verify every model seed in a project and rebuild its weights")
    mc.add_argument("--dir", required=True)
    mc.add_argument("--trust")

    args = p.parse_args(argv)
    try:
        if args.cmd == "mcp":
            from .mcp.cli import run as _run_mcp
            return _run_mcp(args)
        if args.cmd == "calls":
            from .calls_cli import run as _run_calls
            return _run_calls(args)
        if args.cmd == "models":
            return _models(args)
        if args.cmd == "queue":
            queue = _queue(args)
            if args.qcmd == "list":
                print(json.dumps([i.to_dict() for i in queue.list(args.status)], indent=2, default=str))
            elif args.qcmd == "approve":
                print(json.dumps(queue.approve(args.id, args.by), indent=2, default=str))
            else:
                print(json.dumps(queue.reject(args.id, args.reason, "cli"), indent=2))
            return 0
        from .seeds import SeedPack, SecurityError
        try:
            pack = SeedPack(args.dir, trust_path=args.trust)
        except SecurityError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        bad = 0
        for r in pack.reports():
            print(f"{'OK  ' if r.ok else 'FAIL'} {r.seed_id} signer={r.signer}" + ("" if r.ok else " :: " + "; ".join(r.problems)))
            bad += not r.ok
        return 1 if bad else 0
    except ApprovalError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
