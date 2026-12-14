"""``nexus-core mcp`` / ``python -m nexus_core.mcp``: start the stdio MCP server."""
import argparse
import json
import sys

from ..config import ConfigError, load_config


def add_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", help="JSON config file (or set NEXUS_CORE_CONFIG)")
    p.add_argument("--app-dir", help="folder with trust.json, uasp.lock and .uasp/seeds (or NEXUS_APP_DIR)")
    p.add_argument("--trust", help="trust.json path (or NEXUS_TRUST_PATH)")
    p.add_argument("--queue-db", help="approval queue SQLite file (or NEXUS_QUEUE_DB)")
    p.add_argument("--bridge-url", help="nexus-ai bridge URL (or NEXUS_BRIDGE_URL)")
    p.add_argument("--list-tools", action="store_true", help="print the tools this config would offer, then exit")
    p.add_argument("--calls", action="store_true",
                   help="enable the agent-call layer: agent_call_system + call_graph tools (or NEXUS_AGENT_CALLS=1)")
    p.add_argument("--print-config", action="store_true", help="print the resolved config, then exit")


def run(args: argparse.Namespace) -> int:
    try:
        config = load_config(args.config, app_dir=args.app_dir, trust_path=args.trust,
                             queue_db=args.queue_db, bridge_url=args.bridge_url)
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.print_config:
        print(json.dumps(config.public(), indent=2))
        return 0
    try:
        from . import server
    except ImportError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.list_tools:
        _, tb = server.build_server(config, calls=getattr(args, "calls", False))
        for spec in tb.specs:
            print(f"{spec.name}\t[{', '.join(sorted(spec.effects))}]")
        return 0
    server.run_stdio(config, calls=getattr(args, "calls", False))
    return 0


def main(argv: "list[str] | None" = None) -> int:
    p = argparse.ArgumentParser(prog="python -m nexus_core.mcp", description=__doc__)
    add_arguments(p)
    return run(p.parse_args(argv))
