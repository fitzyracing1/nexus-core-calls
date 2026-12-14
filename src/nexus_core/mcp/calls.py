"""Wiring the agent-call layer into nexus-core's MCP server (opt-in).

Enabled with ``nexus-core mcp --calls`` or ``NEXUS_AGENT_CALLS=1``. When enabled the server offers
two extra tools, ``agent_call_system`` and ``call_graph`` (read-only), and records ordinary tool
calls made by the connected MCP client in an in-process session graph (who = the MCP client's
name from ``initialize``, or ``mcp-client``). When disabled nothing here runs and the server is
exactly the original nexus-core server.

This module never approves, rejects or executes queued items: ``invoke`` goes through the same
toolbox functions the server already exposes.
"""
from __future__ import annotations

import inspect
import json
import os
from typing import Any, Optional

from ..calls import CALL_TOOL, GRAPH_TOOL, LAYER_TOOLS, CallLayer, LayerError, boot_body, record_edge, seal
from .tools import ToolFailure, Toolbox, finish, redact

CALLS_ENV = "NEXUS_AGENT_CALLS"
DEFAULT_CLIENT = "mcp-client"


def calls_enabled(flag: bool = False, env: Any = None) -> bool:
    env = os.environ if env is None else env
    return bool(flag) or str(env.get(CALLS_ENV, "")).strip().lower() in ("1", "true", "yes", "on")


def toolbox_invoker(tb: Toolbox):
    """Invoke one of the toolbox's own tools exactly as the MCP server would (redacted, capped)."""
    specs = {s.name: s for s in tb.specs if s.name not in LAYER_TOOLS}

    def invoke(name: str, args: dict[str, Any]) -> tuple[bool, Any]:
        spec = specs.get(name)
        if spec is None:
            return False, f"unknown tool: {name}"
        try:
            inspect.signature(spec.fn).bind(**args)
        except TypeError as exc:
            return False, f"bad arguments for {name}: {exc}"
        try:
            return True, finish(spec.fn(**args), tb.env)
        except ToolFailure as exc:
            return False, redact(str(exc), tb.env)
        except Exception as exc:
            return False, redact(f"{type(exc).__name__}: {exc}", tb.env)
    return invoke, frozenset(specs)


class SessionGraph:
    """Ordinary MCP tool calls seen by this server process (not carried in any state)."""

    def __init__(self) -> None:
        self.graph: dict[str, Any] = {"nodes": {}, "edges": []}
        self.seq = 0

    def record(self, caller: str, tool: str, ok: bool) -> None:
        self.seq += 1
        record_edge(self.graph, caller, f"tool:{tool}", self.seq, ok)


try:  # pragma: no cover - only when the MCP SDK is installed
    from mcp.server.mcpserver import Context
except ImportError:  # pragma: no cover
    Context = Any  # type: ignore[assignment,misc]


def client_name_from_ctx(ctx: Any) -> str:
    """The MCP client's self-reported name from initialize (cleaned), else 'mcp-client'."""
    try:
        cp = ctx.request_context.session.client_params
        name = getattr(getattr(cp, "client_info", None), "name", None)
        if isinstance(name, str) and name.strip():
            clean = "".join(ch for ch in name.strip() if ch.isalnum() or ch in "_.:@/+-")[:64]
            if clean and clean[0].isalnum():
                return clean
    except Exception:
        pass
    return DEFAULT_CLIENT


def make_layer(tb: Toolbox) -> CallLayer:
    invoke, tools = toolbox_invoker(tb)
    return CallLayer(invoke, tools=tools)


# ------------------------------------------------------------------ tool functions

def _call_fn(layer: CallLayer):
    def agent_call_system(call_id: str, program: Optional[str | list[str]] = None,
                          state: Optional[dict] = None, caller: Optional[str] = None,
                          callee: Optional[str] = None, parent_call_id: Optional[str] = None,
                          invoke: Optional[dict] = None) -> dict:
        """Run one agent call (agent-call-system) and record who called whom.

        Arguments: call_id (unique per call, reuse only to retry), caller and callee (agent/app
        names), parent_call_id (the call this one runs inside, for nesting), program (System on an
        Agent goal language), state (the previous next_state, null to boot), and optional invoke
        {"tool": <nexus-core tool>, "arguments": {...}} so the callee can use a nexus-core tool.
        Invoked tools keep every nexus-core rule: risky browser actions are QUEUED, and nothing can
        approve, reject or run a queued item. Returns next_state; pass it back on the next call.
        A changed (tampered) state is rejected.
        """
        args: dict[str, Any] = {"call_id": call_id, "state": state}
        for k, v in (("program", program), ("caller", caller), ("callee", callee),
                     ("parent_call_id", parent_call_id), ("invoke", invoke)):
            if v is not None:
                args[k] = v
        return layer.run(args)
    return agent_call_system


def _graph_fn(layer: CallLayer, session: SessionGraph):
    def call_graph(state: Optional[dict] = None, include_session: bool = True) -> dict:
        """Read-only: print the who-called-whom call graph as a table and as Mermaid (graph LR).

        Pass the latest next_state from agent_call_system as state to see the carried graph.
        With include_session (default) the ordinary MCP tool calls this server has seen since it
        started are merged in. Changes nothing.
        """
        return graph_view(layer, state, session if include_session else None)
    return call_graph


def graph_view(layer: CallLayer, state: Any, session: Optional[SessionGraph]) -> dict[str, Any]:
    from ..calls import render_mermaid, render_table
    view = layer.graph(state)
    view["session_edges"] = []
    if session is not None and session.graph["edges"]:
        merged = {"nodes": dict(view["nodes"]), "edges": [dict(e) for e in view["edges"]]}
        base = view["seq"]
        for e in session.graph["edges"]:
            found = next((m for m in merged["edges"] if m["caller"] == e["caller"] and m["callee"] == e["callee"]),
                         None)
            if found is None:
                merged["edges"].append({**e, "first_seq": base + e["first_seq"], "last_seq": base + e["last_seq"]})
            else:
                for k in ("count", "ok", "error"):
                    found[k] += e[k]
        for n, info in session.graph["nodes"].items():
            merged["nodes"].setdefault(n, info)
        view["session_edges"] = [dict(e) for e in session.graph["edges"]]
        view["table"] = render_table(merged)
        view["mermaid"] = render_mermaid(merged)
        view["edges"] = sorted(merged["edges"], key=lambda e: (e["caller"], e["callee"]))
        view["nodes"] = merged["nodes"]
    view["read_only"] = True
    return view


def install(server: Any, tb: Toolbox, wrap: Any) -> SessionGraph:
    """Add the layer tools to a built MCP server and record ordinary tool calls. Returns the session graph."""
    from .tools import ToolSpec
    layer = make_layer(tb)
    session = SessionGraph()
    tb.__dict__["_calls_session"] = session

    # record ordinary tool calls by the connected client (the tools themselves are unchanged)
    original = list(tb.specs)
    for spec in original:
        server.remove_tool(spec.name) if hasattr(server, "remove_tool") else None
    for spec in original:
        server.add_tool(wrap(tb, _recording(spec, session)), name=spec.name,
                        description=spec.description)

    call_spec = ToolSpec(CALL_TOOL, " ".join(_call_fn(layer).__doc__.split()), frozenset({"local-compute"}),
                         _call_fn(layer))
    graph_spec = ToolSpec(GRAPH_TOOL, " ".join(_graph_fn(layer, session).__doc__.split()),
                          frozenset({"read"}), _graph_fn(layer, session))
    for spec in (call_spec, graph_spec):
        server.add_tool(wrap(tb, spec.fn), name=spec.name, description=spec.description)
        tb.specs.append(spec)
    return session


def _recording(spec: Any, session: SessionGraph):
    """Same tool, same signature and schema, plus a caller -> tool:<name> edge in the session graph.

    The SDK injects a parameter annotated with Context and leaves it out of the input schema."""
    fn = spec.fn
    sig = inspect.signature(fn)
    if inspect.iscoroutinefunction(fn) or any(p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
                                              for p in sig.parameters.values()):  # pragma: no cover
        return fn
    ctx_name = "ncc_ctx"
    while ctx_name in sig.parameters:
        ctx_name += "_"

    def recorded(*args: Any, **kwargs: Any) -> Any:
        ctx = kwargs.pop(ctx_name, None)
        ok = True
        try:
            out = fn(*args, **kwargs)
        except Exception:
            ok = False
            raise
        finally:
            if spec.name not in LAYER_TOOLS:
                session.record(client_name_from_ctx(ctx), spec.name, ok)
        return out
    params = list(sig.parameters.values()) + [inspect.Parameter(
        ctx_name, inspect.Parameter.KEYWORD_ONLY, annotation=Context, default=None)]
    recorded.__signature__ = sig.replace(parameters=params)  # type: ignore[attr-defined]
    recorded.__annotations__ = {**getattr(fn, "__annotations__", {}), ctx_name: Context}
    recorded.__name__ = getattr(fn, "__name__", spec.name)
    recorded.__doc__ = fn.__doc__
    return recorded


def empty_state() -> dict[str, Any]:
    return seal(boot_body())


def graph_from_file(path: str) -> dict[str, Any]:
    """Load a state (or a result containing next_state) from a JSON file, or '-' for stdin."""
    import sys
    text = sys.stdin.read() if path == "-" else open(path, encoding="utf-8").read()
    doc = json.loads(text)
    if isinstance(doc, dict) and "next_state" in doc and "digest" not in doc:
        doc = doc["next_state"]
    if isinstance(doc, dict) and isinstance(doc.get("result"), dict) and "structuredContent" in doc["result"]:
        doc = doc["result"]["structuredContent"].get("next_state")
    return doc


__all__ = ["calls_enabled", "install", "make_layer", "toolbox_invoker", "SessionGraph", "LayerError"]

