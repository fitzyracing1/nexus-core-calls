"""Agent-call layer with a who-called-whom call graph, carried in sealed JSON state.

Built on agent-call-system (vendored unchanged under ``nexus_core/_vendor``), which runs a
whole System on an Agent inside one tool call. This layer wraps each such call with:

* ``caller``          who made the call (an agent or app name)
* ``callee``          who/what it called (an agent or app name; defaults to ``agent_call_system``)
* ``call_id``         unique id of the call
* ``parent_call_id``  the call this one was made inside, for nesting (A calls B calls C)
* ``invoke``          optional ``{"tool": <nexus-core MCP tool>, "arguments": {...}}``: the callee
                      agent/app uses a nexus-core tool inside this call.

The carried state holds the agent-call-system state plus the call graph and the recent call
records, all covered by one sha256 digest. Like agent-call-system, nothing is kept between
calls: the state goes in as an argument and comes back as ``next_state``.

SAFETY: ``invoke`` can only reach the tools the nexus-core MCP server already offers, through
the same toolbox functions, so the gated browser still queues risky actions and approval stays
human-only. The layer tools themselves cannot be invoked, and nothing here approves, rejects
or executes a queued item.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
import uuid
from typing import Any, Callable

from ._vendor.agent_call_system.call import run_arguments

__all__ = ["CallLayer", "LayerError", "CALL_TOOL", "GRAPH_TOOL", "LAYER_TOOLS", "render_table",
           "render_mermaid", "render"]

CALL_TOOL = "agent_call_system"
GRAPH_TOOL = "call_graph"
LAYER_TOOLS = frozenset({CALL_TOOL, GRAPH_TOOL})

STATE_FORMAT = "nexus-calls-state/1"
MAX_CALL_BYTES = 4 * 1024 * 1024
MAX_ID = 128
MAX_NAME = 64
MAX_EDGES = 1024
MAX_CALLS = 256
REPLAY_ENTRIES = 32
DEFAULT_CALLER = "unknown-agent"
DEFAULT_CALLEE = "agent_call_system"

_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:@/+-]{0,63}$")
_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:@/+-]{0,127}$")

CALL_ARGS = {"call_id", "program", "goal", "state", "caller", "callee", "parent_call_id", "invoke"}


class LayerError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


# ------------------------------------------------------------------ sealing

def canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def digest(obj: Any) -> str:
    return hashlib.sha256(canonical(obj).encode("utf-8")).hexdigest()


def seal(body: dict[str, Any]) -> dict[str, Any]:
    state = copy.deepcopy(body)
    state["digest"] = digest(body)
    return state


def boot_body() -> dict[str, Any]:
    return {"format": STATE_FORMAT, "seq": 0, "acs": None, "graph": {"nodes": {}, "edges": []},
            "calls": [], "log": []}


def _int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def validate_body(b: Any) -> str | None:
    if not isinstance(b, dict) or set(b) != {"format", "seq", "acs", "graph", "calls", "log"}:
        return "state body has missing or unknown fields"
    if b["format"] != STATE_FORMAT:
        return f"unsupported state format: {b['format']!r}"
    if not _int(b["seq"]) or b["seq"] < 0:
        return "state seq must be a non-negative integer"
    if b["acs"] is not None and not (isinstance(b["acs"], dict) and isinstance(b["acs"].get("digest"), str)):
        return "state acs must be null or an agent-call-system state"
    g = b["graph"]
    if not isinstance(g, dict) or set(g) != {"nodes", "edges"} or not isinstance(g["nodes"], dict) \
            or not isinstance(g["edges"], list):
        return "malformed call graph in state"
    if len(g["edges"]) > MAX_EDGES + 1:
        return "call graph too large"
    for n, info in g["nodes"].items():
        if not (isinstance(n, str) and isinstance(info, dict)
                and set(info) == {"calls_made", "calls_received", "first_seq", "last_seq"}
                and all(_int(v) and v >= 0 for v in info.values())):
            return "malformed node in call graph"
    for e in g["edges"]:
        if not (isinstance(e, dict) and set(e) == {"caller", "callee", "count", "ok", "error",
                                                   "first_seq", "last_seq"}
                and isinstance(e["caller"], str) and isinstance(e["callee"], str)
                and all(_int(e[k]) and e[k] >= 0 for k in ("count", "ok", "error", "first_seq", "last_seq"))):
            return "malformed edge in call graph"
    calls = b["calls"]
    if not isinstance(calls, list) or len(calls) > MAX_CALLS:
        return "state calls must be a list within limits"
    for c in calls:
        if not (isinstance(c, dict) and set(c) == {"seq", "call_id", "parent_call_id", "caller", "callee",
                                                   "tool", "ok", "replayed"}):
            return "malformed call record in state"
    log = b["log"]
    if not isinstance(log, list) or len(log) > REPLAY_ENTRIES:
        return "state log must be a list within limits"
    for e in log:
        if not (isinstance(e, dict) and set(e) == {"call_id", "request", "seq", "result"}
                and isinstance(e["call_id"], str) and isinstance(e["request"], str)
                and _int(e["seq"]) and isinstance(e["result"], dict)):
            return "malformed replay entry in state"
    return None


def open_state(state: Any) -> tuple[dict[str, Any], str]:
    """Verify and unpack a carried state. None means boot. Returns (body, digest-or-'boot')."""
    if state is None:
        return boot_body(), "boot"
    if not isinstance(state, dict) or "digest" not in state:
        raise LayerError("bad_state", "state must be null (boot) or a state object with a digest")
    given = state["digest"]
    body = {k: v for k, v in state.items() if k != "digest"}
    if not isinstance(given, str) or digest(body) != given:
        raise LayerError("tampered_state", "state digest mismatch: the carried state (including its call graph) "
                                          "was changed or corrupted")
    err = validate_body(body)
    if err:
        raise LayerError("bad_state", err)
    return body, given


# ------------------------------------------------------------------ envelopes

def detect_envelope(payload: Any) -> str:
    if isinstance(payload, dict):
        if payload.get("method") == "tools/call" or ("params" in payload and "jsonrpc" in payload):
            return "mcp"
        if "function" in payload or payload.get("type") == "function":
            return "openai"
    return "plain"


def unwrap(payload: Any) -> tuple[str, Any, Any, str | None]:
    env = detect_envelope(payload)
    if env == "mcp":
        params = payload.get("params")
        if not isinstance(params, dict):
            raise LayerError("bad_call", "MCP tools/call needs a params object")
        return env, params.get("arguments", {}), payload.get("id"), params.get("name")
    if env == "openai":
        fn = payload.get("function")
        if not isinstance(fn, dict):
            raise LayerError("bad_call", "tool call needs a function object")
        args = fn.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args) if args.strip() else {}
            except json.JSONDecodeError as exc:
                raise LayerError("bad_call", f"function.arguments is not valid JSON: {exc.msg}") from exc
        return env, args, payload.get("id"), fn.get("name")
    return env, payload, None, None


def wrap(env: str, result: dict[str, Any], env_id: Any) -> Any:
    if env == "openai":
        return {"role": "tool", "tool_call_id": env_id, "content": canonical(result)}
    if env == "mcp":
        return {"jsonrpc": "2.0", "id": env_id,
                "result": {"content": [{"type": "text", "text": canonical(result)}],
                           "structuredContent": result, "isError": not result["ok"]}}
    return result


# ------------------------------------------------------------------ validation of call fields

def _name(v: Any, field: str, default: str | None) -> str:
    if v is None or v == "":
        if default is None:
            raise LayerError("bad_arguments", f"{field} is required")
        return default
    if not isinstance(v, str) or not _NAME.match(v):
        raise LayerError("bad_arguments", f"{field} must be 1-{MAX_NAME} characters of letters, digits, _ . : @ / + -")
    return v


def _id(v: Any, field: str, required: bool) -> str | None:
    if isinstance(v, int) and not isinstance(v, bool):
        v = str(v)
    if v is None or v == "":
        if required:
            raise LayerError("bad_arguments", f"{field} is required (or use the envelope's tool call id)")
        return None
    if not isinstance(v, str) or not _ID.match(v):
        raise LayerError("bad_arguments", f"{field} must be 1-{MAX_ID} characters of letters, digits, _ . : @ / + -")
    return v


def _result(call_id: Any, ok: bool, **kw: Any) -> dict[str, Any]:
    base = {"system": "nexus-core-calls", "call_id": call_id, "caller": None, "callee": None,
            "parent_call_id": None, "ok": ok, "replayed": False, "seq": None, "output": "", "plan": [],
            "results": [], "invoked": None, "error": None, "error_code": None, "state_in": None,
            "next_state": None, "next_call": None}
    base.update(kw)
    return base


def _next_call(call_id: str, caller: str, callee: str, ns: dict[str, Any]) -> dict[str, Any]:
    return {"call_id": f"{call_id}+next", "caller": caller, "callee": callee, "parent_call_id": None,
            "program": "<next goal>", "state": ns}


# ------------------------------------------------------------------ the layer

Invoker = Callable[[str, dict[str, Any]], tuple[bool, Any]]


class CallLayer:
    """Runs agent calls and keeps the who-called-whom graph inside the carried state.

    ``invoke`` is an optional function ``(tool_name, arguments) -> (ok, result)`` that reaches
    nexus-core's tools (see ``nexus_core.calls_mcp.toolbox_invoker``). Without it, ``invoke``
    requests fail with ``invoke_unavailable``.
    """

    def __init__(self, invoke: Invoker | None = None, *, tools: set[str] | frozenset[str] | None = None) -> None:
        self._invoke = invoke
        self._tools = frozenset(tools) if tools is not None else None

    # ---------------------------------------------------------- public API
    def call(self, payload: Any) -> Any:
        """Run one call given bare arguments, an OpenAI tool call or an MCP tools/call."""
        env = detect_envelope(payload)
        env_id = payload.get("id") if isinstance(payload, dict) and env in ("mcp", "openai") else None
        try:
            if len(canonical(payload).encode("utf-8")) > MAX_CALL_BYTES:
                raise LayerError("too_large", "call payload too large")
            env, args, env_id, name = unwrap(payload)
            if name is not None and name != CALL_TOOL:
                raise LayerError("unknown_tool", f"unknown tool: {name!r}")
            result = self.run(args, env_id)
        except LayerError as exc:
            result = _result(None, False, error=exc.message, error_code=exc.code, output=exc.message)
        except (TypeError, ValueError) as exc:
            result = _result(None, False, error=f"unserializable call: {exc}", error_code="bad_call",
                             output=f"unserializable call: {exc}")
        return wrap(env, result, env_id)

    def graph(self, state: Any = None) -> dict[str, Any]:
        """Read-only: the call graph in a carried state, as data, a table and Mermaid."""
        body, d = open_state(state)
        g = body["graph"]
        return {"ok": True, "state": d, "seq": body["seq"], "nodes": copy.deepcopy(g["nodes"]),
                "edges": sorted(copy.deepcopy(g["edges"]), key=lambda e: (e["caller"], e["callee"])),
                "calls": copy.deepcopy(body["calls"]), "trees": call_trees(body["calls"]),
                "table": render_table(g), "mermaid": render_mermaid(g)}

    # ---------------------------------------------------------- one call
    def run(self, args: Any, env_id: Any = None) -> dict[str, Any]:
        call_id: str | None = None
        try:
            if not isinstance(args, dict):
                raise LayerError("bad_arguments", "arguments must be a JSON object")
            unknown = set(args) - CALL_ARGS
            if unknown:
                raise LayerError("bad_arguments", f"unknown argument(s): {', '.join(sorted(map(str, unknown)))}")
            call_id = _id(args.get("call_id", env_id), "call_id", required=True)
            caller = _name(args.get("caller"), "caller", DEFAULT_CALLER)
            callee = _name(args.get("callee"), "callee", DEFAULT_CALLEE)
            parent = _id(args.get("parent_call_id"), "parent_call_id", required=False)
            if parent is not None and parent == call_id:
                raise LayerError("bad_arguments", "parent_call_id cannot be the call's own call_id")
            invoke = args.get("invoke")
            if invoke is not None:
                if not (isinstance(invoke, dict) and set(invoke) <= {"tool", "arguments"}
                        and isinstance(invoke.get("tool"), str)):
                    raise LayerError("bad_arguments", 'invoke must be {"tool": name, "arguments": {...}}')
                if invoke.get("arguments") is not None and not isinstance(invoke.get("arguments"), dict):
                    raise LayerError("bad_arguments", "invoke.arguments must be an object")
            has_program = args.get("program", args.get("goal")) is not None
            body, input_digest = open_state(args.get("state"))
        except LayerError as exc:
            # Nothing ran and no state is returned: the caller keeps whatever it had.
            return _result(call_id, False, error=exc.message, error_code=exc.code, output=exc.message)

        program = args.get("program", args.get("goal"))
        request = digest({"program": program, "caller": caller, "callee": callee, "parent": parent,
                          "invoke": invoke, "has_program": has_program})
        current = seal(body)

        # Replay rules, same as agent-call-system:
        #  * the same call_id with the state this call PRODUCED returns the cached answer (no re-run,
        #    no second edge count);
        #  * the same call_id with a different request is refused;
        #  * the same call_id with an older state is refused (no rewind).
        for e in body["log"]:
            if e["call_id"] != call_id:
                continue
            if e["seq"] == body["seq"]:
                if e["request"] == request:
                    cached = copy.deepcopy(e["result"])
                    cached.update(replayed=True, state_in=input_digest, next_state=current,
                                  next_call=_next_call(call_id, caller, callee, current))
                    return cached
                code, msg = "call_id_reused", f"call_id {call_id!r} was already used with a different request"
            else:
                code, msg = "stale_replay", f"call_id {call_id!r} belongs to an earlier state; refusing to rewind"
            return _result(call_id, False, caller=caller, callee=callee, parent_call_id=parent, error=msg,
                           error_code=code, output=msg, seq=body["seq"], state_in=input_digest,
                           next_state=current, next_call=_next_call(call_id, caller, callee, current))

        nb = copy.deepcopy(body)
        seq = body["seq"] + 1
        ok, error, code = True, None, None
        output, plan, results, invoked = "", [], [], None

        # 1. the carried System on an Agent (agent-call-system), when a program is given or nothing is invoked
        if has_program or invoke is None:
            acs_args: dict[str, Any] = {"call_id": call_id, "state": body["acs"]}
            if has_program:
                acs_args["program"] = program
            acs = run_arguments(acs_args)
            output, plan, results = acs["output"], acs["plan"], acs["results"]
            if acs["next_state"] is not None:
                nb["acs"] = acs["next_state"]
            if not acs["ok"]:
                ok, error, code = False, acs["error"], acs["error_code"]

        # 2. the callee using a nexus-core tool
        if invoke is not None and ok:
            tool = invoke["tool"]
            targs = invoke.get("arguments") or {}
            invoked = {"tool": tool, "ok": False, "result": None, "error": None}
            if tool in LAYER_TOOLS:
                invoked["error"] = f"{tool} cannot be invoked from inside a call"
            elif self._invoke is None:
                invoked["error"] = "invoking nexus-core tools is not available here"
            elif self._tools is not None and tool not in self._tools:
                invoked["error"] = f"unknown tool: {tool}"
            else:
                try:
                    tok, tres = self._invoke(tool, dict(targs))
                    invoked.update(ok=bool(tok), result=tres)
                    if not tok:
                        invoked["error"] = tres if isinstance(tres, str) else json.dumps(tres, default=str)
                except Exception as exc:  # tool raised: recorded as a failed call
                    invoked["error"] = f"{type(exc).__name__}: {exc}"
            if not invoked["ok"]:
                ok, error = False, invoked["error"]
                code = "invoke_failed" if self._invoke is not None else "invoke_unavailable"

        # 3. record who called whom
        record_edge(nb["graph"], caller, callee, seq, ok)
        if invoke is not None:
            # the callee agent/app went on to call the tool: caller -> callee -> tool:<name>
            record_edge(nb["graph"], callee, f"tool:{invoke['tool']}", seq, bool(invoked and invoked["ok"]))
        nb["calls"] = (nb["calls"] + [{"seq": seq, "call_id": call_id, "parent_call_id": parent, "caller": caller,
                                       "callee": callee, "tool": invoke["tool"] if invoke else None,
                                       "ok": ok, "replayed": False}])[-MAX_CALLS:]
        nb["seq"] = seq
        res = _result(call_id, ok, caller=caller, callee=callee, parent_call_id=parent, seq=seq, output=output,
                      plan=plan, results=results, invoked=invoked, error=error, error_code=code,
                      state_in=input_digest)
        nb["log"] = (nb["log"] + [{"call_id": call_id, "request": request, "seq": seq,
                                   "result": copy.deepcopy(res)}])[-REPLAY_ENTRIES:]
        ns = seal(nb)
        res.update(next_state=ns, next_call=_next_call(call_id, caller, callee, ns))
        return res


def record_edge(graph: dict[str, Any], caller: str, callee: str, seq: int, ok: bool) -> None:
    nodes = graph["nodes"]
    for n, key in ((caller, "calls_made"), (callee, "calls_received")):
        info = nodes.get(n)
        if info is None:
            nodes[n] = {"calls_made": 0, "calls_received": 0, "first_seq": seq, "last_seq": seq}
            info = nodes[n]
        info[key] += 1
        info["last_seq"] = seq
    for e in graph["edges"]:
        if e["caller"] == caller and e["callee"] == callee:
            e["count"] += 1
            e["ok" if ok else "error"] += 1
            e["last_seq"] = seq
            return
    if len(graph["edges"]) < MAX_EDGES:
        graph["edges"].append({"caller": caller, "callee": callee, "count": 1, "ok": 1 if ok else 0,
                               "error": 0 if ok else 1, "first_seq": seq, "last_seq": seq})
        return
    other = next((e for e in graph["edges"] if e["caller"] == "(other)"), None)
    if other is None:
        graph["edges"].append({"caller": "(other)", "callee": "(other)", "count": 1, "ok": 1 if ok else 0,
                               "error": 0 if ok else 1, "first_seq": seq, "last_seq": seq})
    else:
        other["count"] += 1
        other["ok" if ok else "error"] += 1
        other["last_seq"] = seq


def call_trees(calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Recent calls arranged by parent_call_id, so nesting (A -> B -> C) is visible."""
    by_id: dict[str, dict[str, Any]] = {}
    order: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for c in calls:
        node = {k: c[k] for k in ("seq", "call_id", "caller", "callee", "tool", "ok")}
        node["children"] = []
        by_id[c["call_id"]] = node
        order.append((c, node))
    roots = []
    for c, node in order:
        p = c["parent_call_id"]
        if p is not None and p in by_id and by_id[p] is not node:
            by_id[p]["children"].append(node)
        else:
            roots.append(node)
    return roots


# ------------------------------------------------------------------ rendering

def render_table(graph: dict[str, Any]) -> str:
    edges = sorted(graph["edges"], key=lambda e: (-e["count"], e["caller"], e["callee"]))
    if not edges:
        return "(no calls recorded yet)"
    rows = [("caller", "callee", "count", "ok", "error", "first", "last")]
    rows += [(e["caller"], e["callee"], str(e["count"]), str(e["ok"]), str(e["error"]),
              str(e["first_seq"]), str(e["last_seq"])) for e in edges]
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    lines = ["  ".join(c.ljust(w) for c, w in zip(r, widths)).rstrip() for r in rows]
    lines.insert(1, "  ".join("-" * w for w in widths))
    return "\n".join(lines)


def render_mermaid(graph: dict[str, Any]) -> str:
    ids: dict[str, str] = {}
    edges = sorted(graph["edges"], key=lambda e: (e["first_seq"], e["caller"], e["callee"]))
    names: list[str] = []
    for e in edges:
        names += [e["caller"], e["callee"]]
    for n in names:
        if n not in ids:
            ids[n] = f"n{len(ids)}"
    lines = ["graph LR"]
    for n, i in ids.items():
        if n.startswith("tool:"):
            lines.append(f'  {i}[/"{_label(n)}"/]')
        else:
            lines.append(f'  {i}["{_label(n)}"]')
    for e in edges:
        label = f'{e["count"]} call{"s" if e["count"] != 1 else ""}'
        if e["error"]:
            label += f', {e["error"]} failed'
        lines.append(f'  {ids[e["caller"]]} -->|"{label}"| {ids[e["callee"]]}')
    return "\n".join(lines)


def _label(n: str) -> str:
    return n.replace('"', "'").replace("<", "&lt;").replace(">", "&gt;")


def render(view: dict[str, Any], fmt: str = "both") -> str:
    if fmt == "json":
        return json.dumps({k: view[k] for k in ("seq", "nodes", "edges", "calls", "trees")}, indent=2)
    if fmt == "table":
        return view["table"]
    if fmt == "mermaid":
        return view["mermaid"]
    fence = chr(96) * 3
    return view["table"] + "\n\n" + fence + "mermaid\n" + view["mermaid"] + "\n" + fence


def new_call_id() -> str:
    return "c-" + uuid.uuid4().hex[:12]

