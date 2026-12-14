"""One agent call: arguments in, result + next state out.

Accepts three shapes, so a real agent host can pass whatever it has:
  * bare arguments          {"call_id": ..., "program": ..., "state": ...}
  * an OpenAI tool call     {"id": "call_...", "type": "function",
                             "function": {"name": "agent_call_system", "arguments": "<json string>"}}
  * an MCP tools/call       {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                             "params": {"name": "agent_call_system", "arguments": {...}}}
and answers in the same shape.
"""

from __future__ import annotations

import copy
import hashlib
import json
from typing import Any

from . import TOOL_NAME, __version__
from .system import LIMITS, boot_body, execute, validate_body

MAX_CALL_BYTES = 1024 * 1024
MAX_PROGRAM_CHARS = 16 * 1024
MAX_CALL_ID = 128
BOOT = "boot"


class CallError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def digest(obj: Any) -> str:
    return hashlib.sha256(canonical(obj).encode("utf-8")).hexdigest()


def seal(body: dict[str, Any]) -> dict[str, Any]:
    """Return the state as carried: body plus its sha256 digest."""
    state = copy.deepcopy(body)
    state["digest"] = digest(body)
    return state


def open_state(state: Any) -> tuple[dict[str, Any], str]:
    """Verify and unpack a carried state. None means boot."""
    if state is None:
        body = boot_body()
        return body, BOOT
    if not isinstance(state, dict) or "digest" not in state:
        raise CallError("bad_state", "state must be null (boot) or a state object with a digest")
    given = state["digest"]
    body = {k: v for k, v in state.items() if k != "digest"}
    if not isinstance(given, str) or digest(body) != given:
        raise CallError("tampered_state", "state digest mismatch: the carried state was changed or corrupted")
    err = validate_body(body)
    if err:
        raise CallError("bad_state", err)
    return body, given


# ------------------------------------------------------------------ envelopes

def detect_envelope(payload: Any) -> str:
    if isinstance(payload, dict):
        if payload.get("method") == "tools/call" or ("params" in payload and "jsonrpc" in payload):
            return "mcp"
        if "function" in payload or payload.get("type") == "function":
            return "openai"
    return "plain"


def unwrap(payload: Any) -> tuple[str, Any, Any]:
    """Return (envelope, arguments, envelope id)."""
    env = detect_envelope(payload)
    if env == "mcp":
        params = payload.get("params")
        if not isinstance(params, dict):
            raise CallError("bad_call", "MCP tools/call needs a params object")
        if params.get("name") != TOOL_NAME:
            raise CallError("unknown_tool", f"unknown tool: {params.get('name')!r}")
        return env, params.get("arguments", {}), payload.get("id")
    if env == "openai":
        fn = payload.get("function")
        if not isinstance(fn, dict):
            raise CallError("bad_call", "tool call needs a function object")
        if fn.get("name") != TOOL_NAME:
            raise CallError("unknown_tool", f"unknown tool: {fn.get('name')!r}")
        args = fn.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args) if args.strip() else {}
            except json.JSONDecodeError as exc:
                raise CallError("bad_call", f"function.arguments is not valid JSON: {exc.msg}") from exc
        return env, args, payload.get("id")
    return env, payload, None


def wrap(env: str, result: dict[str, Any], env_id: Any) -> Any:
    if env == "openai":
        return {"role": "tool", "tool_call_id": env_id, "content": canonical(result)}
    if env == "mcp":
        return {"jsonrpc": "2.0", "id": env_id,
                "result": {"content": [{"type": "text", "text": canonical(result)}],
                           "structuredContent": result, "isError": not result["ok"]}}
    return result


# ------------------------------------------------------------------ arguments

def _normalize_program(args: dict[str, Any]) -> list[str]:
    prog = args.get("program", args.get("goal"))
    if prog is None:
        prog = ["status"]
    if isinstance(prog, str):
        prog = [prog]
    if not (isinstance(prog, list) and all(isinstance(p, str) for p in prog)):
        raise CallError("bad_arguments", "program must be a string or a list of strings")
    if sum(len(p) for p in prog) > MAX_PROGRAM_CHARS:
        raise CallError("bad_arguments", "program too long")
    return prog


def _call_id(args: dict[str, Any], env_id: Any) -> str:
    cid = args.get("call_id", env_id)
    if isinstance(cid, int) and not isinstance(cid, bool):
        cid = str(cid)
    if not isinstance(cid, str) or not cid.strip():
        raise CallError("bad_arguments", "call_id is required (or use the envelope's tool call id)")
    if len(cid) > MAX_CALL_ID:
        raise CallError("bad_arguments", "call_id too long")
    return cid


def _result(call_id: str | None, ok: bool, **kw: Any) -> dict[str, Any]:
    base = {"system": "agent-call-system", "version": __version__, "call_id": call_id,
            "ok": ok, "replayed": False, "seq": None, "output": "", "plan": [], "results": [],
            "error": None, "error_code": None, "state_in": None, "next_state": None, "next_call": None}
    base.update(kw)
    return base


def _next_call(call_id: str, next_state: dict[str, Any]) -> dict[str, Any]:
    """A template for the follow-up call: fill in program and give it a fresh call_id."""
    return {"call_id": f"{call_id}+next", "program": "<next goal>", "state": next_state}


# ------------------------------------------------------------------ the call

def run_arguments(args: Any, env_id: Any = None) -> dict[str, Any]:
    call_id: str | None = None
    try:
        if not isinstance(args, dict):
            raise CallError("bad_arguments", "arguments must be a JSON object")
        unknown = set(args) - {"call_id", "program", "goal", "state"}
        if unknown:
            raise CallError("bad_arguments", f"unknown argument(s): {', '.join(sorted(unknown))}")
        call_id = _call_id(args, env_id)
        program = _normalize_program(args)
        body, input_digest = open_state(args.get("state"))
    except CallError as exc:
        # Nothing ran and no state is returned: the caller keeps whatever it had.
        return _result(call_id, False, error=exc.message, error_code=exc.code, output=exc.message)

    request = digest({"program": program})
    # Idempotency / replay. The replay log travels inside the carried state.
    # A retry that re-sends the ORIGINAL input state (the caller never saw the
    # answer) simply re-runs: the call is a pure deterministic function, so it
    # returns the identical result and next_state. A retry that sends the state
    # the call PRODUCED finds its call_id in that state's log and gets the
    # cached answer back without running again.
    current = seal(body)
    for i, entry in enumerate(body["log"]):
        if entry["call_id"] != call_id:
            continue
        produced = dict(copy.deepcopy(entry["body"]))
        produced["seq"] = entry["seq"]
        produced["log"] = copy.deepcopy(body["log"][: i + 1])
        if digest(produced) == input_digest:
            if entry["request"] == request:
                return _result(call_id, entry["result"]["ok"], replayed=True, seq=entry["seq"],
                               output=entry["result"]["output"], plan=entry["result"]["plan"],
                               results=entry["result"]["results"], error=entry["result"]["error"],
                               error_code=entry["result"]["error_code"], state_in=input_digest,
                               next_state=current, next_call=_next_call(call_id, current))
            code = "call_id_reused"
            msg = f"call_id {call_id!r} was already used for this state with a different program"
        else:
            code = "stale_replay"
            msg = f"call_id {call_id!r} belongs to an earlier state; refusing to replay or rewind"
        return _result(call_id, False, error=msg, error_code=code, output=msg, seq=body["seq"],
                       state_in=input_digest, next_state=current, next_call=_next_call(call_id, current))

    out = execute(body, program, {"input_digest": input_digest})
    nb = out["body"]
    nb["seq"] = body["seq"] + 1
    res = {"ok": out["ok"], "output": out["output"], "plan": out["plan"], "results": out["results"],
           "error": out["error"], "error_code": "step_failed" if not out["ok"] else None}
    entry_body = {k: copy.deepcopy(v) for k, v in nb.items() if k != "log"}
    log = list(body["log"]) + [{"call_id": call_id, "request": request, "input": input_digest,
                                "seq": nb["seq"], "result": res, "body": entry_body}]
    nb["log"] = log[-LIMITS["replay_entries"]:]
    ns = seal(nb)
    return _result(call_id, out["ok"], seq=nb["seq"], output=out["output"], plan=out["plan"],
                   results=out["results"], error=out["error"], error_code=res["error_code"],
                   state_in=input_digest, next_state=ns, next_call=_next_call(call_id, ns),
                   bus_trace=out["trace"])


def _log_through(log: list[dict[str, Any]], call_id: str) -> list[dict[str, Any]]:
    for i, e in enumerate(log):
        if e["call_id"] == call_id:
            return copy.deepcopy(log[: i + 1])
    return copy.deepcopy(log)


def handle(payload: Any) -> Any:
    """Run one call given any supported envelope; answer in the same envelope."""
    env = detect_envelope(payload)
    env_id = payload.get("id") if isinstance(payload, dict) and env in ("mcp", "openai") else None
    try:
        if len(canonical(payload).encode("utf-8")) > MAX_CALL_BYTES:
            raise CallError("too_large", "call payload too large")
        env, args, env_id = unwrap(payload)
        result = run_arguments(args, env_id)
    except CallError as exc:
        result = _result(None, False, error=exc.message, error_code=exc.code, output=exc.message)
    except (TypeError, ValueError) as exc:
        result = _result(None, False, error=f"unserializable call: {exc}", error_code="bad_call",
                         output=f"unserializable call: {exc}")
    return wrap(env, result, env_id)


def loads_result(answer: Any) -> dict[str, Any]:
    """Get the plain result out of any answer envelope."""
    if isinstance(answer, dict) and answer.get("role") == "tool":
        return json.loads(answer["content"])
    if isinstance(answer, dict) and "result" in answer and "jsonrpc" in answer:
        return answer["result"]["structuredContent"]
    return answer

