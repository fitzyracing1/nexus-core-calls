"""End-to-end demo: boot, chain calls, retry, tamper, roll back, envelopes, MCP."""

from __future__ import annotations

import copy
import json
from typing import Any, TextIO

from .call import canonical, digest, handle, loads_result
from .serve import handle_rpc


def run_demo(out: TextIO) -> int:
    checks = 0
    failed = 0

    def check(cond: bool, label: str) -> None:
        nonlocal checks, failed
        checks += 1
        if not cond:
            failed += 1
        out.write(f"  [{'ok' if cond else 'FAIL'}] {label}\n")

    def show(tag: str, res: dict[str, Any]) -> None:
        ns = res["next_state"]
        d = ns["digest"][:12] if ns else "-"
        flag = " replayed" if res["replayed"] else ""
        err = f" error={res['error_code']}" if res["error_code"] else ""
        text = res["output"].replace("\n", " | ")
        out.write(f"{tag}: ok={res['ok']} seq={res['seq']}{flag}{err} next_state={d}\n")
        if text:
            for line in res["output"].splitlines():
                out.write(f"    > {line}\n")

    out.write("agent-call-system demo: a whole System on an Agent, carried by one tool call at a time\n\n")
    out.write("== boot + chain ==\n")
    r1 = handle({"call_id": "c1", "program": "remember the sky is blue then echo hello from an agent call"})
    show("call c1 (boot)", r1)
    check(r1["ok"] and r1["state_in"] == "boot" and r1["seq"] == 1, "first call boots a fresh system")

    r2 = handle({"call_id": "c2", "program": "recall sky", "state": r1["next_state"]})
    show("call c2 (carries c1 state)", r2)
    check(r2["output"] == "the sky is blue", "memory written in c1 is read back in c2")

    r3 = handle({"call_id": "c3", "state": r2["next_state"], "program": [
        "skill def greet = echo hello $1; remember greeted $1",
        "run greet joshua",
        "write buy milk to notes/todo.txt then read notes/todo.txt"]})
    show("call c3 (define skill, run it, carried files)", r3)
    check(r3["ok"] and "hello joshua" in r3["output"] and "buy milk" in r3["output"], "skills and files run inside the call")

    r4 = handle({"call_id": "c4", "program": "run greet world then recall greeted then list skills",
                 "state": r3["next_state"]})
    show("call c4", r4)
    check("greeted joshua" in r4["output"] and "greeted world" in r4["output"] and "greet" in r4["output"],
          "user skill defined in c3 is still there in c4")
    state = r4["next_state"]

    out.write("\n== idempotency / replay (call id) ==\n")
    again = handle({"call_id": "c4", "program": "run greet world then recall greeted then list skills",
                    "state": r3["next_state"]})
    show("retry c4 with its original input state", again)
    check(again["next_state"] == state and again["output"] == r4["output"],
          "retry with the input state re-runs deterministically to the identical next_state")
    again2 = handle({"call_id": "c4", "program": "run greet world then recall greeted then list skills",
                     "state": state})
    show("retry c4 with the state it produced", again2)
    check(again2["replayed"] and again2["next_state"] == state, "retry with the produced state returns the cached answer")
    reuse = handle({"call_id": "c4", "program": "echo something else", "state": state})
    show("c4 reused with a different program", reuse)
    check(reuse["error_code"] == "call_id_reused", "same call id, different program is refused")
    stale = handle({"call_id": "c2", "program": "recall sky", "state": state})
    show("old call c2 replayed against the latest state", stale)
    check(stale["error_code"] == "stale_replay" and stale["next_state"] == state, "stale replay refused, state unchanged")

    out.write("\n== integrity + atomicity ==\n")
    tampered = copy.deepcopy(state)
    tampered["facts"].append({"text": "injected fact", "tags": []})
    t = handle({"call_id": "c5", "program": "recall injected", "state": tampered})
    show("call c5 with a tampered state", t)
    check(t["error_code"] == "tampered_state" and t["next_state"] is None, "changed carried state is rejected by its digest")
    f = handle({"call_id": "c5", "program": "remember half done then read ../etc/passwd", "state": state})
    show("call c5 with a failing step", f)
    check(f["error_code"] == "step_failed" and len(f["next_state"]["facts"]) == len(state["facts"]),
          "a failed step rolls back the whole call; seq still advances")
    state = f["next_state"]

    out.write("\n== envelopes a real agent host sends ==\n")
    oa = handle({"id": "call_openai_1", "type": "function", "function": {
        "name": "agent_call_system", "arguments": json.dumps({"program": "status", "state": state})}})
    out.write(f"openai tool message: role={oa['role']} tool_call_id={oa['tool_call_id']}\n")
    oar = loads_result(oa)
    show("  decoded", oar)
    check(oar["ok"] and oar["call_id"] == "call_openai_1", "OpenAI tool call answered as a tool message")
    mc = handle_rpc({"jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": {
        "name": "agent_call_system", "arguments": {"program": "recall sky", "state": oar["next_state"]}}})
    mcr = loads_result(mc)
    out.write(f"mcp tools/call response: id={mc['id']} isError={mc['result']['isError']}\n")
    show("  decoded", mcr)
    check(mcr["output"] == "the sky is blue", "MCP tools/call carries the chain forward")

    out.write("\n== carried size ==\n")
    out.write(f"latest next_state: {len(canonical(mcr['next_state']).encode())} bytes, "
              f"digest {mcr['next_state']['digest'][:16]}\n")
    check(digest({k: v for k, v in mcr["next_state"].items() if k != "digest"}) == mcr["next_state"]["digest"],
          "next_state digest verifies")

    out.write(f"\n{checks - failed}/{checks} checks passed\n")
    return 0 if failed == 0 else 1

