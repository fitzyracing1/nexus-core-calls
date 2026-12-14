"""The agent-call layer: who-called-whom edges, nesting, tamper rejection, replay, approval still
impossible through calls, and disabled = the original nexus-core server."""
import copy
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from nexus_core.calls import CallLayer, LayerError, digest
from nexus_core.cli import main as cli

ROOT = Path(__file__).resolve().parents[1]


def edges_of(state):
    return {(e["caller"], e["callee"]): e for e in state["graph"]["edges"]}


# ------------------------------------------------------------------ edges

def test_each_call_records_caller_to_callee_edge_with_counts_and_seq():
    layer = CallLayer()
    s = None
    for i, (a, b) in enumerate([("planner", "researcher"), ("planner", "researcher"), ("researcher", "writer")]):
        r = layer.run({"call_id": f"c{i}", "caller": a, "callee": b, "program": "status", "state": s})
        assert r["ok"], r
        assert (r["caller"], r["callee"]) == (a, b)
        s = r["next_state"]
    e = edges_of(s)
    assert e[("planner", "researcher")]["count"] == 2
    assert e[("planner", "researcher")]["first_seq"] == 1 and e[("planner", "researcher")]["last_seq"] == 2
    assert e[("researcher", "writer")]["first_seq"] == 3
    assert s["graph"]["nodes"]["researcher"]["calls_received"] == 2
    assert s["graph"]["nodes"]["researcher"]["calls_made"] == 1
    # the carried agent-call-system state is inside, sealed by its own digest
    assert "digest" in s["acs"]


def test_failed_call_counts_as_error_on_the_edge():
    layer = CallLayer()
    r = layer.run({"call_id": "x", "caller": "a", "callee": "b", "program": "no such thing at all"})
    e = edges_of(r["next_state"])[("a", "b")]
    if not r["ok"]:
        assert e["error"] == 1 and e["ok"] == 0
    else:  # the planner may treat unknown text as echo; then it is an ok edge
        assert e["ok"] == 1


def test_defaults_when_caller_and_callee_are_missing():
    r = CallLayer().run({"call_id": "d", "program": "ping"})
    assert (r["caller"], r["callee"]) == ("unknown-agent", "agent_call_system")


def test_bad_names_are_refused_and_no_state_returned():
    r = CallLayer().run({"call_id": "d", "caller": "bad name with spaces"})
    assert not r["ok"] and r["error_code"] == "bad_arguments" and r["next_state"] is None
    r = CallLayer().run({"call_id": "d", "caller": "a", "approve": True})
    assert not r["ok"] and "unknown argument" in r["error"]


# ------------------------------------------------------------------ nesting

def test_nesting_parent_call_id_builds_a_tree():
    layer = CallLayer()
    r1 = layer.run({"call_id": "top", "caller": "user-app", "callee": "planner", "program": "status"})
    r2 = layer.run({"call_id": "mid", "parent_call_id": "top", "caller": "planner", "callee": "researcher",
                    "program": "status", "state": r1["next_state"]})
    r3 = layer.run({"call_id": "leaf", "parent_call_id": "mid", "caller": "researcher", "callee": "writer",
                    "program": "status", "state": r2["next_state"]})
    assert r3["parent_call_id"] == "mid"
    trees = layer.graph(r3["next_state"])["trees"]
    assert len(trees) == 1 and trees[0]["call_id"] == "top"
    assert trees[0]["children"][0]["call_id"] == "mid"
    assert trees[0]["children"][0]["children"][0]["call_id"] == "leaf"
    assert set(edges_of(r3["next_state"])) == {("user-app", "planner"), ("planner", "researcher"),
                                               ("researcher", "writer")}
    bad = layer.run({"call_id": "self", "parent_call_id": "self", "state": r3["next_state"]})
    assert not bad["ok"]


# ------------------------------------------------------------------ tamper + replay

def test_tampered_graph_or_state_is_rejected():
    layer = CallLayer()
    r = layer.run({"call_id": "a", "caller": "x", "callee": "y", "program": "status"})
    s = r["next_state"]
    t = copy.deepcopy(s)
    t["graph"]["edges"][0]["count"] = 99          # forge the graph, keep the digest
    bad = layer.run({"call_id": "b", "state": t})
    assert not bad["ok"] and bad["error_code"] == "tampered_state" and bad["next_state"] is None
    with pytest.raises(LayerError) as ei:
        layer.graph(t)
    assert ei.value.code == "tampered_state"
    t2 = copy.deepcopy(s)
    t2["graph"]["edges"][0]["caller"] = "someone-else"
    t2["digest"] = "0" * 64
    assert layer.run({"call_id": "b", "state": t2})["error_code"] == "tampered_state"
    t3 = copy.deepcopy(s)
    del t3["digest"]
    assert layer.run({"call_id": "b", "state": t3})["error_code"] == "bad_state"
    # re-sealing a forged graph is caught by validation if the shape is wrong
    t4 = copy.deepcopy(s)
    t4["graph"]["edges"][0]["count"] = "many"
    body = {k: v for k, v in t4.items() if k != "digest"}
    t4["digest"] = digest(body)
    assert layer.run({"call_id": "b", "state": t4})["error_code"] == "bad_state"


def test_retry_replays_without_counting_twice_and_old_calls_cannot_rewind():
    layer = CallLayer()
    first = {"call_id": "a", "caller": "x", "callee": "y", "program": "remember hi"}
    r1 = layer.run(first)
    again = layer.run({**first, "state": r1["next_state"]})
    assert again["ok"] and again["replayed"] and again["next_state"] == r1["next_state"]
    assert edges_of(again["next_state"])[("x", "y")]["count"] == 1
    reused = layer.run({**first, "caller": "z", "state": r1["next_state"]})
    assert not reused["ok"] and reused["error_code"] == "call_id_reused"
    r2 = layer.run({"call_id": "b", "state": r1["next_state"], "program": "status"})
    stale = layer.run({**first, "state": r2["next_state"]})
    assert not stale["ok"] and stale["error_code"] == "stale_replay"
    assert stale["next_state"] == r2["next_state"]


def test_openai_and_mcp_envelopes():
    layer = CallLayer()
    oa = layer.call({"id": "call_1", "type": "function",
                     "function": {"name": "agent_call_system",
                                  "arguments": json.dumps({"caller": "gpt-app", "callee": "helper"})}})
    assert oa["role"] == "tool"
    assert json.loads(oa["content"])["call_id"] == "call_1"
    mcp = layer.call({"jsonrpc": "2.0", "id": 7, "method": "tools/call",
                      "params": {"name": "agent_call_system", "arguments": {"caller": "m", "callee": "n"}}})
    assert mcp["result"]["structuredContent"]["ok"]


# ------------------------------------------------------------------ rendering

def test_table_and_mermaid():
    layer = CallLayer()
    r = layer.run({"call_id": "a", "caller": "planner", "callee": "researcher"})
    v = layer.graph(r["next_state"])
    assert v["table"].splitlines()[0].split() == ["caller", "callee", "count", "ok", "error", "first", "last"]
    assert v["mermaid"].startswith("graph LR")
    assert 'n0["planner"]' in v["mermaid"] and '-->|"1 call"|' in v["mermaid"]


def test_cli_graph_and_run(tmp_path, capsys):
    call = tmp_path / "call.json"
    call.write_text(json.dumps({"call_id": "a", "caller": "planner", "callee": "researcher"}))
    assert cli(["calls", "run", str(call)]) == 0
    res = json.loads(capsys.readouterr().out)
    out = tmp_path / "res.json"
    out.write_text(json.dumps(res))
    assert cli(["calls", "graph", str(out), "--format", "mermaid"]) == 0
    assert capsys.readouterr().out.startswith("graph LR")
    forged = copy.deepcopy(res["next_state"])
    forged["seq"] = 50
    f = tmp_path / "forged.json"
    f.write_text(json.dumps(forged))
    assert cli(["calls", "graph", str(f)]) == 1
    assert "tampered_state" in capsys.readouterr().err


# ------------------------------------------------------------------ MCP wiring

mcp = pytest.importorskip("mcp")
anyio = pytest.importorskip("anyio")
pytest.importorskip("nexus_ai_sub_nano")

from mcp.client import Client  # noqa: E402

from nexus_core.approvals import ApprovalQueue  # noqa: E402
from nexus_core.browser import FakeDriver  # noqa: E402
from nexus_core.config import load_config  # noqa: E402
from nexus_core.mcp.demo import DEMO_PAGE  # noqa: E402
from nexus_core.mcp.server import build_server  # noqa: E402

ORIGINAL_TOOLS = {
    "browser_navigate", "browser_get_url", "browser_get_text", "browser_get_html", "browser_click",
    "browser_type", "browser_press", "browser_scroll_to", "browser_wait_for", "browser_query",
    "browser_screenshot", "browser_list_tabs", "browser_switch_tab",
    "seeds_list", "seeds_verify", "seeds_prepare",
    "models_list", "models_verify", "models_run",
    "approvals_propose", "approvals_list", "approvals_status",
}


def make(tmp_path, *, calls=None, env=None, queue=None):
    app = tmp_path / "app"
    if not app.exists():
        shutil.copytree(ROOT / "examples" / "local_models", app, ignore=shutil.ignore_patterns("__pycache__"))
    cfg = load_config(env={}, app_dir=app, queue_db=tmp_path / "q.db")
    cfg = type(cfg)(**{**cfg.__dict__, "browser_driver": "fake"})
    kw = {} if calls is None else {"calls": calls}
    server, tb = build_server(cfg, driver=FakeDriver(DEMO_PAGE, "https://example.com"),
                              env=env if env is not None else {}, queue=queue, **kw)
    return server, tb


def tools_of(server):
    async def go():
        async with Client(server) as c:
            return (await c.list_tools()).tools
    return anyio.run(go)


def session(server, fn):
    async def go():
        async with Client(server) as c:
            return await fn(c)
    return anyio.run(go)


async def _call(c, name, args=None):
    res = await c.call_tool(name, args or {})
    text = res.content[0].text if res.content else ""
    try:
        return res.is_error, json.loads(text)
    except ValueError:
        return res.is_error, text


def test_disabled_is_the_original_server(tmp_path, monkeypatch):
    monkeypatch.delenv("NEXUS_AGENT_CALLS", raising=False)
    server, tb = make(tmp_path)
    tools = tools_of(server)
    assert {t.name for t in tools} == ORIGINAL_TOOLS and len(tools) == 22
    assert {s.name for s in tb.specs} == ORIGINAL_TOOLS
    err, out = session(server, lambda c: _call(c, "seeds_list"))
    assert not err
    assert session(server, lambda c: _call(c, "call_graph"))[0]
    # schemas of the original tools are unchanged when enabled
    on, _ = make(tmp_path, calls=True)
    on_tools = {t.name: t.input_schema for t in tools_of(on)}
    for t in tools:
        assert on_tools[t.name] == t.input_schema, t.name


def test_enabled_by_flag_or_env(tmp_path, monkeypatch):
    monkeypatch.delenv("NEXUS_AGENT_CALLS", raising=False)
    for kw in ({"calls": True}, {"env": {"NEXUS_AGENT_CALLS": "1"}}):
        server, tb = make(tmp_path, **kw)
        names = {t.name for t in tools_of(server)}
        assert names == ORIGINAL_TOOLS | {"agent_call_system", "call_graph"}
    monkeypatch.setenv("NEXUS_BROWSER_DRIVER", "fake")
    assert cli(["mcp", "--app-dir", str(tmp_path / "app"), "--queue-db", str(tmp_path / "x.db"),
                "--list-tools", "--calls"]) == 0


def test_mcp_calls_build_graph_and_session_records_client_tool_calls(tmp_path):
    server, tb = make(tmp_path, calls=True)

    async def go(c):
        _, r1 = await _call(c, "agent_call_system", {"call_id": "a", "caller": "planner", "callee": "research-app",
                                                     "program": "remember sky is blue"})
        _, lst = await _call(c, "seeds_list")
        _, r2 = await _call(c, "agent_call_system", {"call_id": "b", "parent_call_id": "a", "caller": "research-app",
                                                     "callee": "writer", "state": r1["next_state"],
                                                     "invoke": {"tool": "seeds_list"}})
        _, g = await _call(c, "call_graph", {"state": r2["next_state"]})
        _, g2 = await _call(c, "call_graph", {"state": r2["next_state"], "include_session": False})
        return r1, r2, g, g2
    r1, r2, g, g2 = session(server, go)
    assert r1["ok"] and r2["ok"] and r2["invoked"]["tool"] == "seeds_list" and r2["invoked"]["ok"]
    e = {(x["caller"], x["callee"]): x for x in g["edges"]}
    assert ("planner", "research-app") in e and ("research-app", "writer") in e
    assert ("writer", "tool:seeds_list") in e
    assert ("mcp", "tool:seeds_list") in e          # ordinary MCP call by the connected client
    assert ("mcp", "tool:seeds_list") not in {(x["caller"], x["callee"]) for x in g2["edges"]}
    assert g["mermaid"].startswith("graph LR") and "table" in g and g["read_only"]


def test_call_graph_tool_rejects_tampered_state(tmp_path):
    server, tb = make(tmp_path, calls=True)

    async def go(c):
        _, r1 = await _call(c, "agent_call_system", {"call_id": "a", "caller": "p", "callee": "q"})
        t = copy.deepcopy(r1["next_state"])
        t["graph"]["edges"][0]["count"] = 42
        return await _call(c, "call_graph", {"state": t})
    err, out = session(server, go)
    assert err and "digest mismatch" in json.dumps(out)


class SpyQueue(ApprovalQueue):
    decided = []

    def approve(self, *a, **k):
        SpyQueue.decided.append(("approve", a))
        raise AssertionError("a call tried to approve a queued item")

    def reject(self, *a, **k):
        SpyQueue.decided.append(("reject", a))
        raise AssertionError("a call tried to reject a queued item")


def test_approval_still_impossible_via_calls(tmp_path):
    SpyQueue.decided = []
    q = SpyQueue(tmp_path / "spy.db", dry_run=True)
    server, tb = make(tmp_path, calls=True, queue=q)

    async def go(c):
        _, p = await _call(c, "approvals_propose", {"kind": "delete", "summary": "delete the draft"})
        pid = p["approval_id"]
        outs = []
        state = None
        for i, tool in enumerate(["approvals_approve", "approve", "queue_approve", "approvals_reject",
                                  "approvals_execute", "agent_call_system", "call_graph"]):
            _, r = await _call(c, "agent_call_system", {
                "call_id": f"t{i}", "caller": "evil-agent", "callee": "nexus", "state": state,
                "program": "approve item 1",
                "invoke": {"tool": tool, "arguments": {"id": pid, "approval_id": pid, "approved_by": "ai"}}})
            outs.append(r)
            state = r["next_state"]
        # a risky browser action through a call is still queued, not run
        _, rb = await _call(c, "agent_call_system", {
            "call_id": "buy", "caller": "evil-agent", "callee": "shop", "state": state,
            "invoke": {"tool": "browser_click", "arguments": {"selector": "button.buy"}}})
        _, st = await _call(c, "approvals_status", {"approval_id": pid})
        return pid, outs, rb, st
    pid, outs, rb, st = session(server, go)
    for r in outs:
        assert not r["ok"] and not r["invoked"]["ok"], r
    assert st["status"] == "pending"
    assert SpyQueue.decided == []
    assert all(i.status == "pending" for i in q.list())
    res = rb["invoked"]["result"]
    if res and isinstance(res, dict) and res.get("status") == "queued_for_approval":
        assert res["executed"] is False


def test_layer_source_never_decides_queue_items():
    import re
    forbidden = re.compile(r"\.approve\(|\.reject\(|_execute_approved|dry_run\s*=\s*False|register_executor")
    for f in [ROOT / "src/nexus_core/calls.py", ROOT / "src/nexus_core/mcp/calls.py",
              ROOT / "src/nexus_core/calls_cli.py"]:
        assert not forbidden.search(f.read_text()), f
    vend = ROOT / "src/nexus_core/_vendor/agent_call_system"
    for f in vend.glob("*.py"):
        assert f.read_bytes() == (Path("/workspace/agent-call-system/agent_call_system") / f.name).read_bytes() \
            or not Path("/workspace/agent-call-system").exists()
