"""The system carried by one agent call: memory + skills, connectors, bus.

System on an Agent keeps these parts in a long-lived process (files on disk,
objects in memory). Here they are plain JSON that arrives inside the call's
arguments and leaves inside its return value. Nothing is kept between calls.
"""

from __future__ import annotations

import copy
import posixpath
import re
from typing import Any

from .planner import Planner, Step, split_clauses

STATE_FORMAT = "agent-call-state/1"

LIMITS = {
    "facts": 512,
    "fact_chars": 2048,
    "files": 128,
    "file_chars": 32 * 1024,
    "user_skills": 64,
    "skill_steps": 16,
    "steps_per_call": 64,
    "skill_depth": 4,
    "replay_entries": 32,
    "output_chars": 16 * 1024,
}

BUILTIN_SKILLS = {
    "echo": "Send text through the echo (mock) connector.",
    "remember": "Store a fact in long-term memory.",
    "recall": "Look up facts in long-term memory.",
    "read_file": "Read a file through the file connector.",
    "write_file": "Write a file through the file connector.",
}
CONNECTORS = {"echo": "mock", "file": "carried-files"}

_SKILL_NAME = re.compile(r"^[a-z0-9_-]{1,32}$")


class StepError(Exception):
    """A plan step failed; the whole call's changes are rolled back."""


def boot_body() -> dict[str, Any]:
    return {"format": STATE_FORMAT, "seq": 0, "facts": [], "skills": {}, "files": {}, "log": []}


def _is_str_list(v: Any) -> bool:
    return isinstance(v, list) and all(isinstance(x, str) for x in v)


def validate_body(body: Any) -> str | None:
    """Return an error string if body is not a well-formed state body."""
    if not isinstance(body, dict):
        return "state body must be an object"
    if set(body) != {"format", "seq", "facts", "skills", "files", "log"}:
        return "state body has missing or unknown fields"
    if body["format"] != STATE_FORMAT:
        return f"unsupported state format: {body['format']!r}"
    if not isinstance(body["seq"], int) or isinstance(body["seq"], bool) or body["seq"] < 0:
        return "state seq must be a non-negative integer"
    facts = body["facts"]
    if not isinstance(facts, list) or len(facts) > LIMITS["facts"]:
        return "state facts must be a list within limits"
    for f in facts:
        if not (isinstance(f, dict) and set(f) == {"text", "tags"} and isinstance(f["text"], str)
                and _is_str_list(f["tags"])):
            return "malformed fact in state"
        if len(f["text"]) > LIMITS["fact_chars"]:
            return "fact too long in state"
    skills = body["skills"]
    if not isinstance(skills, dict) or len(skills) > LIMITS["user_skills"]:
        return "state skills must be an object within limits"
    for name, steps in skills.items():
        if not (isinstance(name, str) and _SKILL_NAME.match(name) and _is_str_list(steps)
                and 0 < len(steps) <= LIMITS["skill_steps"]):
            return "malformed skill in state"
    files = body["files"]
    if not isinstance(files, dict) or len(files) > LIMITS["files"]:
        return "state files must be an object within limits"
    for path, content in files.items():
        if not (isinstance(path, str) and isinstance(content, str)):
            return "malformed file in state"
        if safe_path(path) != path or len(content) > LIMITS["file_chars"]:
            return "unsafe or oversized file in state"
    log = body["log"]
    if not isinstance(log, list) or len(log) > LIMITS["replay_entries"]:
        return "state log must be a list within limits"
    for e in log:
        if not (isinstance(e, dict) and set(e) == {"call_id", "request", "input", "seq", "result", "body"}):
            return "malformed replay entry in state"
        if not all(isinstance(e[k], str) for k in ("call_id", "request", "input")):
            return "malformed replay entry in state"
        if not isinstance(e["seq"], int) or isinstance(e["seq"], bool) or not isinstance(e["result"], dict):
            return "malformed replay entry in state"
        inner = dict(e["body"]) if isinstance(e["body"], dict) else None
        if inner is None or "log" in inner:
            return "malformed replay entry in state"
        inner["log"] = []
        if validate_body(inner):
            return "malformed replay entry in state"
    return None


def safe_path(path: str) -> str | None:
    """Normalize a carried-file path; None if it escapes the carried filesystem."""
    p = path.strip().strip("\"'")
    if not p or p.startswith("/") or "\\" in p or "\x00" in p:
        return None
    norm = posixpath.normpath(p)
    if norm in (".", "..") or norm.startswith("../") or norm.endswith("/.."):
        return None
    if len(norm) > 128:
        return None
    return norm


class EchoConnector:
    name, kind = "echo", "mock"

    def send(self, payload: Any) -> str:
        return str(payload)


class CarriedFileConnector:
    """File connector whose files live inside the carried state."""

    name, kind = "file", "carried-files"

    def __init__(self, files: dict[str, str]) -> None:
        self.files = files

    def read(self, path: str) -> str:
        p = safe_path(path)
        if p is None:
            raise StepError(f"path escapes file connector root: {path}")
        if p not in self.files:
            raise StepError(f"[Errno 2] No such file or directory: '{p}'")
        return self.files[p]

    def write(self, path: str, content: str) -> str:
        p = safe_path(path)
        if p is None:
            raise StepError(f"path escapes file connector root: {path}")
        if len(content) > LIMITS["file_chars"]:
            raise StepError("file too large")
        if p not in self.files and len(self.files) >= LIMITS["files"]:
            raise StepError("too many files")
        self.files[p] = content
        return p


def skill_names(body: dict[str, Any]) -> list[str]:
    return sorted(set(BUILTIN_SKILLS) | set(body["skills"]))


class Bus:
    """Routes plan steps to memory, skills and connectors inside one call."""

    def __init__(self, body: dict[str, Any], call_info: dict[str, Any]) -> None:
        self.body = body
        self.info = call_info
        self.echo = EchoConnector()
        self.files = CarriedFileConnector(body["files"])
        self.planner = Planner()
        self.steps_run = 0
        self.trace: list[dict[str, Any]] = []

    def dispatch(self, step: Step, depth: int = 0) -> str:
        self.steps_run += 1
        if self.steps_run > LIMITS["steps_per_call"]:
            raise StepError("too many steps in one call")
        a, args = step.action, step.args
        self.trace.append({"action": a, "args": args})
        if a == "memory.remember":
            return self._remember(str(args.get("fact", "")))
        if a == "memory.recall":
            return self._recall(str(args.get("query", "")))
        if a == "connector.send" and args.get("connector") == "echo":
            return self.echo.send(args.get("payload", ""))
        if a == "connector.call" and args.get("connector") == "file":
            if args.get("method") == "read":
                return self.files.read(str(args.get("path", "")))
            if args.get("method") == "write":
                return self.files.write(str(args.get("path", "")), str(args.get("content", "")))
            raise StepError(f"unknown file method: {args.get('method')}")
        if a == "system.list_skills":
            return "\n".join(skill_names(self.body))
        if a == "system.list_connectors":
            return "\n".join(f"{n} ({k})" for n, k in sorted(CONNECTORS.items()))
        if a == "system.noop":
            return ""
        if a in ("system.status", "system.ping", "system.help"):
            return self._status(a)
        if a == "skill.def":
            return self._skill_def(args["name"], args["body"])
        if a == "skill.show":
            return self._skill_show(args["name"])
        if a == "skill.del":
            name = args["name"]
            if name not in self.body["skills"]:
                raise StepError(f"unknown user skill: {name}")
            del self.body["skills"][name]
            return f"deleted skill {name}"
        if a == "skill.run":
            return self._skill_run(args, depth)
        raise StepError(f"unknown action: {a}")

    def _remember(self, text: str) -> str:
        text = text.strip()
        if not text:
            return ""
        if len(text) > LIMITS["fact_chars"]:
            raise StepError("fact too long")
        if len(self.body["facts"]) >= LIMITS["facts"]:
            raise StepError("memory full")
        self.body["facts"].append({"text": text, "tags": []})
        return text

    def _recall(self, query: str) -> str:
        needle = query.strip().lower()
        hits = [f["text"] for f in self.body["facts"]
                if not needle or needle in " ".join((f["text"], *f["tags"])).lower()]
        return "\n".join(hits)

    def _skill_def(self, name: str, body_text: str) -> str:
        if not _SKILL_NAME.match(name):
            raise StepError(f"invalid skill name: {name}")
        if name in BUILTIN_SKILLS:
            raise StepError(f"cannot redefine built-in skill: {name}")
        steps = [s.strip() for s in body_text.split(";") if s.strip()]
        if not steps or len(steps) > LIMITS["skill_steps"]:
            raise StepError("skill must have 1..%d steps" % LIMITS["skill_steps"])
        for s in steps:
            if re.match(r"^skill\s+(def|del|delete)\b", s, re.IGNORECASE):
                raise StepError("skill def/del are refused inside skills")
        if name not in self.body["skills"] and len(self.body["skills"]) >= LIMITS["user_skills"]:
            raise StepError("too many skills")
        self.body["skills"][name] = steps
        return f"defined skill {name} ({len(steps)} step{'s' if len(steps) != 1 else ''})"

    def _skill_show(self, name: str) -> str:
        if name in self.body["skills"]:
            return "; ".join(self.body["skills"][name])
        if name in BUILTIN_SKILLS:
            return BUILTIN_SKILLS[name]
        raise StepError(f"unknown skill: {name}")

    def _skill_run(self, args: dict[str, Any], depth: int) -> str:
        name = str(args.get("name", "")).lower()
        text = str(args.get("text", ""))
        if name == "echo":
            return self.echo.send(text)
        if name == "remember":
            return self._remember(text)
        if name == "recall":
            return self._recall(text)
        if name == "read_file":
            return self.files.read(text)
        if name == "write_file":
            raise StepError("use 'write <content> to <path>' for the file connector")
        if name in self.body["skills"]:
            if depth + 1 > LIMITS["skill_depth"]:
                raise StepError("skill nesting too deep")
            argv = text.split()
            outputs = []
            names = skill_names(self.body)
            for raw in self.body["skills"][name]:
                line = _substitute(raw, argv, text)
                for clause in split_clauses(line):
                    outputs.append(self.dispatch(self.planner.parse_clause(clause, names), depth + 1))
            return "\n".join(o for o in outputs if o != "")
        raise StepError(f"unknown skill: {name}")

    def _status(self, action: str) -> str:
        which = action.split(".", 1)[1]
        if which == "ping":
            return "pong"
        if which == "help":
            return ("echo <text> | remember <fact> | recall <query> | read <path> | "
                    "write <content> to <path> | list skills | list connectors | "
                    "skill def <name> = <step>; <step> | skill show <name> | skill del <name> | "
                    "run <skill> [args] | status | ping   (join steps with 'then')")
        b = self.body
        return (f"seq={b['seq']} facts={len(b['facts'])} user_skills={len(b['skills'])} "
                f"files={len(b['files'])} replay_entries={len(b['log'])} "
                f"input_state={self.info['input_digest'][:12]}")


def _substitute(line: str, argv: list[str], rest: str) -> str:
    def rep(m: re.Match[str]) -> str:
        tok = m.group(0)
        if tok == "$*":
            return rest
        i = int(tok[1])
        return argv[i - 1] if 0 < i <= len(argv) else ""
    return re.sub(r"\$(?:[1-9]|\*)", rep, line)


def execute(body: dict[str, Any], program: list[str], call_info: dict[str, Any]) -> dict[str, Any]:
    """Run the program against a copy of body. Atomic: a failed step rolls back."""
    work = copy.deepcopy(body)
    bus = Bus(work, call_info)
    planner = Planner()
    plan: list[dict[str, Any]] = []
    results: list[dict[str, Any]] = []
    ok, error = True, None
    for goal in program:
        p = planner.plan(goal, skill_names(work))
        for step in p.steps:
            plan.append(step.as_dict())
            try:
                data = bus.dispatch(step)
                results.append({"ok": True, "data": data, "error": None, "action": step.action})
            except StepError as exc:
                results.append({"ok": False, "data": None, "error": str(exc), "action": step.action})
                ok, error = False, str(exc)
                break
        if not ok:
            break
    output = "\n".join(r["error"] if not r["ok"] else ("" if r["data"] is None else str(r["data"]))
                       for r in results)
    if len(output) > LIMITS["output_chars"]:
        output = output[: LIMITS["output_chars"]] + "...(truncated)"
    new_body = work if ok else copy.deepcopy(body)
    return {"ok": ok, "error": error, "plan": plan, "results": results, "output": output,
            "body": new_body, "trace": bus.trace}

