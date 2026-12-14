"""Planner: the processor of a system on an agent call.

Port of System on an Agent's deterministic rule-based planner (same goal
forms, same "then" sequencer), plus the call-only forms that manage
carried user skills. No language model, no network.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable


@dataclass(frozen=True)
class Step:
    action: str
    args: dict[str, Any] = field(default_factory=dict)
    description: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {"action": self.action, "args": self.args, "description": self.description}


@dataclass
class Plan:
    goal: str
    steps: list[Step]
    source: str = "rules"


_SPLIT = re.compile(r"\s+(?:and\s+then|then)\s+", re.IGNORECASE)

_ECHO = re.compile(r"^(?:echo|say)\s+(.+)$", re.IGNORECASE)
_REMEMBER = re.compile(r"^(?:remember|store|memorize)\s+(.+)$", re.IGNORECASE)
_RECALL = re.compile(
    r"^(?:recall|remember\s+what|what do you know about|what about)\s+(.+)$",
    re.IGNORECASE,
)
_READ = re.compile(r"^(?:read(?:_file)?|open)\s+(.+)$", re.IGNORECASE)
_WRITE_TO = re.compile(r"^(?:write(?:_file)?)\s+(.+?)\s+to\s+(.+)$", re.IGNORECASE)
_WRITE_COLON = re.compile(r"^(?:write(?:_file)?)\s+(\S+)\s*[:]\s*(.+)$", re.IGNORECASE)
_LIST_SKILLS = re.compile(r"^(?:list\s+skills|skills(?:\s+list)?|skill\s+list)$", re.IGNORECASE)
_LIST_CONNECTORS = re.compile(r"^(?:list\s+connectors|connectors(?:\s+list)?)$", re.IGNORECASE)
_RUN_SKILL = re.compile(r"^(?:run|use)\s+(?:skill\s+)?(\S+)(?:\s+(.*))?$", re.IGNORECASE)

# Call-only additions.
_SKILL_DEF = re.compile(r"^skill\s+def\s+(\S+)\s*=\s*(.+)$", re.IGNORECASE)
_SKILL_SHOW = re.compile(r"^skill\s+show\s+(\S+)$", re.IGNORECASE)
_SKILL_DEL = re.compile(r"^skill\s+(?:del|delete)\s+(\S+)$", re.IGNORECASE)
_STATUS = re.compile(r"^(status|help|ping)$", re.IGNORECASE)


def split_clauses(text: str) -> list[str]:
    return [p.strip() for p in _SPLIT.split(text.strip()) if p.strip()]


class Planner:
    def plan(self, goal: str, skill_names: Iterable[str] | None = None) -> Plan:
        names = [n.lower() for n in (skill_names or [])]
        return Plan(goal=goal, steps=self._rules(goal, names), source="rules")

    def _rules(self, goal: str, names: list[str]) -> list[Step]:
        text = goal.strip()
        if not text:
            return [Step("system.noop", {}, "empty goal")]
        return [self.parse_clause(part, names) for part in split_clauses(text)]

    def parse_clause(self, clause: str, skill_names: list[str]) -> Step:
        if _LIST_SKILLS.match(clause):
            return Step("system.list_skills", {}, "list registered skills")
        if _LIST_CONNECTORS.match(clause):
            return Step("system.list_connectors", {}, "list registered connectors")
        if m := _STATUS.match(clause):
            return Step("system." + m.group(1).lower(), {}, m.group(1).lower())
        if m := _SKILL_DEF.match(clause):
            return Step(
                "skill.def",
                {"name": m.group(1).lower(), "body": m.group(2).strip()},
                f"define skill {m.group(1).lower()}",
            )
        if m := _SKILL_SHOW.match(clause):
            return Step("skill.show", {"name": m.group(1).lower()}, f"show skill {m.group(1)}")
        if m := _SKILL_DEL.match(clause):
            return Step("skill.del", {"name": m.group(1).lower()}, f"delete skill {m.group(1)}")
        if m := _ECHO.match(clause):
            text = m.group(1).strip().strip("\"'")
            return Step("connector.send", {"connector": "echo", "payload": text},
                        f'Send "{text}" through the echo connector')
        if m := _RECALL.match(clause):
            q = m.group(1).strip().strip("\"'")
            return Step("memory.recall", {"query": q}, f'recall facts matching "{q}"')
        if m := _REMEMBER.match(clause):
            fact = m.group(1).strip().strip("\"'")
            return Step("memory.remember", {"fact": fact}, f'remember "{fact}"')
        if m := _WRITE_TO.match(clause):
            content = m.group(1).strip().strip("\"'")
            path = m.group(2).strip().strip("\"'")
            return Step("connector.call",
                        {"connector": "file", "method": "write", "path": path, "content": content},
                        f"write to {path}")
        if m := _WRITE_COLON.match(clause):
            path = m.group(1).strip().strip("\"'")
            content = m.group(2).strip().strip("\"'")
            return Step("connector.call",
                        {"connector": "file", "method": "write", "path": path, "content": content},
                        f"write to {path}")
        if m := _READ.match(clause):
            path = m.group(1).strip().strip("\"'")
            return Step("connector.call", {"connector": "file", "method": "read", "path": path},
                        f"read {path}")
        if m := _RUN_SKILL.match(clause):
            name = m.group(1)
            rest = (m.group(2) or "").strip()
            args: dict[str, Any] = {"name": name.lower()}
            if rest:
                args["text"] = rest
            return Step("skill.run", args, f"run skill {name}")
        first = clause.split(None, 1)
        head = first[0].lower() if first else ""
        rest = first[1] if len(first) == 2 else ""
        if head in skill_names:
            args = {"name": head}
            if rest:
                args["text"] = rest
            return Step("skill.run", args, f"run skill {head}")
        return Step("connector.send", {"connector": "echo", "payload": clause},
                    f'Send "{clause}" through the echo connector')
