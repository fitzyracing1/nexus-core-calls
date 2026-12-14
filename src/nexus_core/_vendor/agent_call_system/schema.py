"""Tool schemas so a real agent host can call the system."""

from __future__ import annotations

from typing import Any

from . import TOOL_NAME

DESCRIPTION = (
    "System on an agent call: run one step of a whole System on an Agent (planner, memory + skills, "
    "connectors, bus) inside this single tool call. Send the program (a goal, e.g. 'remember the sky is "
    "blue then recall sky') and the state returned by the previous call (null to boot). The result "
    "includes next_state; pass it back as state on the next call to keep the system running. "
    "Retrying a call with the same call_id is safe: it never runs twice."
)

PARAMETERS: dict[str, Any] = {
    "type": "object",
    "properties": {
        "call_id": {
            "type": "string",
            "description": "Unique id for this call, reused only when retrying the same call. "
                           "Optional inside an OpenAI tool call or MCP tools/call, which carry their own id.",
        },
        "program": {
            "anyOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}}],
            "description": "The goal(s) to run this call, in System on an Agent goal language. "
                           "Steps can be joined with 'then'. Defaults to 'status'.",
        },
        "state": {
            "type": ["object", "null"],
            "description": "The next_state from the previous call's result, passed back unchanged. "
                           "null or omitted boots a fresh system.",
        },
    },
    "required": ["program"],
    "additionalProperties": False,
}

OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "ok": {"type": "boolean"},
        "replayed": {"type": "boolean"},
        "call_id": {"type": ["string", "null"]},
        "seq": {"type": ["integer", "null"]},
        "output": {"type": "string"},
        "plan": {"type": "array"},
        "results": {"type": "array"},
        "error": {"type": ["string", "null"]},
        "error_code": {"type": ["string", "null"]},
        "next_state": {"type": ["object", "null"],
                       "description": "Pass back as 'state' on the next call."},
        "next_call": {"type": ["object", "null"],
                      "description": "Template for the next call with next_state already filled in."},
    },
    "required": ["ok", "output", "next_state"],
}


def openai_schema() -> dict[str, Any]:
    return {"type": "function",
            "function": {"name": TOOL_NAME, "description": DESCRIPTION, "parameters": PARAMETERS}}


def mcp_schema() -> dict[str, Any]:
    return {"name": TOOL_NAME, "description": DESCRIPTION, "inputSchema": PARAMETERS,
            "outputSchema": OUTPUT_SCHEMA,
            "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True,
                            "openWorldHint": False}}


def all_schemas() -> dict[str, Any]:
    return {"openai_chat_completions_tool": openai_schema(), "mcp_tool": mcp_schema()}

