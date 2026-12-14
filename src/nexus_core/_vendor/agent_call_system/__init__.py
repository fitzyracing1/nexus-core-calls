"""agent-call-system: System on an Agent, carried by a single agent tool call."""

__version__ = "0.1.0"
TOOL_NAME = "agent_call_system"

from .call import handle, run_arguments  # noqa: E402,F401
