# Vendored code

``agent_call_system/`` is an unchanged copy of [fitzyracing1/agent-call-system](https://github.com/fitzyracing1/agent-call-system)
at commit ``c7ce1b8`` (MIT, see ``AGENT_CALL_SYSTEM_LICENSE``). It is vendored so this copy of nexus-core
needs no extra dependency. ``nexus_core.calls`` wraps it with caller/callee tracking and the call graph.
