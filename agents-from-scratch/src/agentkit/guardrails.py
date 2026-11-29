"""Guardrails that do not depend on the model behaving: who may call which tool, and which calls need a human.

The model can be wrong or manipulated; these checks run in code, before any tool executes.
"""

from __future__ import annotations

from dataclasses import dataclass

from agentkit.tools import Tool


@dataclass(frozen=True)
class User:
    id: int
    name: str
    role: str  # employee | manager | hr | it


@dataclass
class Decision:
    allowed: bool
    needs_approval: bool = False
    reason: str = ""


class Guard:
    def __init__(self, max_tool_calls: int = 12):
        self.max_tool_calls = max_tool_calls

    def check(self, user: User, t: Tool, calls_so_far: int) -> Decision:
        if calls_so_far >= self.max_tool_calls:
            return Decision(False, reason=f"tool-call budget of {self.max_tool_calls} exhausted for this request")
        if t.roles is not None and user.role not in t.roles:
            return Decision(False, reason=f"the tool '{t.name}' is not available to the role '{user.role}'")
        return Decision(True, needs_approval=t.requires_approval)
