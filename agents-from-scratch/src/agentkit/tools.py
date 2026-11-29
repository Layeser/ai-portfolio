"""Tool calling from scratch: a Python function becomes a tool the model can call.

`@tool` reads the signature, the type hints and the docstring to build the JSON description shown to the model, and
the registry validates every call before running it: unknown tool, missing or unexpected argument, wrong type. Errors
are returned to the model as observations instead of crashing the agent, so it can correct itself.
"""

from __future__ import annotations

import inspect
import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, get_type_hints

JSON_TYPES = {str: "string", int: "integer", float: "number", bool: "boolean", list: "array", dict: "object"}


@dataclass
class Tool:
    name: str
    description: str
    func: Callable[..., Any]
    parameters: dict[str, dict]
    required: list[str]
    requires_approval: bool = False  # side effect on company systems: a human confirms first
    roles: frozenset[str] | None = None  # None: every role may call it

    def schema(self) -> dict:
        return {"name": self.name, "description": self.description,
                "parameters": {"type": "object", "properties": self.parameters, "required": self.required},
                "requires_approval": self.requires_approval}


def _docstring_parts(doc: str) -> tuple[str, dict[str, str]]:
    """Summary line(s) and the `Args:` section of a Google-style docstring."""
    doc = inspect.cleandoc(doc or "")
    summary, _, rest = doc.partition("\nArgs:")
    args: dict[str, str] = {}
    for line in rest.splitlines():
        match = re.match(r"\s*(\w+)\s*(?:\([^)]*\))?:\s*(.+)", line)
        if match:
            args[match.group(1)] = match.group(2).strip()
        elif args and line.strip() and not re.match(r"\s*(Returns|Raises):", line):
            last = list(args)[-1]
            args[last] += " " + line.strip()
        elif re.match(r"\s*(Returns|Raises):", line):
            break
    return " ".join(summary.split()), args


def tool(func: Callable | None = None, *, name: str | None = None, requires_approval: bool = False,
         roles: set[str] | None = None):
    """Decorator: turn a typed, documented function into a `Tool`."""

    def wrap(f: Callable) -> Tool:
        hints = get_type_hints(f)
        summary, arg_docs = _docstring_parts(f.__doc__ or "")
        params, required = {}, []
        for pname, p in inspect.signature(f).parameters.items():
            params[pname] = {"type": JSON_TYPES.get(hints.get(pname, str), "string"),
                             "description": arg_docs.get(pname, "")}
            if p.default is inspect.Parameter.empty:
                required.append(pname)
            else:
                params[pname]["default"] = p.default
        return Tool(name or f.__name__, summary, f, params, required, requires_approval,
                    frozenset(roles) if roles else None)

    return wrap(func) if func else wrap


@dataclass
class ToolResult:
    name: str
    ok: bool
    output: Any = None
    error: str | None = None

    def as_observation(self) -> dict:
        return {"name": self.name, "output": self.output} if self.ok else {"name": self.name, "error": self.error}


@dataclass
class ToolRegistry:
    tools: dict[str, Tool] = field(default_factory=dict)

    def register(self, *tools: Tool) -> ToolRegistry:
        for t in tools:
            self.tools[t.name] = t
        return self

    def describe(self) -> str:
        """The tool list as shown to the model."""
        return json.dumps([t.schema() for t in self.tools.values()], ensure_ascii=False, indent=1)

    def validate(self, name: str, arguments: dict) -> tuple[Tool | None, dict, str | None]:
        """Check a call against the tool's schema; coerce simple types ("3" -> 3). Returns (tool, args, error)."""
        t = self.tools.get(name)
        if t is None:
            return None, {}, f"unknown tool '{name}'. Available tools: {', '.join(self.tools)}"
        if not isinstance(arguments, dict):
            return t, {}, "arguments must be a JSON object"
        unexpected = set(arguments) - set(t.parameters)
        if unexpected:
            return t, {}, f"unexpected argument(s) {sorted(unexpected)}; expected {sorted(t.parameters)}"
        missing = [p for p in t.required if p not in arguments]
        if missing:
            return t, {}, f"missing required argument(s) {missing}"
        args = {}
        for key, value in arguments.items():
            kind = t.parameters[key]["type"]
            try:
                args[key] = _coerce(value, kind)
            except (TypeError, ValueError):
                return t, {}, f"argument '{key}' must be of type {kind}, got {value!r}"
        return t, args, None

    def call(self, name: str, arguments: dict) -> ToolResult:
        t, args, error = self.validate(name, arguments)
        if error:
            return ToolResult(name, False, error=error)
        try:
            return ToolResult(name, True, output=t.func(**args))
        except Exception as exc:  # a failing tool is information for the model, not a crash
            return ToolResult(name, False, error=f"{type(exc).__name__}: {exc}")


def _coerce(value: Any, kind: str) -> Any:
    if kind == "integer":
        if isinstance(value, bool) or (isinstance(value, float) and not value.is_integer()):
            raise ValueError
        return int(value)
    if kind == "number":
        return float(value)
    if kind == "boolean":
        if isinstance(value, str):
            if value.lower() not in ("true", "false"):
                raise ValueError
            return value.lower() == "true"
        return bool(value)
    if kind == "string":
        if isinstance(value, (dict, list)):
            raise TypeError
        return str(value)
    return value
