"""Reading the model's reply. The protocol uses tags, as in a plain-text function-calling prompt:

    <thought>what I know and what I do next</thought>
    <tools>[{"name": "get_leave_balance", "arguments": {}}]</tools>     # one or more calls
or
    <thought>...</thought>
    <final>the answer for the user</final>

Anything malformed raises `FormatError`, whose message is sent back to the model so it can fix its reply.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field


class FormatError(ValueError):
    pass


@dataclass
class ToolCall:
    name: str
    arguments: dict


@dataclass
class Reply:
    thought: str = ""
    calls: list[ToolCall] = field(default_factory=list)
    final: str | None = None


def _tag(text: str, name: str) -> str | None:
    match = re.search(rf"<{name}>(.*?)</{name}>", text, re.DOTALL | re.IGNORECASE)
    return match.group(1).strip() if match else None


def _json(payload: str):
    payload = re.sub(r"^```(?:json)?\s*|\s*```$", "", payload.strip())  # tolerate a fenced block inside the tag
    return json.loads(payload)


def without_thought(text: str) -> str:
    """The text with its <thought> block removed: what is left is meant for the user."""
    return re.sub(r"<thought>.*?(</thought>|\Z)", "", text, flags=re.DOTALL | re.IGNORECASE).strip()


def parse_reply(text: str) -> Reply:
    reply = Reply(thought=_tag(text, "thought") or "")
    final = _tag(text, "final")
    tools = _tag(text, "tools")
    if final is None and tools is None:
        # Models often stop right after the answer and forget the closing tag: <final>... until the end is an answer.
        unclosed = re.search(r"<final>(.*)\Z", text, re.DOTALL | re.IGNORECASE)
        if unclosed and unclosed.group(1).strip():
            final = unclosed.group(1).strip()
    if final is not None and tools is not None:
        raise FormatError("reply contains both <tools> and <final>: either call tools or answer, not both")
    if final is not None:
        reply.final = final
        return reply
    if tools is None:
        raise FormatError("reply has neither <tools>...</tools> nor <final>...</final>")
    try:
        data = _json(tools)
    except json.JSONDecodeError as exc:
        raise FormatError(f"the content of <tools> is not valid JSON ({exc.msg} at position {exc.pos})") from exc
    for item in data if isinstance(data, list) else [data]:
        if not isinstance(item, dict) or "name" not in item:
            raise FormatError('each tool call must be an object {"name": ..., "arguments": {...}}')
        reply.calls.append(ToolCall(item["name"], item.get("arguments") or {}))
    if not reply.calls:
        raise FormatError("<tools> is empty: call at least one tool or give a <final> answer")
    return reply
