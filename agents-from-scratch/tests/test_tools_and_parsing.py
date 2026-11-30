"""Tool calling: schema generation, validation, execution errors, and reading the model's tagged replies."""

import pytest
from agentkit.parsing import FormatError, parse_reply
from agentkit.tools import ToolRegistry, tool


@tool
def add_days(start: str, days: int, workdays_only: bool = False) -> str:
    """Add days to a date.

    Args:
        start: Start date, YYYY-MM-DD.
        days: Number of days to add.
        workdays_only: Skip weekends.
    """
    return f"{start}+{days}"


def test_schema_comes_from_signature_hints_and_docstring():
    s = add_days.schema()
    assert s["name"] == "add_days" and s["description"] == "Add days to a date."
    props = s["parameters"]["properties"]
    assert props["days"] == {"type": "integer", "description": "Number of days to add."}
    assert props["workdays_only"]["type"] == "boolean" and props["workdays_only"]["default"] is False
    assert s["parameters"]["required"] == ["start", "days"]


def test_registry_validates_and_coerces_before_running():
    reg = ToolRegistry().register(add_days)
    assert reg.call("add_days", {"start": "2026-12-01", "days": "3"}).output == "2026-12-01+3"
    assert "unknown tool" in reg.call("nope", {}).error
    assert "missing required" in reg.call("add_days", {"start": "x"}).error
    assert "unexpected" in reg.call("add_days", {"start": "x", "days": 1, "hours": 2}).error
    assert "integer" in reg.call("add_days", {"start": "x", "days": "three"}).error


def test_a_failing_tool_becomes_an_error_observation():
    @tool
    def boom() -> str:
        """Always fails."""
        raise PermissionError("not allowed")

    result = ToolRegistry().register(boom).call("boom", {})
    assert not result.ok and result.as_observation() == {"name": "boom", "error": "PermissionError: not allowed"}


def test_parse_reply_reads_thought_calls_and_final():
    r = parse_reply('<thought>need data</thought><tools>[{"name": "a", "arguments": {"x": 1}}, {"name": "b"}]</tools>')
    assert r.thought == "need data" and [c.name for c in r.calls] == ["a", "b"] and r.calls[1].arguments == {}
    assert parse_reply("<thought>ok</thought><final>18.5 days</final>").final == "18.5 days"
    assert parse_reply('<tools>```json\n{"name": "a", "arguments": {}}\n```</tools>').calls[0].name == "a"


@pytest.mark.parametrize("bad", ["just text", "<tools>{not json}</tools>", "<tools>[]</tools>",
                                 '<tools>[{"name": "a"}]</tools><final>x</final>', '<tools>[{"args": 1}]</tools>'])
def test_malformed_replies_raise_a_format_error(bad):
    with pytest.raises(FormatError):
        parse_reply(bad)


def test_an_unclosed_final_tag_at_the_end_is_the_answer():
    r = parse_reply("<thought>done</thought><final>You have 4 days left.\n")
    assert r.final == "You have 4 days left." and r.thought == "done"
    with pytest.raises(FormatError):
        parse_reply("<thought>done</thought><final>")  # an empty answer is still a format error
