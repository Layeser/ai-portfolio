# 1. Tool calling

> A language model only produces text. "Calling a tool" means: the program describes functions in the prompt, the
> model writes which one to call and with which arguments, and the program runs it and returns the result as text.

## The contract with the model

The system prompt lists the tools as JSON and fixes a reply format with tags (`react.py`, `PROTOCOL`):

```text
<thought>what you know, what is missing, what you do next</thought>
then EITHER one or more tool calls, as a JSON list:
<tools>[{"name": "tool_name", "arguments": {"arg": "value"}}]</tools>
OR, when you can answer:
<final>your answer to the employee</final>
```

Native function-calling APIs (OpenAI, Anthropic, Groq) do the same thing with a dedicated field instead of tags: the
model still generates the call, and your code still runs it. Writing it by hand shows the two jobs that remain yours in
every case: **describing** the tools well, and **checking** every call before running it.

## From a Python function to a tool description

`@tool` (`tools.py`) reads the signature, the type hints and the docstring, so a tool is written once, as a normal
function:

```python
@tool(requires_approval=True)
def create_it_ticket(category: str, description: str, priority: str = "normal") -> dict:
    """Open an IT ticket.

    Args:
        category: "hardware", "software", "access" or "security" (lost or stolen equipment).
        description: What is needed or what happened.
        priority: "low", "normal" or "high" (blocking problems and security incidents).
    """
```

becomes, in the prompt:

```json
{"name": "create_it_ticket", "description": "Open an IT ticket.",
 "parameters": {"type": "object", "properties": {"category": {"type": "string", "description": "..."}, ...},
                "required": ["category", "description"]},
 "requires_approval": true}
```

The docstring is not decoration: it is the only documentation the model reads. Saying *when* to use a value
("security" for lost or stolen equipment) changes which call the model writes.

## Never trust a call: validate, then run

The model can invent a tool, forget an argument, add one, or pass `"three"` for an integer. `ToolRegistry.validate`
checks each call against the schema before anything runs, and converts what is safe to convert (`"3"` → `3`):

```python
missing = [p for p in t.required if p not in arguments]
if missing:
    return t, {}, f"missing required argument(s) {missing}"
```

Errors, including exceptions raised inside a tool, are **returned to the model as observations** instead of crashing
the program:

```python
except Exception as exc:  # a failing tool is information for the model, not a crash
    return ToolResult(name, False, error=f"{type(exc).__name__}: {exc}")
```

A precise error message ("missing required argument(s) ['description']", "Verrière is already booked from 09:00 to
12:00") is usually enough for the model to correct itself on the next step.

## Reading the reply

`parse_reply` (`parsing.py`) extracts the thought, the calls or the final answer, accepts several calls in one step,
tolerates a fenced JSON block inside the tag, and raises a `FormatError` with a readable message for anything else
(no tag, invalid JSON, both a call and an answer). That message, too, goes back to the model.

## What the evaluation taught: not every model follows a text protocol

The first evaluation used `openai/gpt-oss-120b`. It often returned an **empty reply**, several times in a row, or
answered from memory without calling any tool (with invented amounts). gpt-oss is trained for the *native*
function-calling format; when it wants to call a tool and none is declared through the API, the output it produces does
not reach the message content, as far as the traces show. `qwen/qwen3.8-27b` follows the tagged protocol well and is
the default. The comparison is in the [README](../README.md#evaluation). Two defences came out of it, and stay useful
with any model:

- a reply that Groq cannot parse is returned to the agent marked `<unparsed>`, as a format error, never as an answer;
- untagged text is accepted as the final answer only **after** at least one tool result: before that, it can only be a
  guess (one reply read "You have **X** paid-leave days remaining"). The `<thought>` block is removed from such text,
  and a `<final>` whose closing tag is missing counts as the answer: one Qwen reply did both, and without this the
  employee would have read the model's reasoning.

## Limits of the approach

- The tool descriptions are sent with every request: dozens of tools make the prompt long and the choice harder.
  Large systems retrieve the relevant tools first, or group them behind a few entry points.
- A model can still call the right tool with plausible but wrong arguments; validation catches the form, not the
  intent. That is why actions with side effects need a human approval (page 5).
