# 2. The ReAct loop

> ReAct (Reason + Act) alternates a short reasoning, an action, and the observation of its result, until the model
> can answer. One call answers a question; a loop of calls completes a task.

```mermaid
flowchart LR
    Q[question] --> T["thought + tool calls"]
    T --> G{"guardrails<br/>role, budget,<br/>approval?"}
    G -- run --> O[observations]
    G -- needs approval --> P(["pause: the employee decides"])
    P --> O
    O --> T
    T --> F["final answer"]
    F --> R{"review:<br/>supported by the<br/>observations?"}
    R -- no, once --> T
    R -- yes --> A[answer]
```

## The loop

`ReActAgent._loop` (`react.py`) is short. Each iteration asks the model for a step, parses it, then either stops on a
final answer or runs the calls and sends their results back:

```python
raw = self.llm.chat(run.messages)
run.messages.append({"role": "assistant", "content": raw})
...
if reply.final is not None:
    ...
    run.status = "answered"
    break
if self._run_calls(run, step, reply.calls):
    return self._finish_paused(run)
self._observe(run, step.observations)
```

The conversation sent to the model grows at every step: system prompt, question, then alternating replies and
`<observation>` messages. The model "remembers" the previous steps only because they are in this list.

## What makes it usable in a company

- **A step budget** (`max_steps`): a confused model cannot loop forever; the employee gets an explicit message.
- **Errors as observations**: a format error or a tool error costs one step, not the request.
- **A pause before side effects**: when a tool has `requires_approval`, the run stops with `status =
  "approval_required"` and the exact call. `resume(run, approved)` executes it (or tells the model the employee
  declined) and continues where it stopped. Nothing is written to the company database before a human says yes.
- **A trace**: every step keeps its thought, calls and observations. The UI shows it, the evaluation reads it, and it
  is what you need to debug an agent.

## Examples from the evaluation (qwen/qwen3.8-27b)

"I lost my laptop in the train this morning. Please open the ticket." (employee Claire):

1. *thought*: open a security ticket → `create_it_ticket(category="security", priority="high", ...)` → **pause**
2. Claire approves → the ticket is created in the database
3. *final*: "Done — I opened IT ticket #1 (security, high priority) for the laptop lost on the train this morning."

"Book the Atelier room on 2026-12-04 from 10:00 to 11:00" (the room is taken from 09:00 to 12:00):

1. `room_availability("Atelier", "2026-12-04")` → `booked: [09:00–12:00]`
2. *final*: "The Atelier room is already booked from 09:00 to 12:00 on 2026-12-04, so the 10:00–11:00 slot is not
   available. Would you like me to check another room or a different time?" No booking is created.

## Limits

- Each step is one model call: latency and cost grow with the number of steps. Simple questions should finish in two.
- The prompt grows with the steps; very long tasks need the history to be summarised (page 3) or split (page 4).
