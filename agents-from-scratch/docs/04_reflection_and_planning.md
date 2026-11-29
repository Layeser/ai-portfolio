# 4. Reflection and planning

Two ways to spend extra model calls to get a better result: **reflection** checks and corrects an output, **planning**
organises the work before doing it.

## Reflection

`ReflectionLoop` (`reflection.py`) is the generate → critique → rewrite pattern. A critic reviews the draft against
three checks (instructions followed, correctness, completeness) and writes a critique; the writer rewrites from it.
Unlike a fixed number of rounds, the loop **stops as soon as every check passes**:

```python
report = self.llm.chat([{"role": "system", "content": CRITIC_SYSTEM},
                        {"role": "user", "content": f"Request:\n{request}\n\nAnswer:\n{draft}"}])
if self.stop_when_ok and all_checks_ok(report):
    break
critique = field_value(report, "CRITIQUE") or report
```

In the agent, reflection is used where it matters most: **before an answer reaches the employee**. `AnswerVerifier`
checks that the numbers, rules and names in the final answer appear in the tool observations; if not, the critique is
sent back and the agent gets one chance to correct itself (or to call a tool it skipped):

```python
ok, critique = self.verifier(run.question, answer, observations)
if ok:
    return False
run.revisions += 1
self._observe(run, {"review": critique, "hint": "correct your answer, or call a tool if information is missing"})
```

It costs one extra call per answer. The evaluation (page 5) measures what it buys.

## Planning: plan-and-execute

A ReAct agent decides one step at a time. For a request with several parts, `PlanAndExecute` (`planning.py`) first
asks for an explicit plan, then runs each step with the ReAct agent, passing the results of the previous steps, and
writes the answer from all the results:

```text
"What is the remote-work rule, and how many leave days do I have?"
plan: 1. Find the remote-work rule   2. Check my leave balance
step 1 -> search_policies -> "2 days per week, 20 euros a month"
step 2 -> get_leave_balance -> "18.5 days"
answer -> written from the two results
```

The plan is visible to the employee before anything runs, a failing step can be retried on its own, and each step
works with a short, focused prompt. An unreadable plan falls back to doing the request in one go.

## When to use which

| | cost | useful when |
|---|---|---|
| plain ReAct | 2–3 calls for a simple question | most requests |
| + answer review | +1 call per answer | the answer quotes numbers or rules that must be exact |
| plan-and-execute | +2 calls, plus one ReAct run per step | the request has several independent parts |
| reflection loop | 2 calls per round | writing tasks (e-mail, procedure) where quality matters more than latency |

## Limits

- A critic made of the same model shares its blind spots: it catches unsupported numbers well, subtle reasoning
  errors less well.
- Plans are written before seeing any result; if step 1 changes what step 2 should be, a replanning step is needed
  (not implemented here beyond retrying a failed step).
