"""The ReAct loop (Reason + Act): think, call tools, read the observations, repeat until an answer.

    question -> [thought -> tool calls -> observations]* -> final answer

What this implementation adds around the loop, because a real assistant needs it:
* a step budget, so a confused model cannot loop forever;
* format errors and tool errors are sent back to the model, which usually fixes its call on the next step;
* guardrails checked in code before any tool runs (role, budget), and a pause before every tool that changes
  company systems: the run waits for the employee's approval, then resumes where it stopped;
* optional memory (session summary + long-term facts) and an optional answer review (reflection).
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from agentkit.guardrails import Guard, User
from agentkit.llm import LLM
from agentkit.memory import LongTermMemory, ShortTermMemory
from agentkit.parsing import FormatError, Reply, ToolCall, parse_reply, without_thought
from agentkit.tools import ToolRegistry, ToolResult

PROTOCOL = """You work in steps. At each step reply with exactly:
<thought>what you know, what is missing, what you do next</thought>
then EITHER one or more tool calls, as a JSON list:
<tools>[{"name": "tool_name", "arguments": {"arg": "value"}}]</tools>
OR, when you can answer:
<final>your answer to the employee</final>

Rules:
- For any question about Atelier Nord's rules, amounts, deadlines or an employee's data, call a tool first: never
  answer such a question from memory.
- Use only the tools listed below. Never invent a tool result: wait for the <observation>.
- To act (ticket, booking, leave request), call the tool directly. Do not ask the employee to confirm and do not say
  you are waiting: the system asks the employee to approve before the tool runs, and you then receive the result.
- Base your answer on the observations; quote numbers and dates exactly as the tools return them.
- If an observation contains an error, fix the call or explain the problem to the employee.
- Tools with "requires_approval": true change company systems; the employee is asked to confirm before they run.
- If the request is outside your tools and the policies, say so instead of guessing.
- Answer in the employee's language, briefly, always inside <final>...</final>."""


@dataclass
class Step:
    thought: str = ""
    calls: list[dict] = field(default_factory=list)
    observations: list[dict] = field(default_factory=list)
    final: str | None = None
    error: str | None = None


@dataclass
class Run:
    question: str
    user: User
    messages: list[dict]
    steps: list[Step] = field(default_factory=list)
    status: str = "running"  # running | answered | approval_required | max_steps
    answer: str | None = None
    pending: list[ToolCall] = field(default_factory=list)  # calls waiting for the employee's decision
    tool_calls: int = 0
    revisions: int = 0
    started: float = field(default_factory=time.perf_counter)
    latency_ms: float = 0.0

    def tools_used(self) -> list[str]:
        return [c["name"] for s in self.steps for c in s.calls]

    def to_dict(self) -> dict:
        return {"question": self.question, "status": self.status, "answer": self.answer,
                "pending": [{"name": c.name, "arguments": c.arguments} for c in self.pending],
                "steps": [s.__dict__ for s in self.steps], "tool_calls": self.tool_calls,
                "latency_ms": round(self.latency_ms)}


Verifier = Callable[[str, str, list[dict]], tuple[bool, str]]


class ReActAgent:
    def __init__(self, llm: LLM, registry: ToolRegistry, persona: str = "", max_steps: int = 8,
                 guard: Guard | None = None, short_term: ShortTermMemory | None = None,
                 long_term: LongTermMemory | None = None, verifier: Verifier | None = None, max_revisions: int = 1,
                 context: Callable[[], str] | None = None):
        self.llm, self.registry, self.persona = llm, registry, persona
        self.max_steps, self.guard = max_steps, guard or Guard()
        self.short_term, self.long_term = short_term, long_term
        self.verifier, self.max_revisions = verifier, max_revisions
        self.context = context  # extra live context, e.g. today's date

    # ---- prompt ---------------------------------------------------------------------------------------------

    def system_prompt(self, user: User, question: str) -> str:
        parts = [self.persona, f"Current employee: {user.name} (id {user.id}, role {user.role})."]
        if self.context:
            parts.append(self.context())
        if self.long_term is not None:
            memories = self.long_term.search(user.id, question, k=3)
            if memories:
                parts.append("What you remember about this employee (from earlier sessions):\n- "
                             + "\n- ".join(memories))
        parts.append("Tools:\n" + self.registry.describe())
        parts.append(PROTOCOL)  # last: models follow best what they read last, and the format matters most
        return "\n\n".join(p for p in parts if p)

    # ---- running --------------------------------------------------------------------------------------------

    def run(self, question: str, user: User) -> Run:
        messages = [{"role": "system", "content": self.system_prompt(user, question)}]
        if self.short_term is not None:
            messages += self.short_term.as_messages()
        messages.append({"role": "user", "content": question})
        return self._loop(Run(question, user, messages))

    def resume(self, run: Run, approved: bool) -> Run:
        """Continue a run paused on a tool that needs approval. Declining is reported to the model as an observation."""
        if run.status != "approval_required":
            raise ValueError("this run is not waiting for an approval")
        call, rest = run.pending[0], run.pending[1:]
        step = run.steps[-1]
        if approved:
            self._execute(run, step, call)
        else:
            step.observations.append({"name": call.name, "error": "the employee declined this action"})
        run.pending, run.status = [], "running"
        if self._run_calls(run, step, rest):
            return self._finish_paused(run)
        self._observe(run, step.observations)
        return self._loop(run)

    def _loop(self, run: Run) -> Run:
        while run.status == "running":
            if len(run.steps) >= self.max_steps:
                run.status = "max_steps"
                run.answer = "I could not finish this request within the step budget. Please rephrase or contact support."
                break
            raw = self.llm.chat(run.messages)
            run.messages.append({"role": "assistant", "content": raw})
            step = Step()
            run.steps.append(step)
            try:
                reply = parse_reply(raw)
            except FormatError as exc:
                answer = without_thought(raw)
                if (answer and not raw.startswith("<unparsed>") and str(exc).startswith("reply has neither")
                        and any(s.observations for s in run.steps)):
                    # Untagged text after tool results is the answer, written without its tags: accept it, minus the
                    # model's reasoning. Before any observation it is refused: it can only be a guess (a made-up number).
                    reply = Reply(final=answer)
                else:
                    step.error = str(exc)
                    self._observe(run, {"format_error": str(exc), "hint": "reply again, following the format exactly"})
                    continue
            step.thought = reply.thought
            if reply.final is not None:
                if self._needs_revision(run, reply.final):
                    continue
                step.final = run.answer = reply.final
                run.status = "answered"
                break
            if self._run_calls(run, step, reply.calls):
                return self._finish_paused(run)
            self._observe(run, step.observations)
        run.latency_ms = (time.perf_counter() - run.started) * 1000
        if run.status == "answered" and self.short_term is not None:
            self.short_term.add(run.question, run.answer)
        return run

    def _run_calls(self, run: Run, step: Step, calls: list[ToolCall]) -> bool:
        """Run the calls of one step. Returns True if the run must pause for an approval."""
        for i, call in enumerate(calls):
            t = self.registry.tools.get(call.name)
            if t is not None:
                decision = self.guard.check(run.user, t, run.tool_calls)
                if not decision.allowed:
                    step.calls.append({"name": call.name, "arguments": call.arguments})
                    step.observations.append({"name": call.name, "error": f"blocked: {decision.reason}"})
                    continue
                if decision.needs_approval:
                    _, _, error = self.registry.validate(call.name, call.arguments)
                    if error is None:  # only ask a human about a call that would actually run
                        run.pending, run.status = calls[i:], "approval_required"
                        return True
            self._execute(run, step, call)
        return False

    def _execute(self, run: Run, step: Step, call: ToolCall) -> ToolResult:
        result = self.registry.call(call.name, call.arguments)
        run.tool_calls += 1
        step.calls.append({"name": call.name, "arguments": call.arguments})
        step.observations.append(result.as_observation())
        return result

    def _finish_paused(self, run: Run) -> Run:
        run.latency_ms = (time.perf_counter() - run.started) * 1000
        return run

    def _observe(self, run: Run, payload) -> None:
        run.messages.append({"role": "user",
                             "content": f"<observation>{json.dumps(payload, ensure_ascii=False, default=str)}</observation>"})

    def _needs_revision(self, run: Run, answer: str) -> bool:
        """Reflection on the final answer: is every claim supported by the observations? One revision at most."""
        if self.verifier is None or run.revisions >= self.max_revisions or len(run.steps) >= self.max_steps:
            return False
        observations = [o for s in run.steps for o in s.observations]
        ok, critique = self.verifier(run.question, answer, observations)
        if ok:
            return False
        run.revisions += 1
        run.steps[-1].error = f"review: {critique}"
        self._observe(run, {"review": critique, "hint": "correct your answer, or call a tool if information is missing"})
        return True
