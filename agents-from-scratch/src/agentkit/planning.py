"""Planning: plan-and-execute.

A ReAct agent decides one step at a time, which works for short requests. For a request with several independent
parts ("onboard the new hire: check the policy, book a room, open the IT tickets"), a planner first writes an explicit
list of steps; each step is then run by the ReAct agent with the results of the previous steps, and a last call
writes the answer from all the results. The plan is visible, can be reviewed, and a failed step can be retried.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from agentkit.guardrails import User
from agentkit.llm import LLM
from agentkit.react import ReActAgent, Run

PLANNER_SYSTEM = """You plan the work of a company assistant. Split the employee's request into the smallest list of
steps that can each be done with the assistant's tools (listed below). Do not do the steps yourself.
Reply only with a JSON list of short imperative steps inside <plan></plan>, for example:
<plan>["Find the travel policy limit for hotels in Paris", "Check the employee's remaining leave days"]</plan>
A simple request is a plan of one step.

Tools:
{tools}"""

SYNTH_SYSTEM = ("Write the answer to the employee's request from the results of the steps below. Use only these "
                "results; quote numbers exactly; mention anything that could not be done. Answer in the employee's "
                "language, briefly.")


@dataclass
class PlanResult:
    plan: list[str]
    runs: list[Run] = field(default_factory=list)
    answer: str | None = None
    status: str = "answered"  # answered | approval_required


class PlanAndExecute:
    def __init__(self, llm: LLM, agent: ReActAgent, max_steps: int = 6, retries: int = 1):
        self.llm, self.agent, self.max_steps, self.retries = llm, agent, max_steps, retries

    def make_plan(self, request: str) -> list[str]:
        raw = self.llm.chat([{"role": "system", "content": PLANNER_SYSTEM.format(tools=self.agent.registry.describe())},
                             {"role": "user", "content": request}])
        match = re.search(r"<plan>(.*?)</plan>", raw, re.DOTALL)
        try:
            plan = json.loads(match.group(1)) if match else []
        except json.JSONDecodeError:
            plan = []
        plan = [str(s).strip() for s in plan if str(s).strip()][: self.max_steps]
        return plan or [request]  # an unreadable plan falls back to doing the request in one go

    def run(self, request: str, user: User) -> PlanResult:
        result = PlanResult(self.make_plan(request))
        done: list[str] = []
        for i, step in enumerate(result.plan, 1):
            context = "\n".join(done)
            task = (f"Overall request: {request}\nResults so far:\n{context or '(none)'}\n\n"
                    f"Your current step ({i}/{len(result.plan)}): {step}\nDo only this step.")
            for _ in range(1 + self.retries):
                run = self.agent.run(task, user)
                if run.status != "max_steps":
                    break
            result.runs.append(run)
            if run.status == "approval_required":  # hand the decision to the employee; the UI resumes the run
                result.status = "approval_required"
                return result
            done.append(f"Step {i} ({step}): {run.answer}")
        result.answer = self.llm.chat([{"role": "system", "content": SYNTH_SYSTEM},
                                       {"role": "user", "content": f"Request: {request}\n\n" + "\n".join(done)}])
        return result
