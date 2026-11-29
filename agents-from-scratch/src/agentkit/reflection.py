"""Reflection: a second pass in which the model criticises an output, then a rewrite from the critique.

Two uses:
* `ReflectionLoop`: generate -> critique -> rewrite, for text the employee asked for (an e-mail, a procedure).
  It stops early when every check passes, instead of always running N rounds.
* `AnswerVerifier`: plugged into the ReAct agent, it checks that the final answer is supported by the tool
  observations before it reaches the employee. An unsupported claim sends the agent back to work once.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from agentkit.llm import LLM

CHECKS = ("INSTRUCTIONS", "CORRECTNESS", "COMPLETENESS")

CRITIC_SYSTEM = """You review an answer against the request, whatever the subject (text, code, explanation).
Judge only what the request asks; do not invent rules it does not contain.
Checks:
1. INSTRUCTIONS: every explicit instruction of the request is followed.
2. CORRECTNESS: no visible error of fact, reasoning or code.
3. COMPLETENESS: nothing requested is missing.
Reply only in this form, one line each:
INSTRUCTIONS: ok | <precise defect>
CORRECTNESS: ok | <precise defect>
COMPLETENESS: ok | <precise defect>
CRITIQUE: <what to change in the next version, without writing it>"""

WRITER_SYSTEM = ("Answer the request. When a critique comes with a previous answer, rewrite that answer to fix the "
                 "points raised while keeping the original instructions. Return only the new answer.")


def field_value(report: str, name: str) -> str | None:
    match = re.search(rf"^{name}\s*:\s*(.+)$", report, flags=re.IGNORECASE | re.MULTILINE)
    return match.group(1).strip() if match else None


def all_checks_ok(report: str) -> bool:
    return all((field_value(report, c) or "").lower().startswith("ok") for c in CHECKS)


@dataclass
class ReflectionLoop:
    llm: LLM
    max_rounds: int = 3  # generations, between 1 and 10
    stop_when_ok: bool = True
    history: list[dict] = field(default_factory=list)

    def run(self, request: str) -> str:
        if not 1 <= self.max_rounds <= 10:
            raise ValueError("max_rounds must be between 1 and 10")
        self.history = []
        draft = critique = None
        for round_ in range(1, self.max_rounds + 1):
            draft = self._write(request, draft, critique)
            self.history.append({"round": round_, "draft": draft})
            if round_ == self.max_rounds:
                break
            report = self.llm.chat([{"role": "system", "content": CRITIC_SYSTEM},
                                    {"role": "user", "content": f"Request:\n{request}\n\nAnswer:\n{draft}"}])
            self.history[-1]["review"] = report
            if self.stop_when_ok and all_checks_ok(report):
                break
            critique = field_value(report, "CRITIQUE") or report
        return draft

    def _write(self, request: str, draft: str | None, critique: str | None) -> str:
        content = request if draft is None else (
            f"Request:\n{request}\n\nPrevious answer:\n{draft}\n\nCritique:\n{critique}\n\n"
            "Rewrite the answer taking the critique and the original instructions into account.")
        return self.llm.chat([{"role": "system", "content": WRITER_SYSTEM}, {"role": "user", "content": content}])


VERIFIER_SYSTEM = """You check an assistant's answer before it is sent to an employee.
The only allowed sources are the tool observations below. Company rules, amounts, deadlines, dates and employee data
in the answer must appear in them; general politeness, reformulation and simple arithmetic on them are fine. If there
are no observations, any company-specific rule or number in the answer is unsupported; a refusal or a question
outside the company's scope is fine.
Reply with exactly one line:
GROUNDED: ok
or
GROUNDED: <the unsupported claim and what is wrong with it>"""


@dataclass
class AnswerVerifier:
    llm: LLM

    def __call__(self, question: str, answer: str, observations: list[dict]) -> tuple[bool, str]:
        report = self.llm.chat([
            {"role": "system", "content": VERIFIER_SYSTEM},
            {"role": "user", "content": f"Question:\n{question}\n\nObservations:\n"
                                        f"{json.dumps(observations, ensure_ascii=False, default=str) if observations else '(none)'}\n\nAnswer:\n{answer}"}])
        verdict = field_value(report, "GROUNDED") or report
        return verdict.lower().startswith("ok"), verdict
