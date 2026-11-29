"""Wiring for the API and the UI: one agent per session, sessions per employee, pending approvals kept between calls."""

from __future__ import annotations

import datetime as dt
import os
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field

from agentkit import company
from agentkit.guardrails import Guard, User
from agentkit.llm import LLM
from agentkit.memory import LongTermMemory, ShortTermMemory
from agentkit.planning import PlanAndExecute
from agentkit.react import ReActAgent, Run
from agentkit.reflection import AnswerVerifier


@dataclass
class Session:
    id: str
    user: User
    agent: ReActAgent
    pending: Run | None = None
    history: list[dict] = field(default_factory=list)


class AssistantService:
    def __init__(self, llm_factory: Callable[[], LLM], db_path: str = ":memory:", memory_path: str = ":memory:",
                 today: dt.date | None = None, review_answers: bool = True):
        self.llm = llm_factory()
        self.db = company.connect(db_path)
        self.memory = LongTermMemory(memory_path)
        self.today = today or (dt.date.fromisoformat(os.environ["AGENT_TODAY"]) if os.getenv("AGENT_TODAY")
                               else dt.date.today())
        self.review_answers = review_answers
        self.sessions: dict[str, Session] = {}

    def users(self) -> list[User]:
        return company.users(self.db)

    def _user(self, user_id: int) -> User:
        for u in self.users():
            if u.id == user_id:
                return u
        raise KeyError(f"unknown user {user_id}")

    def new_agent(self, user: User) -> ReActAgent:
        return ReActAgent(
            self.llm, company.build_tools(user, self.db, self.memory, self.today), persona=company.PERSONA,
            guard=Guard(), short_term=ShortTermMemory(max_turns=6, summarizer=self.llm), long_term=self.memory,
            verifier=AnswerVerifier(self.llm) if self.review_answers else None,
            context=lambda: f"Today is {self.today.isoformat()} ({self.today.strftime('%A')}).")

    def session(self, session_id: str | None, user_id: int) -> Session:
        if session_id and session_id in self.sessions and self.sessions[session_id].user.id == user_id:
            return self.sessions[session_id]
        user = self._user(user_id)
        s = Session(session_id or uuid.uuid4().hex[:12], user, self.new_agent(user))
        self.sessions[s.id] = s
        return s

    def chat(self, user_id: int, message: str, session_id: str | None = None, plan: bool = False) -> dict:
        s = self.session(session_id, user_id)
        if s.pending is not None:
            return {"session_id": s.id, "status": "approval_required", **s.pending.to_dict(),
                    "error": "a previous action is waiting for your decision"}
        if plan:
            result = PlanAndExecute(self.llm, s.agent).run(message, s.user)
            last = result.runs[-1] if result.runs else None
            if result.status == "approval_required":
                s.pending = last
            out = {"session_id": s.id, "status": result.status, "plan": result.plan,
                   "answer": result.answer, "steps": [st.__dict__ for r in result.runs for st in r.steps],
                   "pending": last.to_dict()["pending"] if last and result.status == "approval_required" else []}
        else:
            run = s.agent.run(message, s.user)
            s.pending = run if run.status == "approval_required" else None
            out = {"session_id": s.id, **run.to_dict()}
        s.history.append({"message": message, "result": out})
        return out

    def decide(self, session_id: str, approved: bool) -> dict:
        s = self.sessions.get(session_id)
        if s is None or s.pending is None:
            raise KeyError("no action is waiting for a decision in this session")
        run = s.agent.resume(s.pending, approved)
        s.pending = run if run.status == "approval_required" else None
        return {"session_id": s.id, **run.to_dict()}

    def memories(self, user_id: int) -> list[str]:
        return self.memory.all(user_id)
