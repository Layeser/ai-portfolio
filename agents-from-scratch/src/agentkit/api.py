"""REST API: POST /chat, POST /decide (approve or decline a pending action), GET /users, GET /memories/{user_id}."""

from __future__ import annotations

import os

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from agentkit.service import AssistantService


class ChatIn(BaseModel):
    user_id: int
    message: str = Field(min_length=1, max_length=2000)
    session_id: str | None = None
    plan: bool = False


class DecideIn(BaseModel):
    session_id: str
    approved: bool


def default_service() -> AssistantService:
    from agentkit.llm import GroqLLM

    data = os.getenv("AGENT_DATA_DIR", "data/runtime")
    os.makedirs(data, exist_ok=True)
    return AssistantService(GroqLLM, db_path=f"{data}/company.db", memory_path=f"{data}/memory.db")


app = FastAPI(title="Atelier Nord assistant — agents from scratch", version="1.0.0")
app.state.service = None


def service() -> AssistantService:
    if app.state.service is None:  # created on first use: tests inject a service with a scripted LLM
        app.state.service = default_service()
    return app.state.service


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/users")
def list_users() -> list[dict]:
    return [u.__dict__ for u in service().users()]


@app.post("/chat")
def chat(body: ChatIn) -> dict:
    try:
        return service().chat(body.user_id, body.message, body.session_id, body.plan)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc


@app.post("/decide")
def decide(body: DecideIn) -> dict:
    try:
        return service().decide(body.session_id, body.approved)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc


@app.get("/memories/{user_id}")
def memories(user_id: int) -> list[str]:
    return service().memories(user_id)
