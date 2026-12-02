"""The web server end to end, with a scripted LLM and fake speech models."""

import json

import pytest
from langchain_core.messages import AIMessage
from voiceagent import server, voice


class Scripted:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.model_name = "scripted"

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        return self.replies.pop(0)


class FakeEar:
    name = "fake whisper"

    def hear(self, audio, lang=None):
        return voice.Heard("supprime la tâche du contrat", "fr", 0.99, 1.0, 12)


def events(body: str) -> list[tuple[str, dict]]:
    out = []
    for block in body.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        out.append((lines["event"], json.loads(lines["data"])))
    return out


@pytest.fixture
def client(monkeypatch):
    from fastapi.testclient import TestClient

    server.SESSIONS.clear()
    monkeypatch.setattr(server, "_llm", Scripted())  # never the real model in tests
    monkeypatch.setattr(voice, "ear", lambda: FakeEar())
    monkeypatch.setattr(voice, "speak", lambda text, lang: (b"RIFF....", 5))
    return TestClient(server.app)


def test_a_typed_turn_streams_heard_trace_answer_state_and_speech(client, monkeypatch):
    llm = Scripted(AIMessage("", tool_calls=[{"name": "add_task", "args": {"title": "acheter du pain"}, "id": "1"}]),
                   AIMessage("C'est noté."))
    monkeypatch.setattr(server, "_llm", llm)
    sid = client.post("/api/session").json()["session"]
    r = client.post("/api/turn", data={"session": sid, "text": "Ajoute une tâche : acheter du pain"})
    ev = events(r.text)
    kinds = [k for k, _ in ev]
    assert kinds[0] == "heard" and ev[0][1]["lang"] == "fr" and ev[0][1]["typed"]
    assert kinds.count("trace") == 3 and "answer" in kinds and "speech" in kinds and kinds[-1] == "done"
    state = [d for k, d in ev if k == "state"][-1]
    assert any(t["title"] == "acheter du pain" for t in state["tasks"])


def test_a_spoken_sensitive_action_waits_for_confirmation_then_resumes(client, monkeypatch):
    llm = Scripted(AIMessage("", tool_calls=[{"name": "delete_task", "args": {"task_id": 3}, "id": "d"}]),
                   AIMessage("Supprimée."))
    monkeypatch.setattr(server, "_llm", llm)
    monkeypatch.setattr(voice, "decode", lambda raw: __import__("numpy").zeros(16000, "float32"))
    sid = client.post("/api/session").json()["session"]
    r = client.post("/api/turn", data={"session": sid}, files={"audio": ("a.webm", b"x" * 3000, "audio/webm")})
    ev = events(r.text)
    assert ev[0][0] == "heard" and ev[0][1]["text"] == "supprime la tâche du contrat"
    pending = [d for k, d in ev if k == "pending"][0]
    assert pending[0]["detail"] == "delete task: Relire le contrat de Dupont"
    ev2 = events(client.post("/api/confirm", data={"session": sid, "approve": "true", "lang": "fr"}).text)
    state = [d for k, d in ev2 if k == "state"][-1]
    assert all("contrat" not in t["title"] for t in state["tasks"])


def test_language_of_typed_text():
    assert server.guess_lang("Ajoute une réunion demain à 15h") == "fr"
    assert server.guess_lang("What do I have tomorrow?") == "en"


def test_empty_request_is_rejected(client):
    sid = client.post("/api/session").json()["session"]
    assert client.post("/api/turn", data={"session": sid}).status_code == 422
