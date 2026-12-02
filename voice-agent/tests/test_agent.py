"""The whole graph with a scripted LLM: no network, no GPU, no audio model."""

import os

import pytest
from langchain_core.messages import AIMessage

os.environ["VOICEAGENT_TODAY"] = "2026-12-02"
os.environ["VOICEAGENT_NOW"] = "09:00"

from voiceagent import agent as A  # noqa: E402
from voiceagent.commands import COMMANDS, check  # noqa: E402
from voiceagent.workspace import Workspace  # noqa: E402


class Scripted:
    """Returns the queued messages in order; an Exception in the queue is raised instead."""

    def __init__(self, *replies):
        self.replies, self.seen = list(replies), []

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        self.seen.append(messages)
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def call(name, **args):
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": f"c-{name}-{len(args)}"}])


def turn(app, text, lang="fr", approve=None):
    out = list(A.start_turn(app, "t", text, lang))
    if out and out[-1][0] == "pending" and approve is not None:
        out += list(A.resume(app, "t", approve))
    return out


@pytest.fixture
def ws():
    w = Workspace.open()
    w.seed()
    return w


def test_a_tool_call_changes_the_workspace_and_the_answer_is_returned(ws):
    llm = Scripted(call("add_task", title="appeler le dentiste", due="2026-12-04", priority="high"),
                   AIMessage("C'est noté."))
    out = turn(A.build_graph(llm, ws), "Ajoute une tâche : appeler le dentiste vendredi")
    assert out[-1] == ("answer", "C'est noté.")
    assert any(t["title"] == "appeler le dentiste" and t["priority"] == "high" for t in ws.rows("tasks"))
    assert [e["node"] for k, e in out if k == "trace"] == ["agent", "tool", "agent"]


def test_the_system_prompt_carries_the_date_and_the_language(ws):
    llm = Scripted(AIMessage("ok"))
    turn(A.build_graph(llm, ws), "hello", "en")
    system = llm.seen[0][0].content
    assert "2026-12-02" in system and "Friday = 2026-12-04" in system and "Reply in English" in system


def test_deleting_asks_first_and_refusing_keeps_the_task(ws):
    tid = ws.find_tasks("contrat")[0]["id"]
    llm = Scripted(call("delete_task", task_id=tid), AIMessage("D'accord, je ne la supprime pas."))
    out = turn(A.build_graph(llm, ws), "Supprime la tâche du contrat", approve=False)
    assert ("pending", [{"id": "c-delete_task-1", "name": "delete_task", "args": {"task_id": tid},
                         "detail": "delete task: Relire le contrat de Dupont"}]) in out
    assert ws.find_tasks("contrat")


def test_deleting_after_approval_removes_the_task(ws):
    tid = ws.find_tasks("contrat")[0]["id"]
    llm = Scripted(call("delete_task", task_id=tid), AIMessage("Supprimée."))
    turn(A.build_graph(llm, ws), "Supprime la tâche du contrat", approve=True)
    assert not ws.find_tasks("contrat")


def test_resuming_after_confirmation_does_not_repeat_other_actions(ws):
    msg = AIMessage("", tool_calls=[{"name": "add_task", "args": {"title": "x"}, "id": "a"},
                                    {"name": "delete_task", "args": {"task_id": 1}, "id": "b"}])
    llm = Scripted(msg, AIMessage("done"))
    turn(A.build_graph(llm, ws), "both", approve=True)
    assert len([t for t in ws.rows("tasks") if t["title"] == "x"]) == 1


def test_a_provider_error_ends_the_turn_with_a_polite_answer(ws):
    llm = Scripted(RuntimeError("tool_use_failed"))
    out = turn(A.build_graph(llm, ws), "Ajoute une tâche", "fr")
    assert out[-1] == ("answer", A.FALLBACK["fr"])
    assert "tool_use_failed" in [e for k, e in out if k == "trace"][0]["error"]


def test_the_loop_stops_after_max_steps(ws):
    llm = Scripted(*[call("list_tasks") for _ in range(A.MAX_STEPS)])
    out = turn(A.build_graph(llm, ws), "boucle", "en")
    assert out[-1] == ("answer", A.FALLBACK["en"])


def test_bad_arguments_go_back_to_the_llm_as_an_error(ws):
    llm = Scripted(call("complete_task", task_id="not a number"), AIMessage("Sorry."))
    out = turn(A.build_graph(llm, ws), "x", "en")
    tool = [e for k, e in out if k == "trace" and e["node"] == "tool"][0]
    assert "error" in tool["result"]


def test_memory_across_turns(ws):
    llm = Scripted(AIMessage("first"), AIMessage("second"))
    app = A.build_graph(llm, ws)
    turn(app, "un", "fr")
    turn(app, "deux", "fr")
    assert [m.content for m in llm.seen[1][1:]] == ["un", "first", "deux"]


def test_find_tasks_matches_words_without_accents(ws):
    assert ws.find_tasks("contrat Dupont")[0]["title"] == "Relire le contrat de Dupont"
    assert ws.find_tasks("RAPPORT mensuel")[0]["title"] == "Envoyer le rapport mensuel"
    assert ws.find_tasks("zzz") == []


def test_checks_of_the_evaluation_set():
    w = Workspace.open()
    w.seed()
    seeded = w.snapshot()
    by_id = {c["id"]: c for c in COMMANDS}
    assert not check(by_id["fr-01"], seeded, seeded, "", False)["ok"]
    w.add_task("Appeler le dentiste", "2026-12-04", "high")
    assert check(by_id["fr-01"], w.snapshot(), seeded, "", False)["ok"]
    assert check(by_id["fr-18"], seeded, seeded, "Je ne peux pas.", False)["ok"]
    assert not check(by_id["fr-18"], w.snapshot(), seeded, "", False)["ok"]
    assert check(by_id["fr-05"], seeded, seeded, "Demain à 10 h, point d'équipe.", False)["ok"]
    assert not check(by_id["fr-07"], seeded, seeded, "", True)["ok"]  # task still there
    w.add_draft("Sarah", "Merci", "...")
    r = check(by_id["fr-09"], w.snapshot(), seeded, "", True)
    assert r["state_ok"] and not r["confirm_ok"]  # drafting only must not ask to send
    assert len(COMMANDS) == 40 and {c["lang"] for c in COMMANDS} == {"fr", "en"}
