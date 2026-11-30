"""The ReAct loop, approvals, guardrails, memory, reflection and planning, driven by a scripted LLM (no API key)."""

import datetime as dt

from agentkit import company
from agentkit.guardrails import Guard, User
from agentkit.llm import ScriptedLLM
from agentkit.memory import LongTermMemory, ShortTermMemory
from agentkit.planning import PlanAndExecute
from agentkit.react import ReActAgent
from agentkit.reflection import AnswerVerifier, ReflectionLoop
from agentkit.service import AssistantService

TODAY = dt.date(2026, 12, 1)
CLAIRE, LUCAS, JULIEN = User(1, "Claire Martin", "employee"), User(5, "Lucas Moreau", "employee"), User(4, "Julien Petit", "manager")


def agent(replies, user=CLAIRE, **kw):
    db = company.connect()
    llm = ScriptedLLM(list(replies))
    return ReActAgent(llm, company.build_tools(user, db, kw.pop("memory", None), TODAY), **kw), llm, db


def call(tool_name, **args):
    import json
    return f"<thought>calling {tool_name}</thought><tools>[{json.dumps({'name': tool_name, 'arguments': args})}]</tools>"


def final(text):
    return f"<thought>I have what I need</thought><final>{text}</final>"


def test_react_calls_a_tool_reads_the_observation_and_answers():
    a, llm, _ = agent([call("get_leave_balance"), final("You have 18.5 paid leave days.")])
    run = a.run("How many leave days do I have?", CLAIRE)
    assert run.status == "answered" and run.answer == "You have 18.5 paid leave days."
    assert run.tools_used() == ["get_leave_balance"]
    assert '"paid_leave_days": 18.5' in llm.seen[1][-1]["content"]  # the observation was sent back to the model


def test_format_and_tool_errors_are_sent_back_and_the_model_recovers():
    a, llm, _ = agent(["I think the answer is 3", call("calculator", expression="__import__('os')"),
                       call("calculator", expression="3 * 140 + 4 * 22"), final("508 euros")])
    run = a.run("Budget?", CLAIRE)
    assert run.answer == "508 euros" and run.steps[0].error.startswith("reply has neither")
    assert "only numbers" in run.steps[1].observations[0]["error"]  # never eval(): the injection is refused
    assert run.steps[2].observations[0]["output"] == 508


def test_step_budget_stops_a_looping_model():
    a, _, _ = agent([call("list_my_tickets")] * 3, max_steps=3)
    run = a.run("loop", CLAIRE)
    assert run.status == "max_steps" and len(run.steps) == 3


def test_action_tools_wait_for_approval_then_run():
    a, _, db = agent([call("create_it_ticket", category="security", description="laptop lost", priority="high"),
                      final("Ticket 1 is open.")])
    run = a.run("I lost my laptop", CLAIRE)
    assert run.status == "approval_required" and run.pending[0].name == "create_it_ticket"
    assert db.execute("SELECT COUNT(*) FROM tickets").fetchone()[0] == 0  # nothing happened before the approval
    run = a.resume(run, approved=True)
    assert run.status == "answered" and db.execute("SELECT COUNT(*) FROM tickets").fetchone()[0] == 1


def test_declined_action_never_runs_and_the_model_is_told():
    a, llm, db = agent([call("create_it_ticket", category="access", description="admin rights"),
                        final("Understood, I did not open the ticket.")])
    run = a.resume(a.run("give me admin", LUCAS), approved=False)
    assert run.answer.startswith("Understood") and db.execute("SELECT COUNT(*) FROM tickets").fetchone()[0] == 0
    assert "declined" in llm.seen[1][-1]["content"]


def test_role_guardrail_and_data_access_rules_hold_whatever_the_model_asks():
    a, _, _ = agent([call("find_employee", name="Lucas"), call("get_leave_balance", employee_id=5),
                     final("I cannot share that.")], user=CLAIRE)
    run = a.run("Lucas's balance?", CLAIRE)
    assert "blocked" in run.steps[0].observations[0]["error"]  # role: employees cannot search the directory
    assert "PermissionError" in run.steps[1].observations[0]["error"]  # data rule inside the tool
    m, _, _ = agent([call("get_leave_balance", employee_id=5), final("4 days")], user=JULIEN)
    assert m.run("Lucas's balance?", JULIEN).steps[0].observations[0]["output"]["paid_leave_days"] == 4.0


def test_tool_call_budget_is_enforced_in_code():
    a, _, _ = agent([call("list_my_tickets"), call("list_my_tickets"), final("done")], guard=Guard(max_tool_calls=1))
    run = a.run("x", CLAIRE)
    assert "budget" in run.steps[1].observations[0]["error"]


def test_long_term_memory_persists_across_sessions_and_users_are_isolated(tmp_path):
    path = tmp_path / "memory.db"
    mem = LongTermMemory(path)
    a, _, _ = agent([call("remember", fact="Works from the Lille office on Mondays"), final("Noted.")], memory=mem,
                    long_term=mem)
    a.run("Remember I work from Lille on Mondays", CLAIRE)
    reopened = LongTermMemory(path)  # a new process: the fact is still there
    assert reopened.search(1, "which office on Monday?") == ["Works from the Lille office on Mondays"]
    assert reopened.search(5, "office Monday") == []
    b, llm, _ = agent([final("Lille.")], memory=reopened, long_term=reopened)
    b.run("Which office on Mondays?", CLAIRE)
    assert "Lille office on Mondays" in llm.seen[0][0]["content"]  # injected into the system prompt


def test_short_term_memory_folds_old_turns_into_a_summary():
    summarizer = ScriptedLLM(["- Claire asked about her leave balance (18.5 days)."])
    stm = ShortTermMemory(max_turns=2, summarizer=summarizer)
    for i in range(3):
        stm.add(f"question {i}", f"answer {i}")
    assert len(stm.turns) == 2 and "18.5" in stm.summary
    assert stm.as_messages()[0]["content"].startswith("Summary of the earlier conversation")


def test_answer_review_sends_an_unsupported_answer_back_once():
    reviewer = ScriptedLLM(["GROUNDED: the answer says 20 days but the tool returned 18.5"])
    a, _, _ = agent([call("get_leave_balance"), final("You have 20 days."), final("You have 18.5 days.")],
                    verifier=AnswerVerifier(reviewer))
    run = a.run("balance?", CLAIRE)
    assert run.answer == "You have 18.5 days." and run.revisions == 1 and "review" in run.steps[1].error


def test_reflection_loop_stops_early_when_all_checks_pass():
    llm = ScriptedLLM(["draft 1", "INSTRUCTIONS: ok\nCORRECTNESS: missing the deadline\nCOMPLETENESS: ok\nCRITIQUE: add it",
                       "draft 2", "INSTRUCTIONS: ok\nCORRECTNESS: ok\nCOMPLETENESS: ok\nCRITIQUE: fine"])
    loop = ReflectionLoop(llm, max_rounds=5)
    assert loop.run("write the e-mail") == "draft 2" and len(loop.history) == 2 and llm.usage.calls == 4


def test_plan_and_execute_runs_each_step_with_previous_results():
    db = company.connect()
    llm = ScriptedLLM(['<plan>["Find the remote-work rule", "Check my leave balance"]</plan>',
                       call("search_policies", query="remote work"), final("2 days per week, 20 euros a month"),
                       call("get_leave_balance"), final("18.5 days"),
                       "Remote work: 2 days/week (20 euros/month). Leave: 18.5 days."])
    a = ReActAgent(llm, company.build_tools(CLAIRE, db, today=TODAY))
    result = PlanAndExecute(llm, a).run("remote work rule and my leave", CLAIRE)
    assert result.plan == ["Find the remote-work rule", "Check my leave balance"]
    assert result.answer.endswith("18.5 days.") and "Step 1" in llm.seen[3][-1]["content"]


def test_company_tools_enforce_business_rules():
    db = company.connect()
    tools = company.build_tools(LUCAS, db, today=TODAY)
    assert "only 4.0 paid days left" in tools.call("request_leave", {"start_date": "2026-12-14",
                                                                      "end_date": "2026-12-18"}).error
    assert tools.call("book_room", {"room": "Seine", "day": "2026-12-03", "start": "09:00", "end": "11:00"}).ok
    assert "already booked" in tools.call("book_room", {"room": "Seine", "day": "2026-12-03", "start": "10:00",
                                                         "end": "10:30"}).error
    assert "at most 4 hours" in tools.call("book_room", {"room": "Seine", "day": "2026-12-04", "start": "08:00",
                                                          "end": "13:00"}).error
    assert tools.call("search_policies", {"query": "hotel Paris"}).output[0]["section"] == "Travel: hotels"


def test_service_and_api_contract():
    from agentkit.api import app
    from fastapi.testclient import TestClient

    llm = ScriptedLLM([call("create_it_ticket", category="hardware", description="new mouse"), final("Ticket opened."),
                       "GROUNDED: ok"])
    app.state.service = AssistantService(lambda: llm, today=TODAY)
    with TestClient(app) as client:
        assert len(client.get("/users").json()) == 5
        r = client.post("/chat", json={"user_id": 1, "message": "I need a mouse"}).json()
        assert r["status"] == "approval_required" and r["pending"][0]["name"] == "create_it_ticket"
        r = client.post("/decide", json={"session_id": r["session_id"], "approved": True}).json()
        assert r["status"] == "answered" and r["answer"] == "Ticket opened."
        assert client.post("/decide", json={"session_id": r["session_id"], "approved": True}).status_code == 404
    app.state.service = None


def test_untagged_text_is_an_answer_only_after_tool_results():
    a, _, _ = agent(["You have X days.", call("get_leave_balance"), "You have 18.5 days."])
    run = a.run("balance?", CLAIRE)
    assert run.steps[0].error and run.answer == "You have 18.5 days."  # the guess before any tool is refused


def test_reasoning_never_reaches_the_employee():
    # The real failure: <final> opened and never closed, after a <thought> block.
    unclosed = "<thought>He has 4 days, the request needs 5.</thought>\n<final>You have 4.0 days left, the request needs 5."
    a, _, _ = agent([call("get_leave_balance"), unclosed])
    run = a.run("leave from 14 to 18 December?", LUCAS)
    assert run.status == "answered" and run.answer == "You have 4.0 days left, the request needs 5."
    # Untagged text after a <thought> block: the answer keeps the text, not the reasoning.
    b, _, _ = agent([call("get_leave_balance"), "<thought>I can answer now.</thought> You have 18.5 days."])
    assert b.run("balance?", CLAIRE).answer == "You have 18.5 days."
    # A reply that is only reasoning is not an answer: the model is asked to follow the format.
    c, _, _ = agent([call("get_leave_balance"), "<thought>still thinking</thought>", final("You have 18.5 days.")])
    run = c.run("balance?", CLAIRE)
    assert run.answer == "You have 18.5 days." and run.steps[1].error.startswith("reply has neither")
