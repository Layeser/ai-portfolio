"""The agent: a LangGraph loop between the LLM and the workspace tools, with a human confirmation before sensitive
actions.

    agent (LLM, tools bound) --tool calls--> [confirm: interrupt if delete / send] --> tools --> agent ...
          \\--no tool call--> answer

The confirmation is its own node, before the tools node: LangGraph re-runs an interrupted node from its start when it
resumes, so nothing with a side effect may run before the interrupt. Each node appends to `trace` (timings, tool calls,
results), which the interface streams live. A run stops after MAX_STEPS LLM calls.
"""

from __future__ import annotations

import json
import operator
import time
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command, interrupt
from voiceagent import clock
from voiceagent.tools import SENSITIVE, build
from voiceagent.workspace import Workspace

MAX_STEPS = 6
LANG_NAME = {"fr": "French", "en": "English"}
FALLBACK = {"fr": "Désolé, je n'ai pas réussi à le faire.", "en": "Sorry, I could not do that."}

SYSTEM = """You are a voice assistant. You manage the user's tasks, calendar, reminders, notes and e-mail drafts \
with your tools. The user's words come from speech recognition and may contain recognition errors: interpret them \
sensibly.

Now: {now}

Rules:
- Use the tools for anything that reads or changes the workspace; never pretend an action was done.
- Resolve relative dates and times yourself ("tomorrow at 3 pm" -> date YYYY-MM-DD, time 15:00).
- To act on an existing task, first get its id with find_tasks.
- E-mails: write them with draft_email. If the user asked to send ("send", "envoie"), call send_email on that draft \
right away, in the same turn: the interface itself asks the user to confirm, so do not ask in words. If they only \
asked for a draft, do not send.
- Deleting a task: call delete_task directly once you have the id; the interface asks for confirmation.
- Reply in {language}, in one or two short sentences meant to be spoken: no markdown, no lists, no ids, no emojis.
- If the request is unclear or outside what your tools can do, say so briefly."""


class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    trace: Annotated[list[dict], operator.add]
    lang: str
    steps: int
    approvals: dict


def recent(messages: list[AnyMessage], turns: int = 4) -> list[AnyMessage]:
    """The last `turns` user turns with everything after them: memory across turns, cut at a turn boundary so that a
    tool result is never separated from the call that produced it."""
    starts = [i for i, m in enumerate(messages) if isinstance(m, HumanMessage)]
    return messages[starts[-turns]:] if len(starts) > turns else messages


def compact(result) -> str:
    text = json.dumps(result, ensure_ascii=False, default=str)
    return text if len(text) < 2000 else text[:2000] + "..."


def build_graph(llm, ws: Workspace, checkpointer=None):
    tools = {t.name: t for t in build(ws)}
    model = llm.bind_tools(list(tools.values()))

    def agent(state: State) -> dict:
        lang = state.get("lang") or "en"
        steps = state.get("steps", 0)
        if steps >= MAX_STEPS:
            msg = AIMessage(FALLBACK[lang])
            return {"messages": [msg], "trace": [{"node": "agent", "answer": msg.content, "note": "step limit"}]}
        system = SystemMessage(SYSTEM.format(now=clock.describe(lang), language=LANG_NAME.get(lang, "English")))
        t0 = time.perf_counter()
        try:
            msg = model.invoke([system, *recent(state["messages"])])
        except Exception as exc:  # noqa: BLE001 - a provider error must end the turn politely, not crash it
            msg = AIMessage(FALLBACK[lang])
            return {"messages": [msg], "steps": steps + 1,
                    "trace": [{"node": "agent", "ms": round((time.perf_counter() - t0) * 1000),
                               "answer": msg.content, "error": f"{type(exc).__name__}: {exc}"[:300]}]}
        event = {"node": "agent", "ms": round((time.perf_counter() - t0) * 1000)}
        if msg.tool_calls:
            event["tool_calls"] = [{"name": c["name"], "args": c["args"]} for c in msg.tool_calls]
        else:
            event["answer"] = msg.content
        return {"messages": [msg], "steps": steps + 1, "trace": [event], "approvals": {}}

    def route(state: State) -> str:
        last = state["messages"][-1]
        if not isinstance(last, AIMessage) or not last.tool_calls:
            return END
        return "confirm" if any(c["name"] in SENSITIVE for c in last.tool_calls) else "tools"

    def confirm(state: State) -> dict:
        calls = [c for c in state["messages"][-1].tool_calls if c["name"] in SENSITIVE]
        decision = interrupt({"actions": [{"id": c["id"], "name": c["name"], "args": c["args"],
                                           "detail": describe_action(ws, c)} for c in calls]})
        approve = bool(decision.get("approve")) if isinstance(decision, dict) else bool(decision)
        return {"approvals": {c["id"]: approve for c in calls},
                "trace": [{"node": "confirm", "actions": [c["name"] for c in calls], "approved": approve}]}

    def run_tools(state: State) -> dict:
        out, trace = [], []
        approvals = state.get("approvals") or {}
        for c in state["messages"][-1].tool_calls:
            t0 = time.perf_counter()
            if c["name"] in SENSITIVE and not approvals.get(c["id"]):
                result = {"refused": "The user did not confirm this action. It was not done."}
            elif c["name"] not in tools:
                result = {"error": f"unknown tool {c['name']}"}
            else:
                try:
                    result = tools[c["name"]].invoke(c["args"])
                except Exception as exc:  # noqa: BLE001 - bad arguments go back to the LLM as an error message
                    result = {"error": f"{type(exc).__name__}: {exc}"[:300]}
            out.append(ToolMessage(compact(result), tool_call_id=c["id"], name=c["name"]))
            trace.append({"node": "tool", "name": c["name"], "args": c["args"], "result": result,
                          "ms": round((time.perf_counter() - t0) * 1000, 1)})
        return {"messages": out, "trace": trace}

    g = StateGraph(State)
    g.add_node("agent", agent)
    g.add_node("confirm", confirm)
    g.add_node("tools", run_tools)
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", route, ["confirm", "tools", END])
    g.add_edge("confirm", "tools")
    g.add_edge("tools", "agent")
    return g.compile(checkpointer=checkpointer or MemorySaver())


def describe_action(ws: Workspace, call: dict) -> str:
    """What the user is asked to confirm, in words they can check."""
    args = call["args"]
    if call["name"] == "delete_task":
        t = ws.rows("tasks", "id=?", (args.get("task_id"),))
        return f"delete task: {t[0]['title']}" if t else f"delete task #{args.get('task_id')}"
    if call["name"] == "send_email":
        d = ws.rows("drafts", "id=?", (args.get("draft_id"),))
        return f"send e-mail to {d[0]['recipient']}: {d[0]['subject']}" if d else f"send draft #{args.get('draft_id')}"
    return call["name"]


def start_turn(app, thread: str, text: str, lang: str):
    """Stream one user turn: yields the trace events as they happen, then ('pending', actions) if a confirmation is
    needed, or ('answer', text)."""
    cfg = {"configurable": {"thread_id": thread}}
    yield from _stream(app, {"messages": [HumanMessage(text)], "lang": lang, "steps": 0, "trace": []}, cfg)


def resume(app, thread: str, approve: bool):
    cfg = {"configurable": {"thread_id": thread}}
    yield from _stream(app, Command(resume={"approve": approve}), cfg)


def _stream(app, payload, cfg):
    for update in app.stream(payload, cfg, stream_mode="updates"):
        for node, delta in update.items():
            if node == "__interrupt__":
                yield ("pending", delta[0].value["actions"])
                return
            for event in (delta or {}).get("trace", []):
                yield ("trace", event)
    last = app.get_state(cfg).values["messages"][-1]
    yield ("answer", last.content if isinstance(last, AIMessage) else "")
