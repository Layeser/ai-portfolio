"""The search team, as a LangGraph state graph.

    planner ──► searcher ──► answerer ──► critic ──► END
       ▲                                     │
       └──────── retry with another strategy ┘   (at most once)

* planner (LLM, structured output): chooses the search strategy (keyword, semantic or hybrid) and rewrites the query;
* searcher (code): runs the chosen back-end and records its latency;
* answerer (LLM, structured output): answers from the passages only, citing their ids, or says the answer is absent;
* critic (code): accepts the answer if it is found and cites only retrieved passages; otherwise the planner tries again
  with another strategy, told what failed.

Structured outputs are decoded under a JSON schema (vLLM's guided decoding), so even a 1.5B model cannot break the
format. Every node appends to a trace that the UI shows live.
"""

from __future__ import annotations

import operator
import time
from typing import Annotated, Literal, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from agsearch.stores import Hit, Store, rrf

Strategy = Literal["keyword", "semantic", "hybrid"]
K = 5
MAX_ATTEMPTS = 2


class Plan(BaseModel):
    strategy: Strategy = Field(description="keyword for names, numbers and rare terms; semantic for paraphrased or "
                                           "descriptive questions; hybrid when unsure")
    query: str = Field(description="the search query, rewritten if useful")
    reason: str = Field(description="one short sentence")


class Answer(BaseModel):
    found: bool = Field(description="false if the passages do not contain the answer")
    answer: str = Field(description="short answer; for a yes/no question start with Yes or No")
    citations: list[str] = Field(description="ids of the passages that support the answer, e.g. p12")


class State(TypedDict, total=False):
    question: str
    plan: dict
    hits: list[dict]
    answer: dict
    verdict: dict
    attempts: int
    tried: list[str]
    feedback: str
    trace: Annotated[list[dict], operator.add]


PLANNER = ("You plan a search over Wikipedia passages. Choose the strategy and write the search query. "
           "keyword: exact names, dates, numbers, rare words. semantic: descriptive or paraphrased questions. "
           "hybrid: when unsure. If a previous attempt failed, choose a different strategy.")
ANSWERER = ("Answer the question using only the passages. Give a short answer (a few words); for a yes/no question "
            "start with Yes or No. Cite the ids of the passages you used. If the passages do not contain the answer, "
            "set found to false.")


def build(llm: BaseChatModel, stores: dict[str, Store], fixed: Strategy | None = None, keep_question: bool = True):
    """`stores` maps keyword / semantic / hybrid to a back-end. `fixed` skips the planner (ablation baseline).

    `keep_question`: search with the user's question as well as the planner's rewrite, fused with RRF. Measured: the
    rewrite alone lost passages that the original wording found (hit@5 0.607 against 0.65, 3B model)."""
    planner_llm = llm.with_structured_output(Plan, method="json_schema")
    answer_llm = llm.with_structured_output(Answer, method="json_schema")

    def planner(state: State) -> dict:
        t0 = time.perf_counter()
        tried = state.get("tried", [])
        if fixed:
            plan = Plan(strategy=fixed, query=state["question"], reason="fixed strategy (baseline)")
        else:
            note = (f"\nPrevious attempt with {', '.join(tried)} failed: {state.get('feedback', '')}" if tried else "")
            try:
                plan = planner_llm.invoke([SystemMessage(PLANNER), HumanMessage(f"Question: {state['question']}{note}")])
            except Exception as exc:  # e.g. a small model looping until the token limit: fall back, do not crash
                plan = Plan(strategy="hybrid", query=state["question"], reason=f"planner failed ({type(exc).__name__})")
            if plan.strategy in tried:  # code guarantees a real second attempt
                plan.strategy = next(s for s in ("hybrid", "keyword", "semantic") if s not in tried)
        event = {"node": "planner", "ms": (time.perf_counter() - t0) * 1000, **plan.model_dump()}
        return {"plan": plan.model_dump(), "tried": tried + [plan.strategy], "trace": [event]}

    def searcher(state: State) -> dict:
        t0 = time.perf_counter()
        store = stores[state["plan"]["strategy"]]
        query = state["plan"]["query"]
        if keep_question and query.strip().lower() != state["question"].strip().lower():
            hits: list[Hit] = rrf([store.search(query, 20), store.search(state["question"], 20)], K)
        else:
            hits = store.search(query, K)
        event = {"node": "searcher", "ms": (time.perf_counter() - t0) * 1000, "backend": store.name,
                 "hits": [{"id": h.id, "score": round(h.score, 4), "text": h.text[:160]} for h in hits]}
        return {"hits": [h.__dict__ for h in hits], "trace": [event]}

    def answerer(state: State) -> dict:
        t0 = time.perf_counter()
        ctx = "\n".join(f"[{h['id']}] {h['text']}" for h in state["hits"])
        try:
            ans = answer_llm.invoke([SystemMessage(ANSWERER),
                                     HumanMessage(f"Passages:\n{ctx}\n\nQuestion: {state['question']}")])
            error = None
        except Exception as exc:  # unparseable output (token limit reached): no answer, the critic decides
            ans, error = Answer(found=False, answer="", citations=[]), type(exc).__name__
        event = {"node": "answerer", "ms": (time.perf_counter() - t0) * 1000, **ans.model_dump(), "error": error}
        return {"answer": ans.model_dump(), "trace": [event]}

    def critic(state: State) -> dict:
        t0 = time.perf_counter()
        ans, ids = state["answer"], {h["id"] for h in state["hits"]}
        bad = [c for c in ans["citations"] if c not in ids]
        ok = ans["found"] and bool(ans["citations"]) and not bad
        feedback = ("" if ok else "the answer was not found in the passages" if not ans["found"]
                    else f"cited passages that were not retrieved: {bad}" if bad else "no passage cited")
        attempts = state.get("attempts", 0) + 1
        event = {"node": "critic", "ms": (time.perf_counter() - t0) * 1000, "ok": ok, "feedback": feedback,
                 "retry": not ok and attempts < MAX_ATTEMPTS and fixed is None}
        return {"verdict": {"ok": ok, "feedback": feedback}, "feedback": feedback, "attempts": attempts,
                "trace": [event]}

    def after_critic(state: State) -> str:
        return "planner" if (not state["verdict"]["ok"] and state["attempts"] < MAX_ATTEMPTS and fixed is None) else END

    g = StateGraph(State)
    for name, fn in (("planner", planner), ("searcher", searcher), ("answerer", answerer), ("critic", critic)):
        g.add_node(name, fn)
    g.add_edge(START, "planner")
    g.add_edge("planner", "searcher")
    g.add_edge("searcher", "answerer")
    g.add_edge("answerer", "critic")
    g.add_conditional_edges("critic", after_critic, {"planner": "planner", END: END})
    return g.compile()


def ask(app, question: str) -> State:
    return app.invoke({"question": question, "attempts": 0, "tried": [], "trace": []}, config={"recursion_limit": 20})
