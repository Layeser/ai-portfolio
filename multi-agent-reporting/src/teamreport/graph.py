"""A supervisor and three specialist agents, as a LangGraph state graph.

    supervisor ──► statistics (tool-calling agent: computes every indicator in code)
        ▲     ──► analyst    (interprets the indicators, no tool, no new number)
        │     ──► writer     (writes the report from the two previous outputs)
        └─────── verifier   (code, not an LLM: every number traced, every section present)

The supervisor is an LLM that chooses the next agent with a structured output. Code still guards the order: an agent
whose inputs do not exist yet cannot be called, a failed verification sends the report back to the writer at most twice,
and the run stops after a fixed number of steps. Every node appends what it did to a trace, shown live in the UI.
"""

from __future__ import annotations

import operator
import time
from typing import Annotated, Literal, TypedDict

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from teamreport import data as D
from teamreport.verify import verify

MAX_STEPS = 10
MAX_REVISIONS = 2
Worker = Literal["statistics", "analyst", "writer", "verifier", "FINISH"]


class Route(BaseModel):
    """The supervisor's decision."""

    next: Worker = Field(description="the agent to call next, or FINISH when the report is verified")
    reason: str = Field(description="one short sentence")


class State(TypedDict, total=False):
    request: str
    description: str
    statistics: str  # the agent's summary
    statistics_raw: str  # exact tool outputs: the only numbers the report may quote
    analysis: str
    report: str
    verdict: dict
    feedback: str
    revisions: int
    steps: int
    next: str
    trace: Annotated[list[dict], operator.add]


def _text(msg) -> str:
    c = msg.content
    if isinstance(c, list):
        c = "\n".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in c)
    return str(c).strip()


def _usage(msgs) -> dict:
    tokens = {"input": 0, "output": 0}
    for m in msgs:
        u = getattr(m, "usage_metadata", None) or {}
        tokens["input"] += u.get("input_tokens", 0)
        tokens["output"] += u.get("output_tokens", 0)
    return tokens


SUPERVISOR = (
    "Tu es le superviseur d'une équipe qui produit un rapport d'activité. Tu ne calcules ni n'écris rien toi-même : "
    "tu choisis l'agent suivant. Ordre attendu : statistics (calcule les indicateurs), analyst (les interprète), "
    "writer (rédige le rapport), verifier (contrôle le rapport). Si le contrôle échoue, renvoie au writer. Quand le "
    "rapport est vérifié, réponds FINISH.")
STATISTICS = (
    "Tu es l'agent statistique. Appelle les trois outils (par mois, par produit, synthèse), puis résume en quelques "
    "lignes. Ne modifie aucun chiffre renvoyé par un outil et n'en invente aucun.")
ANALYST = (
    "Tu es l'analyste business. À partir des indicateurs fournis, identifie la tendance, le produit qui porte la "
    "croissance, les produits en recul, deux points de vigilance et trois actions concrètes. Cite uniquement des chiffres "
    "présents dans les indicateurs, sans en calculer de nouveaux. 200 mots au plus.")
WRITER = (
    "Tu es le rédacteur. Écris en français un rapport d'activité clair, en Markdown, avec exactement ces parties : "
    "## Synthèse, ## Chiffres clés, ## Analyse, ## Recommandations. Reprends les chiffres tels qu'ils sont fournis, "
    "sans en calculer ni en arrondir de nouveaux. Sois concis : 300 mots au plus, cinq à huit chiffres clés.")


def build(llm: BaseChatModel, rows: list[D.Row]):
    """Compile the graph for one dataset. `llm` is any chat model with tool calling and structured output."""

    @tool
    def revenue_by_month() -> str:
        """Chiffre d'affaires, commandes et clients de chaque mois."""
        return D.text_by_month(rows)

    @tool
    def revenue_by_product() -> str:
        """Chiffre d'affaires, commandes, panier moyen et évolution du premier au dernier mois, par produit."""
        return D.text_by_product(rows)

    @tool
    def sales_summary() -> str:
        """Total, moyenne mensuelle, minimum, maximum, écart-type, évolution globale et variations mensuelles."""
        return D.text_summary(rows)

    tools = {t.name: t for t in (revenue_by_month, revenue_by_product, sales_summary)}
    stats_agent = create_agent(model=llm, tools=list(tools.values()), system_prompt=STATISTICS, name="statistics")
    router = llm.with_structured_output(Route)

    def supervisor(state: State) -> dict:
        t0 = time.perf_counter()
        steps = state.get("steps", 0) + 1
        verdict = state.get("verdict")
        status = (f"indicateurs : {'oui' if state.get('statistics') else 'non'} ; analyse : "
                  f"{'oui' if state.get('analysis') else 'non'} ; rapport : {'oui' if state.get('report') else 'non'} ; "
                  f"contrôle : {('réussi' if verdict['ok'] else 'échoué') if verdict else 'pas encore'} ; "
                  f"révisions : {state.get('revisions', 0)}/{MAX_REVISIONS}")
        route = router.invoke([SystemMessage(SUPERVISOR), HumanMessage(f"Demande : {state['request']}\nÉtat : {status}")])
        choice, note = route.next, route.reason
        # Code guards the plan: prerequisites, revision budget, step budget.
        needed = ("statistics" if not state.get("statistics") else "analyst" if not state.get("analysis")
                  else "writer" if not state.get("report") else "verifier" if not verdict else None)
        if verdict and not verdict["ok"] and state.get("revisions", 0) < MAX_REVISIONS and choice != "writer":
            needed = "writer"
        if verdict and (verdict["ok"] or state.get("revisions", 0) >= MAX_REVISIONS):
            needed = "FINISH"
        overridden = needed is not None and choice != needed
        if overridden:
            choice = needed
        if steps >= MAX_STEPS:
            choice, overridden = "FINISH", True
        event = {"node": "supervisor", "ms": (time.perf_counter() - t0) * 1000, "decision": choice, "reason": note,
                 "guard_override": overridden}
        return {"next": choice, "steps": steps, "trace": [event]}

    def statistics(state: State) -> dict:
        t0 = time.perf_counter()
        out = stats_agent.invoke({"messages": [HumanMessage(f"{state['request']}\nDonnées : {state['description']}")]},
                                 config={"recursion_limit": 12})
        msgs = out["messages"]
        called = [m.name for m in msgs if isinstance(m, ToolMessage)]
        raw = {m.name: _text(m) for m in msgs if isinstance(m, ToolMessage)}
        for name, t in tools.items():  # an indicator the agent forgot is still available to the verifier
            raw.setdefault(name, t.invoke({}))
        event = {"node": "statistics", "ms": (time.perf_counter() - t0) * 1000, "tools_called": called,
                 "tool_outputs": raw, "tokens": _usage(msgs)}
        return {"statistics": _text(msgs[-1]), "statistics_raw": "\n".join(raw.values()), "trace": [event]}

    def analyst(state: State) -> dict:
        t0 = time.perf_counter()
        msg = llm.invoke([SystemMessage(ANALYST), HumanMessage(f"Indicateurs :\n{state['statistics_raw']}")])
        event = {"node": "analyst", "ms": (time.perf_counter() - t0) * 1000, "tokens": _usage([msg])}
        return {"analysis": _text(msg), "trace": [event]}

    def writer(state: State) -> dict:
        t0 = time.perf_counter()
        prompt = (f"Demande : {state['request']}\n\nIndicateurs :\n{state['statistics_raw']}\n\n"
                  f"Analyse :\n{state['analysis']}")
        if state.get("feedback"):
            prompt += f"\n\nVersion précédente refusée par le contrôle : {state['feedback']}\n\n{state['report']}"
        msg = llm.invoke([SystemMessage(WRITER), HumanMessage(prompt)])
        revisions = state.get("revisions", 0) + (1 if state.get("report") else 0)
        event = {"node": "writer", "ms": (time.perf_counter() - t0) * 1000, "revision": revisions,
                 "tokens": _usage([msg])}
        return {"report": _text(msg), "revisions": revisions, "verdict": None, "trace": [event]}

    def verifier(state: State) -> dict:
        t0 = time.perf_counter()
        v = verify(state["report"], state["statistics_raw"])
        event = {"node": "verifier", "ms": (time.perf_counter() - t0) * 1000, "ok": v.ok,
                 "untraced": v.untraced, "missing_sections": v.missing_sections}
        return {"verdict": {"ok": v.ok, "untraced": v.untraced, "missing": v.missing_sections},
                "feedback": v.feedback(), "trace": [event]}

    g = StateGraph(State)
    for name, fn in (("supervisor", supervisor), ("statistics", statistics), ("analyst", analyst),
                     ("writer", writer), ("verifier", verifier)):
        g.add_node(name, fn)
    g.add_edge(START, "supervisor")
    g.add_conditional_edges("supervisor", lambda s: s["next"],
                            {"statistics": "statistics", "analyst": "analyst", "writer": "writer",
                             "verifier": "verifier", "FINISH": END})
    for name in ("statistics", "analyst", "writer", "verifier"):
        g.add_edge(name, "supervisor")
    return g.compile()


def initial_state(request: str, rows: list[D.Row]) -> State:
    return {"request": request, "description": D.describe(rows), "revisions": 0, "steps": 0, "trace": []}


def groq_model(model: str = "qwen/qwen3.8-27b", temperature: float = 0.0):
    """The chat model used by default: an open-weight model on Groq (GROQ_API_KEY in .env)."""
    import os

    from dotenv import load_dotenv
    from langchain_groq import ChatGroq

    load_dotenv()
    if not os.getenv("GROQ_API_KEY"):
        raise RuntimeError("GROQ_API_KEY is not set: copy .env.example to .env and add a free key "
                           "(https://console.groq.com/keys).")
    return ChatGroq(model=model, temperature=temperature, max_retries=6, reasoning_format="hidden", max_tokens=900)


def run(request: str, rows: list[D.Row], llm: BaseChatModel | None = None) -> State:
    app = build(llm or groq_model(), rows)
    return app.invoke(initial_state(request, rows), config={"recursion_limit": 40})


_ = AIMessage  # re-exported for tests that script replies
