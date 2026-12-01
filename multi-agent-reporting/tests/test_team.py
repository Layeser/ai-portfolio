"""Indicators, the number verifier, and the whole graph driven by a scripted model (no API key, no network)."""

from pathlib import Path

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
from teamreport import data as D
from teamreport import graph as G
from teamreport.datasets import company, suite
from teamreport.evaluation import check
from teamreport.verify import numbers, verify

ROOT = Path(__file__).resolve().parents[1]
ROWS = D.load_csv(ROOT / "data" / "ventes.csv")


class Scripted(BaseChatModel):
    """Replays prepared replies: chat messages for agents, Route objects for the supervisor."""

    replies: list
    routes: list

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def _generate(self, messages, stop=None, run_manager=None, **kw) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=self.replies.pop(0))])

    def bind_tools(self, tools, **kw):
        return self

    def with_structured_output(self, schema, **kw):
        return RunnableLambda(lambda _: schema(**self.routes.pop(0)))


def tool_call(name, i):
    return {"name": name, "args": {}, "id": f"call_{i}", "type": "tool_call"}


GOOD = """## Synthèse
Chiffre d'affaires de 438 000 € (+33,8 %), porté par Licence (+140,0 %) ; Conseil recule (-3,1 %).
## Chiffres clés
- Total : 438 k€ · panier moyen 396 €
## Analyse
Licence porte la croissance, Conseil est en recul.
## Recommandations
1. Renforcer Licence. 2. Relancer Conseil. 3. Suivre la Formation."""


# ------------------------------------------------------------------------------------------------ indicators
def test_indicators_on_the_original_sales_file():
    s = D.summary(ROWS)
    assert s["total"] == 438_000 and s["orders"] == 1105
    assert round(s["growth_pct"], 1) == 33.8
    assert D.ground_truth(ROWS) == {"top_growth": "Licence", "declining": ["Conseil"]}


def test_bad_rows_are_rejected():
    with pytest.raises(ValueError):
        D.parse([{"month": "2026-01", "product": "A", "revenue": "-5", "orders": "1", "customers": "1"}])
    with pytest.raises(ValueError):
        D.parse([{"month": "2026-01", "product": "A"}])


def test_synthetic_companies_are_reproducible_and_have_a_clear_answer():
    assert company(3) == company(3)
    for rows in suite(8).values():
        truth = D.ground_truth(rows)
        assert truth["top_growth"] not in truth["declining"] and truth["declining"]


# ------------------------------------------------------------------------------------------------- verifier
def test_number_parser_reads_french_formats():
    text = "1. Total 438 000 € soit 438 k€, +33,8 %, 1,2 M€, en 2026-03, 1 105 commandes"
    assert numbers(text) == [438000, 438000, 33.8, 1_200_000, 1105]


def test_verifier_accepts_traced_numbers_and_refuses_invented_ones():
    stats = D.text_summary(ROWS) + "\n" + D.text_by_product(ROWS)
    assert verify(GOOD, stats).ok
    bad = verify(GOOD.replace("Licence porte", "Licence (+42 %) porte"), stats)
    assert not bad.ok and bad.untraced == [42]
    missing = verify(GOOD.replace("## Recommandations", "## Suite"), stats)
    assert missing.missing_sections == ["Recommandations"]


# ---------------------------------------------------------------------------------------------------- graph
def scripted_team(first_draft: str):
    replies = [
        AIMessage("", tool_calls=[tool_call("revenue_by_month", 1), tool_call("revenue_by_product", 2),
                                  tool_call("sales_summary", 3)]),
        AIMessage("Indicateurs calculés."),  # statistics agent, final message
        AIMessage("Licence porte la croissance, Conseil recule."),  # analyst
        AIMessage(first_draft),  # writer, first draft
        AIMessage(GOOD),  # writer, revision
    ]
    routes = [{"next": n, "reason": "test"} for n in
              ["statistics", "analyst", "writer", "verifier", "FINISH", "verifier", "FINISH"]]
    return Scripted(replies=replies, routes=routes)


def test_a_refused_draft_goes_back_to_the_writer_even_if_the_supervisor_wants_to_stop():
    state = G.run("rapport", ROWS, scripted_team(GOOD.replace("438 k€", "450 k€")))
    assert state["verdict"]["ok"] and state["revisions"] == 1
    verifs = [e for e in state["trace"] if e["node"] == "verifier"]
    assert [v["ok"] for v in verifs] == [False, True] and verifs[0]["untraced"] == [450000]
    sup = [e for e in state["trace"] if e["node"] == "supervisor"]
    assert any(e["guard_override"] and e["decision"] == "writer" for e in sup)  # it said FINISH, code said writer
    stats = next(e for e in state["trace"] if e["node"] == "statistics")
    assert stats["tools_called"] == ["revenue_by_month", "revenue_by_product", "sales_summary"]
    result = check(state, ROWS)
    assert result["verified"] and not result["first_draft_verified"] and result["top_growth_named"]


def test_an_agent_cannot_run_before_its_inputs_exist():
    llm = scripted_team(GOOD)
    llm.routes[0] = {"next": "writer", "reason": "skip ahead"}  # the supervisor tries to write first
    state = G.run("rapport", ROWS, llm)
    first = state["trace"][0]
    assert first["decision"] == "statistics" and first["guard_override"]
    assert state["verdict"]["ok"]
