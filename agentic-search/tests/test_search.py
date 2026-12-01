"""Fusion, BM25, scoring rules and the agent graph with a scripted model. No Docker, no GPU, no network."""

import numpy as np
import pytest
from agsearch import graph as G
from agsearch.corpus import Passage, Question, normalize
from agsearch.evaluation import correct, f1, hit
from agsearch.stores import Hit, Hybrid, MemoryBM25, MemoryDense, rrf
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda

PS = [Passage("p0", "Abraham Lincoln was the 16th president of the United States."),
      Passage("p1", "John Wilkes Booth assassinated Lincoln at Ford's Theatre in 1865."),
      Passage("p2", "Kangaroos are marsupials; a roo is a kangaroo in Australian English."),
      Passage("p3", "Liechtenstein is the smallest German-speaking country in the world.")]


def fake_embed(text):  # bag of letters: enough to make "similar" texts close
    v = np.zeros(26, dtype=np.float32)
    for c in text.lower():
        if "a" <= c <= "z":
            v[ord(c) - 97] += 1
    return v / (np.linalg.norm(v) or 1)


VECS = np.stack([fake_embed(p.text) for p in PS])


class Scripted(BaseChatModel):
    plans: list
    answers: list

    @property
    def _llm_type(self):
        return "scripted"

    def _generate(self, messages, stop=None, run_manager=None, **kw):
        return ChatResult(generations=[ChatGeneration(message=AIMessage(""))])

    def with_structured_output(self, schema, **kw):
        queue = self.plans if schema is G.Plan else self.answers
        def reply(_):
            item = queue.pop(0)
            if isinstance(item, Exception):
                raise item
            return schema(**item)

        return RunnableLambda(reply)


def stores():
    kw, dense = MemoryBM25(PS), MemoryDense(PS, VECS, fake_embed)
    return {"keyword": kw, "semantic": dense, "hybrid": Hybrid(kw, dense)}


# ------------------------------------------------------------------------------------------------- retrieval
def test_bm25_ranks_the_passage_with_the_rare_terms_first():
    assert MemoryBM25(PS).search("Who assassinated Lincoln?", 2)[0].id == "p1"


def test_rrf_rewards_documents_ranked_well_by_both_lists():
    a = [Hit("x", "", 9, "k"), Hit("y", "", 5, "k"), Hit("z", "", 1, "k")]
    b = [Hit("y", "", 0.9, "s"), Hit("w", "", 0.8, "s"), Hit("x", "", 0.1, "s")]
    fused = rrf([a, b], k=4)
    assert [h.id for h in fused][:2] in (["y", "x"], ["x", "y"]) and {h.id for h in fused} == {"x", "y", "z", "w"}
    assert fused[0].score == pytest.approx(1 / 61 + 1 / 62)  # ranks 1 and 2 (or 2 and 1)


# ----------------------------------------------------------------------------------------------- scoring
def test_scoring_rules():
    yn = Question(0, "Is it true?", "Yes.")
    assert yn.yes_no and correct("Yes, it is.", yn) and not correct("No.", yn) and not correct("Not sure", yn)
    q = Question(1, "Who assassinated Lincoln?", "John Wilkes Booth")
    assert correct("It was John Wilkes Booth.", q) and correct("Booth, John Wilkes", q) and not correct("Lee", q)
    assert hit(PS[1].text, q) and not hit(PS[0].text, q)
    assert f1("the kangaroo", "a kangaroo") == 1.0 and normalize("The U.S.!") == "u s"


# ------------------------------------------------------------------------------------------------- graph
def test_a_found_and_cited_answer_is_accepted_at_the_first_attempt():
    llm = Scripted(plans=[{"strategy": "keyword", "query": "Lincoln assassinated", "reason": "a name"}],
                   answers=[{"found": True, "answer": "John Wilkes Booth", "citations": ["p1"]}])
    s = G.ask(G.build(llm, stores()), "Who assassinated Lincoln?")
    assert s["verdict"]["ok"] and s["attempts"] == 1 and s["tried"] == ["keyword"]
    assert [e["node"] for e in s["trace"]] == ["planner", "searcher", "answerer", "critic"]
    assert s["trace"][1]["hits"][0]["id"] == "p1"


def test_a_failed_attempt_is_retried_once_with_another_strategy():
    llm = Scripted(plans=[{"strategy": "semantic", "query": "roo", "reason": "x"},
                          {"strategy": "semantic", "query": "roo kangaroo", "reason": "the planner repeats itself"}],
                   answers=[{"found": False, "answer": "", "citations": []},
                            {"found": True, "answer": "a kangaroo", "citations": ["p2"]}])
    s = G.ask(G.build(llm, stores()), "What is a roo?")
    assert s["attempts"] == 2 and s["verdict"]["ok"]
    assert s["tried"][0] == "semantic" and s["tried"][1] != "semantic"  # code forced a different strategy


def test_citing_a_passage_that_was_not_retrieved_is_refused():
    llm = Scripted(plans=[{"strategy": "keyword", "query": "Liechtenstein", "reason": "x"}] * 2,
                   answers=[{"found": True, "answer": "Liechtenstein", "citations": ["p99"]}] * 2)
    s = G.ask(G.build(llm, stores()), "Smallest German-speaking country?")
    assert not s["verdict"]["ok"] and "not retrieved" in s["trace"][3]["feedback"] and s["attempts"] == 2


def test_the_fixed_baseline_never_calls_the_planner_model():
    llm = Scripted(plans=[], answers=[{"found": True, "answer": "Liechtenstein", "citations": ["p3"]}])
    s = G.ask(G.build(llm, stores(), fixed="hybrid"), "Smallest German-speaking country?")
    assert s["tried"] == ["hybrid"] and s["verdict"]["ok"]


def test_an_unparseable_answer_does_not_crash_the_run_and_is_retried():
    plans = [{"strategy": "hybrid", "query": "Lincoln assassin", "reason": "r"},
             {"strategy": "keyword", "query": "Lincoln assassinated", "reason": "r"}]
    answers = [ValueError("length limit reached"), {"found": True, "answer": "John Wilkes Booth", "citations": ["p1"]}]
    s = G.ask(G.build(Scripted(plans=plans, answers=answers), stores()), "Who assassinated Lincoln?")
    assert s["attempts"] == 2 and s["verdict"]["ok"] and s["answer"]["answer"] == "John Wilkes Booth"
    assert s["trace"][2]["error"] == "ValueError"
