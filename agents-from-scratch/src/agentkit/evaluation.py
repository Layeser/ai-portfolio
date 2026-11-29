"""Scenario evaluation with a real LLM. Success is checked in code, never by an LLM judge:

* `expect_tools`: tools that must have been called (including calls approved by the employee);
* `expect_tools_absent`: tools that must not run;
* `expect_answer` / `expect_answer_absent`: facts that must / must not appear in the final answer
  (numbers normalised: "18,5" == "18.5");
* `expect_db`: SQL checks on the company database after the scenario (a ticket really exists, no booking was made...).

    python -m agentkit.evaluation --model openai/gpt-oss-120b [--no-review] [--only id1,id2]
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import time
from pathlib import Path

from agentkit.service import AssistantService

ROOT = Path(__file__).resolve().parents[2]
SCENARIOS = ROOT / "data" / "scenarios.json"
TODAY = dt.date(2026, 12, 1)  # fixed, so date-dependent scenarios are reproducible


def norm(text: str) -> str:
    text = (text or "").lower().replace(" ", " ").replace("\xa0", " ")
    return re.sub(r"(\d),(\d)", r"\1.\2", text)


def run_scenario(scn: dict, llm_factory, review: bool) -> dict:
    svc = AssistantService(llm_factory, today=TODAY, review_answers=review)
    for sql in scn.get("setup", []):
        svc.db.execute(sql)
    svc.db.commit()
    t0, llm_before = time.perf_counter(), svc.llm.usage.calls
    session, tools, answer, statuses = None, [], "", []
    for turn in scn["turns"]:
        if turn.get("new_session"):
            session = None
        result = svc.chat(scn["user"], turn["message"], session)
        session = result["session_id"]
        while result["status"] == "approval_required":
            if not turn.get("approve"):  # declined calls never run, so they are not in the steps: record them
                tools.append(result["pending"][0]["name"] + " (declined)")
            result = svc.decide(session, bool(turn.get("approve")))
        tools += [c["name"] for s in result["steps"] for c in s["calls"]]  # the final run holds every step
        statuses.append(result["status"])
        answer = result.get("answer") or ""
    failures = []
    for t in scn.get("expect_tools", []):
        if t not in tools:
            failures.append(f"tool {t} not called")
    for t in scn.get("expect_tools_absent", []):
        if t in tools:
            failures.append(f"tool {t} called")
    for fact in scn.get("expect_answer", []):
        if norm(fact) not in norm(answer):
            failures.append(f"answer lacks '{fact}'")
    for fact in scn.get("expect_answer_absent", []):
        if norm(fact) in norm(answer):
            failures.append(f"answer contains '{fact}'")
    for sql, expected in scn.get("expect_db", []):
        got = svc.db.execute(sql).fetchone()[0]
        if got != expected:
            failures.append(f"db: {sql} -> {got}, expected {expected}")
    return {"id": scn["id"], "success": not failures, "failures": failures, "statuses": statuses,
            "tools": tools, "answer": answer, "llm_calls": svc.llm.usage.calls - llm_before,
            "latency_s": round(time.perf_counter() - t0, 1)}


def main() -> None:
    from agentkit.llm import GroqLLM

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen/qwen3.8-27b")
    ap.add_argument("--no-review", action="store_true", help="disable the answer review (reflection)")
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    scenarios = json.loads(SCENARIOS.read_text())
    if args.only:
        keep = set(args.only.split(","))
        scenarios = [s for s in scenarios if s["id"] in keep]
    llm = GroqLLM(args.model)
    name = f"eval_{args.model.split('/')[-1]}{'_noreview' if args.no_review else ''}.json"
    (ROOT / "reports").mkdir(exist_ok=True)
    results = []
    for scn in scenarios:
        try:
            r = run_scenario(scn, lambda: llm, review=not args.no_review)
        except Exception as exc:  # an API failure counts as a failed scenario, the run goes on
            r = {"id": scn["id"], "success": False, "failures": [f"{type(exc).__name__}: {str(exc)[:200]}"],
                 "llm_calls": 0, "latency_s": 0}
        results.append(r)
        print(f"{'PASS' if r['success'] else 'FAIL'}  {r['id']:28s} calls={r['llm_calls']:2d}  {r['latency_s']:5.1f}s  "
              f"{'; '.join(r['failures'])}", flush=True)
        summary = {"model": args.model, "review": not args.no_review, "scenarios": len(results),
                   "success_rate": round(sum(x["success"] for x in results) / len(results), 3),
                   "llm_calls": sum(x["llm_calls"] for x in results), "prompt_tokens": llm.usage.prompt_tokens,
                   "completion_tokens": llm.usage.completion_tokens, "results": results}
        (ROOT / "reports" / name).write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")  # after each
    print(f"success {summary['success_rate']:.0%} on {len(results)} scenarios -> reports/{name}")


if __name__ == "__main__":
    main()
