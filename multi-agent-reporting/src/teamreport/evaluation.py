"""Evaluate the team on companies with a known answer. Every check is done in code.

    python -m teamreport.evaluation              # 8 synthetic companies + the original sales file, on Groq

Per run: is the final report verified (numbers traced, four sections)? Did the first draft already pass? Does the
report name the product that grew most and every product that shrank? How many steps, revisions, tokens, seconds?
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

from teamreport import data as D
from teamreport import graph as G
from teamreport.datasets import suite

REQUEST = "Produis le rapport d’activité à partir des ventes de l’entreprise."
ROOT = Path(__file__).resolve().parents[2]


def section(report: str, title: str) -> str:
    m = re.search(rf"#+\s*{title}(.*?)(?=\n#+\s|\Z)", report, re.S | re.I)
    return m.group(1) if m else ""


def check(state: dict, rows: list[D.Row]) -> dict:
    report, truth = state.get("report", ""), D.ground_truth(rows)
    lead = section(report, "Synthèse") + section(report, "Analyse")
    writers = [e for e in state["trace"] if e["node"] == "writer"]
    verifs = [e for e in state["trace"] if e["node"] == "verifier"]
    tokens = sum(e.get("tokens", {}).get("input", 0) + e.get("tokens", {}).get("output", 0) for e in state["trace"])
    return {
        "verified": bool(state.get("verdict") and state["verdict"]["ok"]),
        "first_draft_verified": bool(verifs and verifs[0]["ok"]),
        "untraced_first_draft": verifs[0]["untraced"] if verifs else None,
        "top_growth_named": truth["top_growth"].lower() in lead.lower(),
        "declining_named": all(p.lower() in report.lower() for p in truth["declining"]),
        "truth": truth,
        "revisions": max((e["revision"] for e in writers), default=0),
        "steps": state.get("steps", 0),
        "guard_overrides": sum(e.get("guard_override", False) for e in state["trace"] if e["node"] == "supervisor"),
        "all_tools_called": all(set(e.get("tools_called", [])) >= {"revenue_by_month", "revenue_by_product",
                                                                    "sales_summary"}
                                for e in state["trace"] if e["node"] == "statistics"),
        "tokens": tokens,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen/qwen3.8-27b")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--out", default=str(ROOT / "reports" / "eval.json"))
    args = ap.parse_args()
    llm = G.groq_model(args.model)
    datasets = {"ventes.csv": D.load_csv(ROOT / "data" / "ventes.csv"), **suite(args.n)}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    runs = []
    for name, rows in datasets.items():
        t0 = time.perf_counter()
        try:
            state = G.run(REQUEST, rows, llm)
            r = {"dataset": name, **check(state, rows), "seconds": round(time.perf_counter() - t0, 1)}
            (out.parent / "runs").mkdir(exist_ok=True)
            (out.parent / "runs" / f"{name}.md").write_text(state.get("report", ""))
        except Exception as exc:  # a failed run is a result, not a crash of the evaluation
            r = {"dataset": name, "error": f"{type(exc).__name__}: {exc}"[:300]}
        runs.append(r)
        print(json.dumps(r, ensure_ascii=False))
        ok = [x for x in runs if "error" not in x]
        summary = {"model": args.model, "runs": len(runs), "errors": len(runs) - len(ok)}
        for k in ("verified", "first_draft_verified", "top_growth_named", "declining_named", "all_tools_called"):
            summary[k] = sum(x[k] for x in ok)
        if ok:
            summary["mean_seconds"] = round(sum(x["seconds"] for x in ok) / len(ok), 1)
            summary["mean_tokens"] = round(sum(x["tokens"] for x in ok) / len(ok))
            summary["guard_overrides"] = sum(x["guard_overrides"] for x in ok)
        out.write_text(json.dumps({"summary": summary, "runs": runs}, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
