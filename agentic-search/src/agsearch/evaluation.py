"""Measurements, every score computed in code.

    python -m agsearch.evaluation retrieval                 # hit@k and latency of each back-end, no LLM
    python -m agsearch.evaluation qa --name awq-3b --n 200  # answer accuracy of the model vLLM is serving
    python -m agsearch.evaluation speed --name awq-3b       # throughput and latency of that model under load

A retrieved passage is a hit if it contains the normalized answer (questions answered by yes / no are left out of the
retrieval benchmark, since "yes" proves nothing). An answer is correct if, for yes / no questions, its first word is
the right one, and otherwise if it contains the reference answer or shares at least half of its words (token F1 >= 0.5).
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import subprocess
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from agsearch import corpus
from agsearch.corpus import normalize

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports"


def f1(pred: str, gold: str) -> float:
    p, g = normalize(pred).split(), normalize(gold).split()
    common = sum((Counter(p) & Counter(g)).values())
    if not common:
        return 0.0
    precision, recall = common / len(p), common / len(g)
    return 2 * precision * recall / (precision + recall)


def correct(pred: str, q: corpus.Question) -> bool:
    if q.yes_no:
        words = normalize(pred).split()
        return bool(words) and words[0] == normalize(q.answer)
    return normalize(q.answer) in normalize(pred) or f1(pred, q.answer) >= 0.5


def hit(text: str, q: corpus.Question) -> bool:
    return normalize(q.answer) in normalize(text)


def pct(xs: list[float], p: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))]


def save(name: str, payload: dict) -> None:
    OUT.mkdir(exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in payload.items() if k != "runs"}, indent=1, ensure_ascii=False))


# ----------------------------------------------------------------------------------------------- retrieval
def retrieval(k: int = 5) -> None:
    from agsearch.backends import servers
    from agsearch.stores import timed

    qs = [q for q in corpus.questions() if not q.yes_no]
    stores = {**servers("qdrant"), "pinecone": servers("pinecone")["semantic"]}
    res, tops = {}, {}
    for name, store in stores.items():
        h1 = hk = 0
        ms, tops[name] = [], []
        for q in qs:
            t = timed(store, q.question, k)
            ms.append(t.ms)
            h1 += bool(t.hits) and hit(t.hits[0].text, q)
            hk += any(hit(h.text, q) for h in t.hits)
            tops[name].append([h.id for h in t.hits])
        res[name] = {"hit@1": round(h1 / len(qs), 3), f"hit@{k}": round(hk / len(qs), 3),
                     "p50_ms": round(statistics.median(ms), 1), "p95_ms": round(pct(ms, 0.95), 1)}
        print(name, res[name])
    agree = statistics.mean(len(set(a) & set(b)) / k for a, b in zip(tops["semantic"], tops["pinecone"], strict=True))
    save("retrieval", {"questions": len(qs), "k": k, "backends": res, "qdrant_pinecone_top5_overlap": round(agree, 3)})


# ------------------------------------------------------------------------------------------------------ QA
def gpu_mib() -> int:
    """GPU memory in use (includes whatever else uses the GPU, e.g. the Windows desktop); -1 if unknown."""
    import shutil

    exe = shutil.which("nvidia-smi") or "/usr/lib/wsl/lib/nvidia-smi"
    try:
        out = subprocess.run([exe, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20).stdout
        return int(out.split()[0])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return -1


def weights_gib(container: str = "agentic-search-vllm-1") -> float | None:
    """Memory taken by the model weights, as vLLM reports it when it loads them."""
    import re

    try:
        logs = subprocess.run(["docker", "logs", container], capture_output=True, text=True, timeout=30)
        m = re.findall(r"Model loading took ([\d.]+) GiB", logs.stdout + logs.stderr)
        return float(m[-1]) if m else None
    except (OSError, subprocess.SubprocessError):
        return None


def sample(n: int, split: str) -> list:
    """test: the 200 questions every model is compared on (seed 0). heldout: other questions, never looked at while
    designing, to check a design change decided after reading the test results."""
    qs = corpus.questions()
    test = random.Random(0).sample(qs, n)
    if split == "test":
        return test
    seen = {q.id for q in test}
    return random.Random(1).sample([q for q in qs if q.id not in seen], n)


def qa(name: str, n: int, mode: str, memory: bool, split: str = "test", keep_question: bool = True) -> None:
    from agsearch import graph as G
    from agsearch.backends import memory as mem_stores
    from agsearch.backends import servers
    from agsearch.llm import vllm

    llm = vllm()
    stores = mem_stores() if memory else servers("qdrant")
    app = G.build(llm, stores, fixed="hybrid" if mode == "fixed" else None, keep_question=keep_question)
    qs = sample(n, split)
    runs, t_all = [], time.perf_counter()
    for q in qs:
        t0 = time.perf_counter()
        try:
            s = G.ask(app, q.question)
            ans = s["answer"]
            runs.append({"id": q.id, "question": q.question, "gold": q.answer, "pred": ans["answer"],
                         "found": ans["found"], "correct": correct(ans["answer"], q), "verified": s["verdict"]["ok"],
                         "attempts": s["attempts"], "strategies": s["tried"],
                         "queries": [e["query"] for e in s["trace"] if e["node"] == "planner"],
                         "seconds": round(time.perf_counter() - t0, 2)})
        except Exception as exc:
            runs.append({"id": q.id, "question": q.question, "gold": q.answer, "error": f"{type(exc).__name__}: {exc}"[:200]})
    tag = f"qa_{name}_{mode}" + ("" if keep_question or mode == "fixed" else "-rewrite-only") + \
        ("" if split == "test" else f"_{split}")
    save(tag, {"model": llm.model_name, "name": name, "mode": mode, "split": split, "keep_question": keep_question,
               "questions": n, **summary(runs), "total_seconds": round(time.perf_counter() - t_all, 1),
               "gpu_mib_used": gpu_mib(), "runs": runs})


def summary(runs: list[dict]) -> dict:
    """Scores over all the questions: a run that crashed (e.g. the model looped until the token limit) counts as wrong."""
    ok = [r for r in runs if "error" not in r]
    yn = [r for r in runs if normalize(r["gold"]) in ("yes", "no")]
    by_id = {r["id"] for r in yn}
    n_yn = len(yn)
    return {
        "errors": len(runs) - len(ok),
        "accuracy": round(sum(r.get("correct", False) for r in runs) / max(len(runs), 1), 3),
        "accuracy_yes_no": round(sum(r.get("correct", False) for r in yn) / max(n_yn, 1), 3),
        "accuracy_other": round(sum(r["correct"] for r in ok if r["id"] not in by_id)
                                / max(len(runs) - n_yn, 1), 3),
        "verified_share": round(sum(r.get("verified", False) for r in runs) / max(len(runs), 1), 3),
        "accuracy_when_verified": round(sum(r["correct"] for r in ok if r["verified"])
                                        / max(sum(r["verified"] for r in ok), 1), 3),
        "retried_share": round(sum(r.get("attempts", 0) > 1 for r in runs) / max(len(runs), 1), 3),
        "strategies": dict(Counter(r["strategies"][0] for r in ok)),
        "p50_seconds": round(statistics.median(r["seconds"] for r in ok), 2) if ok else None,
    }


def rescore() -> None:
    """Recompute the scores of every saved QA run (after a change of the scoring rules)."""
    gold = {q.id: q for q in corpus.questions()}
    for p in sorted(OUT.glob("qa_*.json")):
        d = json.loads(p.read_text())
        for r in d["runs"]:  # runs saved before errors kept their question
            r.setdefault("question", gold[r["id"]].question)
            r.setdefault("gold", gold[r["id"]].answer)
        d.update(summary(d["runs"]))
        p.write_text(json.dumps(d, indent=1, ensure_ascii=False) + "\n")
        print(p.stem, {k: d[k] for k in ("accuracy", "errors", "verified_share", "accuracy_when_verified")})


# --------------------------------------------------------------------------------------------------- speed
def speed(name: str, requests: int = 48, concurrency: int = 8, max_tokens: int = 128) -> None:
    import httpx
    from openai import OpenAI

    url = "http://localhost:8000/v1"
    model = httpx.get(f"{url}/models", timeout=10).json()["data"][0]["id"]
    client = OpenAI(base_url=url, api_key="EMPTY")
    prompt = "Explain in a few sentences how a search engine ranks documents for a query."

    def one(_):
        t0 = time.perf_counter()
        r = client.chat.completions.create(model=model, messages=[{"role": "user", "content": prompt}],
                                           max_tokens=max_tokens, temperature=0.0)
        return time.perf_counter() - t0, r.usage.completion_tokens

    one(0)  # warm-up
    t0 = time.perf_counter()
    with ThreadPoolExecutor(concurrency) as pool:
        res = list(pool.map(one, range(requests)))
    wall = time.perf_counter() - t0
    lat = [r[0] for r in res]
    save(f"speed_{name}", {"model": model, "name": name, "requests": requests, "concurrency": concurrency,
                           "max_tokens": max_tokens, "tokens_per_second": round(sum(r[1] for r in res) / wall, 1),
                           "p50_latency_s": round(statistics.median(lat), 2), "p95_latency_s": round(pct(lat, 0.95), 2),
                           "gpu_mib_used": gpu_mib(), "weights_gib": weights_gib()})


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("retrieval")
    sub.add_parser("rescore")
    q = sub.add_parser("qa")
    q.add_argument("--name", required=True)
    q.add_argument("--n", type=int, default=200)
    q.add_argument("--mode", choices=["fixed", "agent"], default="agent")
    q.add_argument("--memory", action="store_true", help="in-memory stores instead of the Docker services")
    q.add_argument("--split", choices=["test", "heldout"], default="test")
    q.add_argument("--rewrite-only", action="store_true", help="search with the planner's query only")
    s = sub.add_parser("speed")
    s.add_argument("--name", required=True)
    a = ap.parse_args()
    if a.cmd == "retrieval":
        retrieval()
    elif a.cmd == "rescore":
        rescore()
    elif a.cmd == "qa":
        qa(a.name, a.n, a.mode, a.memory, a.split, not a.rewrite_only)
    else:
        speed(a.name)


if __name__ == "__main__":
    main()
