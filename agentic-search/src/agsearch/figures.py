"""Figures of the README, from the JSON files in reports/.

    python -m agsearch.figures
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

R = Path(__file__).resolve().parents[2] / "reports"
FIG = R / "figures"
BLUE, ORANGE, GREEN, GREY = "#1f4e79", "#c55a11", "#548235", "#7f7f7f"
plt.rcParams.update({"figure.dpi": 100, "savefig.dpi": 150, "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False})


def load(name: str) -> dict | None:
    p = R / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def retrieval() -> None:
    d = load("retrieval")
    names = {"keyword": "Elasticsearch\nBM25", "semantic": "Qdrant\ndense", "pinecone": "Pinecone Local\ndense",
             "hybrid": "Hybrid\nBM25 + dense (RRF)"}
    b = d["backends"]
    keys = [k for k in ("keyword", "semantic", "pinecone", "hybrid") if k in b]
    x = range(len(keys))
    fig, ax = plt.subplots(figsize=(7, 3.6))
    w = 0.38
    h1 = ax.bar([i - w / 2 for i in x], [b[k]["hit@1"] for k in keys], w, color=BLUE, label="answer in the 1st passage")
    h5 = ax.bar([i + w / 2 for i in x], [b[k]["hit@5"] for k in keys], w, color=ORANGE, label="answer in the top 5")
    ax.bar_label(h1, fmt="%.2f", fontsize=8)
    ax.bar_label(h5, fmt="%.2f", fontsize=8)
    ax.set_xticks(list(x), [f"{names[k]}\n{b[k]['p50_ms']:.0f} ms" for k in keys], fontsize=8)
    ax.set_ylim(0, 0.85)
    ax.set_ylabel(f"share of the {d['questions']} questions")
    ax.set_title("Hybrid retrieval finds the answer most often;\nQdrant and Pinecone agree (same embeddings)", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG / "retrieval.png", facecolor="white")
    plt.close(fig)


def models() -> None:
    rows = []
    for name, label in (("fp16-1.5b", "Qwen2.5-1.5B\nFP16"), ("awq-1.5b", "Qwen2.5-1.5B\nAWQ 4-bit"),
                        ("awq-3b", "Qwen2.5-3B\nAWQ 4-bit")):
        qa, sp = load(f"qa_{name}_fixed"), load(f"speed_{name}")
        if qa and sp:
            rows.append((label, qa["accuracy"], sp["tokens_per_second"], sp.get("weights_gib")))
    if not rows:
        return
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6))
    labels = [f"{r[0]}\n{r[3]:.2f} GiB of weights" if r[3] else r[0] for r in rows]
    for ax, vals, title, color, fmt in ((axes[0], [r[1] for r in rows], "answer accuracy, fixed pipeline (200 questions)", BLUE, "%.3f"),
                                        (axes[1], [r[2] for r in rows], "tokens / s (8 parallel requests)", GREEN, "%.0f")):
        bars = ax.bar(labels, vals, color=color, width=0.55)
        ax.bar_label(bars, fmt=fmt, fontsize=8)
        ax.set_title(title, fontsize=9)
        ax.tick_params(axis="x", labelsize=8)
    fig.suptitle("Same GPU, same pipeline: what 4-bit quantization costs and buys", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "models.png", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    retrieval()
    models()
    print("figures written to", FIG)
