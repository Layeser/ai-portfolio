"""README figures, drawn from the JSON reports.   python -m stt.figures"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
REP = ROOT / "reports"
FIG = REP / "figures"
FR, EN = "#257de0", "#f47230"  # categorical slots 1-2: one colour per language, everywhere
INK, MUTED, GRID = "#1f2328", "#5c6773", "#e6e8eb"
LABELS = {"fw-tiny-fp16": "tiny", "fw-base-fp16": "base", "fw-small-fp16": "small", "fw-small-int8": "small int8",
          "fw-small-int8-cpu": "small int8 CPU", "fw-turbo-fp16": "turbo", "fw-turbo-int8": "turbo int8",
          "hf-small-fp16": "small (transformers)", "groq-turbo": "turbo (Groq API)"}


def style(ax, title: str) -> None:
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=10)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def load(pattern: str) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(REP.glob(pattern))]


def models() -> None:
    """WER of each configuration by language (bars), local GPU fp16 models only + the two references."""
    order = ["fw-tiny-fp16", "fw-base-fp16", "fw-small-fp16", "fw-turbo-fp16", "groq-turbo"]
    runs = {d["config"]: d for d in load("asr_*.json")}
    names = [n for n in order if n in runs]
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=150)
    w = 0.38
    for i, (lang, color) in enumerate((("fr", FR), ("en", EN))):
        xs = [k + (i - 0.5) * w for k in range(len(names))]
        vals = [100 * runs[n][lang]["wer"] for n in names]
        ax.bar(xs, vals, width=w - 0.04, color=color, label={"fr": "French", "en": "English"}[lang])
        for x, v in zip(xs, vals, strict=True):
            ax.text(x, v + 0.6, f"{v:.1f}", ha="center", fontsize=8, color=INK)
    ax.set_xticks(range(len(names)), [LABELS[n] for n in names])
    ax.set_ylabel("WER (%)", color=MUTED, fontsize=9)
    ax.legend(frameon=False, fontsize=9)
    style(ax, "Word error rate on FLEURS (300 sentences per language), lower is better")
    fig.tight_layout()
    fig.savefig(FIG / "wer_models.png")


def noise() -> None:
    runs = load("noise_*.json")
    if not runs:
        return
    fig, axes = plt.subplots(1, len(runs), figsize=(4.2 * len(runs), 3.4), dpi=150, sharey=True)
    axes = axes if len(runs) > 1 else [axes]
    for ax, d in zip(axes, runs, strict=True):
        for lang, color in (("fr", FR), ("en", EN)):
            snrs = sorted(d["wer_by_snr"][lang], key=lambda s: -int(s))
            ax.plot(range(len(snrs)), [100 * d["wer_by_snr"][lang][s] for s in snrs], color=color, linewidth=2,
                    marker="o", markersize=5, label={"fr": "French", "en": "English"}[lang])
            ax.set_xticks(range(len(snrs)), [f"{s} dB" for s in snrs])
        ax.set_xlabel("signal-to-noise ratio (babble)", color=MUTED, fontsize=9)
        style(ax, f"Whisper {LABELS[d['config']]}")
    axes[0].set_ylabel("WER (%)", color=MUTED, fontsize=9)
    axes[0].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "noise.png")


def vocab() -> None:
    runs = load("vocab_fw-turbo-int8.json")
    if not runs:
        return
    d = runs[0]
    modes = [("none", "no help"), ("hotwords", "hotwords (term list)"), ("prompt", "prompt (a sentence)")]
    fig, ax = plt.subplots(figsize=(7, 3.4), dpi=150)
    w = 0.38
    for i, (lang, color) in enumerate((("fr", FR), ("en", EN))):
        xs = [k + (i - 0.5) * w for k in range(len(modes))]
        vals = [100 * d["term_recall"][lang][m] for m, _ in modes]
        ax.bar(xs, vals, width=w - 0.04, color=color, label={"fr": "French", "en": "English"}[lang])
        for x, v in zip(xs, vals, strict=True):
            ax.text(x, v + 1.2, f"{v:.0f}", ha="center", fontsize=8, color=INK)
    ax.set_xticks(range(len(modes)), [m[1] for m in modes])
    ax.set_ylim(0, 122)
    ax.set_ylabel("terms recognised (%)", color=MUTED, fontsize=9)
    ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=2)
    style(ax, "Product names in speech (Kubernetes, Qdrant, LangGraph...), Whisper turbo")
    fig.tight_layout()
    fig.savefig(FIG / "vocab.png")


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    models()
    noise()
    vocab()


if __name__ == "__main__":
    main()
