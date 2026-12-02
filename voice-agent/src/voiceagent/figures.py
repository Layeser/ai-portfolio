"""README figures from the evaluation reports.   python -m voiceagent.figures"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
REP = ROOT / "reports"
FIG = REP / "figures"
FR, EN = "#257de0", "#f47230"
INK, MUTED, GRID = "#1f2328", "#5c6773", "#e6e8eb"
ASR, AGENT, TTS = "#8b5cf6", "#257de0", "#00b894"


def style(ax, title: str) -> None:
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=10)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.set_axisbelow(True)


def success() -> None:
    rows = [("eval_text_qwen3.8-27b.json", "text\nqwen3.8-27b"), ("eval_text_gpt-oss-20b.json", "text\ngpt-oss-20b"),
            ("eval_voice_gpt-oss-20b_turbo.json", "voice\ngpt-oss-20b"),
            ("eval_noisy_gpt-oss-20b_turbo.json", "voice + babble 10 dB\ngpt-oss-20b")]
    rows = [(json.loads((REP / f).read_text()), label) for f, label in rows if (REP / f).exists()]
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=150)
    w = 0.38
    for i, (lang, color, name) in enumerate((("fr", FR, "French"), ("en", EN, "English"))):
        xs = [k + (i - 0.5) * w for k in range(len(rows))]
        vals = [100 * d[f"success_{lang}"] for d, _ in rows]
        ax.bar(xs, vals, width=w - 0.04, color=color, label=name)
        for x, v in zip(xs, vals, strict=True):
            ax.text(x, v + 1.5, f"{v:.0f}", ha="center", fontsize=8, color=INK)
    ax.set_xticks(range(len(rows)), [label for _, label in rows])
    ax.set_ylim(0, 115)
    ax.set_ylabel("commands done right (%)", color=MUTED, fontsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=2)
    style(ax, "Task success on 40 commands, checked on the workspace state")
    fig.tight_layout()
    fig.savefig(FIG / "success.png")


def latency() -> None:
    files = sorted(REP.glob("latency_*.json"))
    if not files:
        return
    d = json.loads(files[0].read_text())
    runs = d["runs"]
    fig, ax = plt.subplots(figsize=(8, 3.8), dpi=150)
    ys = range(len(runs))
    left = [0.0] * len(runs)
    for key, color, label in (("asr_ms", ASR, "speech → text"), ("agent_ms", AGENT, "agent: LLM + tools"),
                              ("tts_ms", TTS, "text → speech")):
        vals = [r[key] / 1000 for r in runs]
        ax.barh(list(ys), vals, left=left, color=color, height=0.62, label=label, edgecolor="white", linewidth=1)
        left = [a + b for a, b in zip(left, vals, strict=True)]
    ax.set_yticks(list(ys), [r["id"] for r in runs])
    ax.invert_yaxis()
    ax.set_xlabel("seconds from the end of speech to the spoken answer", color=MUTED, fontsize=9)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    style(ax, f"Where a turn's time goes ({d['turns']} spoken commands, median {d['median']['total_ms'] / 1000:.1f} s)")
    fig.tight_layout()
    fig.savefig(FIG / "latency.png")


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    success()
    latency()


if __name__ == "__main__":
    main()
