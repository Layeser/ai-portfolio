"""Figures of docs/image_captioning.md, from the model saved by `python -m mlscratch.captioning.train`.

    PYTHONPATH=src python scripts/make_caption_figures.py      # ~1 min on a GPU, after training

Reads outputs/captioning/{captioner.pt, test_metrics.json}; writes figures/captioning/.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_figures import COLORS, FIG, save  # noqa: E402
from mlscratch.captioning.data import DATA  # noqa: E402
from mlscratch.captioning.train import OUT, Captioner, features  # noqa: E402

OUT_FIG = FIG / "captioning"


def photo(name: str) -> np.ndarray:
    return np.asarray(Image.open(DATA / "Flicker8k_Dataset" / name).convert("RGB").resize((224, 224)))


def wrap(text: str, width: int = 34) -> str:
    lines, line = [], ""
    for w in text.split():
        if len(line) + len(w) + 1 > width:
            lines.append(line)
            line = w
        else:
            line = f"{line} {w}".strip()
    return "\n".join(lines + [line])


def main() -> None:
    metrics = json.loads((OUT / "test_metrics.json").read_text())
    cap = Captioner.load(OUT / "captioner.pt")
    names, feats = features("test")
    m: dict = {}

    # 1. Training curve: loss and dev BLEU-4 per epoch.
    h = metrics["history"]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.plot(h["epoch"], h["loss"], "o-", color=COLORS[0], label="training loss")
    ax.set_xlabel("epoch")
    ax.set_xticks(h["epoch"][::2])
    ax.set_ylabel("training loss (label-smoothed)", color=COLORS[0])
    ax2 = ax.twinx()
    ax2.plot(h["epoch"], h["dev_bleu4"], "s--", color=COLORS[1], label="dev BLEU-4")
    ax2.axvline(h["best_epoch"], color="grey", linewidth=0.8, linestyle=":")
    ax2.set_ylabel("dev BLEU-4 (greedy)", color=COLORS[1])
    ax2.spines["right"].set_visible(True)
    ax.set_title(f"The loss keeps falling; dev BLEU-4 peaks at epoch {h['best_epoch']} (kept)")
    save(fig, OUT_FIG / "training.png")

    # 2. BLEU by method.
    bleu = metrics["bleu"]
    labels = list(bleu)
    short = {"constant caption": "same caption\nfor every photo", "nearest training photo": "nearest\ntraining photo",
             "model, greedy": "model\ngreedy", "model, beam 3": "model\nbeam 3",
             "human (1 caption vs the 4 others)": "human\n(vs 4 others)",
             "model, beam 3, vs the same 4 references": "model, beam 3\n(vs the same 4)"}
    fig, ax = plt.subplots(figsize=(6.8, 3.4))
    width = 0.2
    for j, n in enumerate(["bleu1", "bleu2", "bleu3", "bleu4"]):
        bars = ax.bar([i + (j - 1.5) * width for i in range(len(labels))], [bleu[k][n] for k in labels], width,
                      color=plt.cm.Blues(0.35 + 0.18 * j), label=f"BLEU-{j + 1}")
        if n == "bleu4":
            ax.bar_label(bars, fmt="%.1f", fontsize=7)
    ax.set_xticks(range(len(labels)), [short.get(k, k) for k in labels], fontsize=8)
    ax.set_ylabel("BLEU on the 1,000 test photos")
    ax.set_title("The model beats copying the caption of the nearest training photo")
    ax.legend(frameon=False, fontsize=7, ncol=4)
    save(fig, OUT_FIG / "bleu.png")

    # 3. Captions of test photos: model (beam) and one human caption.
    by_name = {e["image"]: e for e in metrics["examples"]}
    picks = [n for n in names[:20] if n in by_name][:8]
    fig, axes = plt.subplots(2, 4, figsize=(12, 7.6), gridspec_kw={"hspace": 0.3})
    for ax, n in zip(axes.flat, picks, strict=False):
        e = by_name[n]
        ax.imshow(photo(n))
        ax.set_axis_off()
        ax.set_title(f"model: {wrap(e['beam'])}\nhuman: {wrap(e['references'][0])}", fontsize=8, loc="left")
    fig.suptitle("The first eight photos of the test split (never seen in training), no selection", fontsize=10)
    save(fig, OUT_FIG / "examples.png")
    m["examples_shown"] = picks

    # 4. Where the decoder looks: cross-attention of the last layer over the 7×7 regions, word by word.
    pad, bos, eos = cap.ids()
    idx = names.index(picks[0])
    f = feats[idx : idx + 1].to(cap.device)
    ids = cap.model.greedy(f, bos, eos)[0]
    tokens = torch.tensor([[bos] + ids], device=cap.device)
    att = cap.model.cross_attention(f, tokens)[0].cpu().numpy()  # (T, 49): row t predicts token t
    pieces = [cap.tokenizer.vocab[i].decode("utf-8", errors="replace") for i in ids]
    show = list(range(min(len(pieces), 10)))
    fig, axes = plt.subplots(2, 5, figsize=(12, 5.4))
    img = photo(picks[0])
    for ax, t in zip(axes.flat, show, strict=False):
        heat = np.kron(att[t].reshape(7, 7), np.ones((32, 32)))
        ax.imshow(img)
        ax.imshow(heat, cmap="magma", alpha=0.55)
        ax.set_title(f"writing '{pieces[t].strip()}'", fontsize=9)
        ax.set_axis_off()
    for ax in list(axes.flat)[len(show):]:
        ax.set_axis_off()
    fig.suptitle(f"Cross-attention over the 7×7 image regions while writing \"{cap.tokenizer.decode(ids).strip()}\""
                 " (last decoder layer, mean of 8 heads)", fontsize=10)
    save(fig, OUT_FIG / "attention.png")
    m["attention_caption"] = cap.tokenizer.decode(ids).strip()
    (OUT_FIG / "measurements.json").write_text(json.dumps({**{k: v for k, v in metrics.items() if k != "examples"},
                                                          **m}, indent=2) + "\n")
    print("  wrote", OUT_FIG / "measurements.json")


if __name__ == "__main__":
    main()
