"""Figures and numbers of docs/bpe_tokenizer.md: compression against vocabulary size, the cost of a training language,
and the unknown words a word-level vocabulary cannot avoid.

    PYTHONPATH=src python scripts/make_bpe_figures.py      # ~2 min on CPU; downloads three public-domain books

Corpora (Project Gutenberg, public domain, saved under data/gutenberg/): Pride and Prejudice (training, English),
The Adventures of Sherlock Holmes (held-out English), Le Comte de Monte-Cristo, tome I (French: first 80 % for
training, last 20 % held out).
"""

from __future__ import annotations

import json
import re
import sys
import urllib.request
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_figures import COLORS, FIG, ROOT, save  # noqa: E402
from mlscratch.nlp.bpe import BPETokenizer  # noqa: E402

MIRROR = "https://mirrors.xmission.com/gutenberg"
BOOKS = {"en_pride": "1/3/4/1342/1342-0.txt", "en_holmes": "1/6/6/1661/1661-0.txt",
         "fr_montecristo": "1/7/9/8/17989/17989-0.txt"}
SIZES = [256, 512, 1024, 2048, 4096, 8192]
SENTENCE = "Mr. Darcy found the unbelievably overcrowded ballroom intolerable."


def book(name: str) -> str:
    path = ROOT / "data" / "gutenberg" / f"{name}.txt"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(f"{MIRROR}/{BOOKS[name]}", path)
    text = path.read_text(encoding="utf-8-sig").replace("\r\n", "\n")
    # Keep the book only: drop the Project Gutenberg header and licence.
    start = re.search(r"\*\*\* START OF.*?\*\*\*", text)
    end = re.search(r"\*\*\* END OF", text)
    return text[start.end() if start else 0 : end.start() if end else len(text)].strip()


def bytes_per_token(tok: BPETokenizer, text: str) -> float:
    return len(text.encode("utf-8")) / len(tok.encode(text))


def words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def main() -> None:
    m: dict = {}
    en_train, en_test = book("en_pride"), book("en_holmes")
    fr = book("fr_montecristo")
    cut = int(0.8 * len(fr))
    fr_train, fr_test = fr[:cut], fr[cut:]
    m["corpus_mb"] = {"en_train": round(len(en_train.encode()) / 1e6, 2), "en_test": round(len(en_test.encode()) / 1e6, 2),
                      "fr_train": round(len(fr_train.encode()) / 1e6, 2), "fr_test": round(len(fr_test.encode()) / 1e6, 2)}

    # 1. Compression against vocabulary size, tokenizer trained on English only.
    curves = {"English, training text": [], "English, unseen book": [], "French, never trained on": []}
    pieces = {}
    for size in SIZES:
        tok = BPETokenizer().train(en_train, size)
        for key, text in zip(curves, (en_train, en_test, fr_test), strict=True):
            curves[key].append(round(bytes_per_token(tok, text), 3))
        pieces[size] = tok.tokens(SENTENCE)
        print(f"  vocab {size}: " + ", ".join(f"{k} {v[-1]}" for k, v in curves.items()))
    m["bytes_per_token_en_tokenizer"] = {"vocab_sizes": SIZES, **curves}
    m["segmentation"] = {str(k): v for k, v in pieces.items()}

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for (label, ys), color, style in zip(curves.items(), COLORS, ["o-", "s--", "^-"], strict=False):
        ax.plot(SIZES, ys, style, color=color, linewidth=1.8, label=label)
    ax.set_xscale("log", base=2)
    ax.set_xticks(SIZES, [str(s) for s in SIZES])
    ax.set_xlabel("vocabulary size (256 bytes + merges)")
    ax.set_ylabel("bytes per token (higher = shorter sequences)")
    ax.set_title("BPE trained on one English novel: each doubling of the vocabulary\n"
                 "shortens the text less, and helps French far less than English")
    ax.legend(frameon=False, fontsize=8)
    save(fig, FIG / "bpe" / "compression.png")

    # 2. The training language: tokens needed for the same held-out text, by tokenizer (vocabulary 4096).
    n = min(len(en_train), len(fr_train)) // 2
    mixes = {"English only": en_train, "French only": fr_train, "half and half": en_train[:n] + "\n" + fr_train[:n]}
    tokens_per_kchar = {}
    for label, text in mixes.items():
        tok = BPETokenizer().train(text, 4096)
        tokens_per_kchar[label] = {lang: round(1000 * len(tok.encode(t)) / len(t), 1)
                                   for lang, t in (("English", en_test), ("French", fr_test))}
        print(f"  trained on {label}: {tokens_per_kchar[label]}")
    m["tokens_per_1000_chars_vocab_4096"] = tokens_per_kchar

    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    width = 0.36
    for j, lang in enumerate(["English", "French"]):
        vals = [tokens_per_kchar[k][lang] for k in mixes]
        bars = ax.bar([i + (j - 0.5) * width for i in range(len(mixes))], vals, width, color=COLORS[j],
                      label=f"held-out {lang} text")
        ax.bar_label(bars, fmt="%.0f", fontsize=8)
    ax.set_xticks(range(len(mixes)), [f"trained on {k}" for k in mixes])
    ax.set_ylabel("tokens per 1,000 characters (lower is better)")
    ax.set_title("Same vocabulary size (4096):\na language absent from training costs more tokens")
    ax.legend(frameon=False, fontsize=8)
    save(fig, FIG / "bpe" / "training_language.png")

    # 3. Word-level vocabulary of the same size: share of the unseen book's words it cannot represent.
    counts = Counter(words(en_train))
    test_words = words(en_test)
    oov = {}
    for size in SIZES[1:]:
        known = {w for w, _ in counts.most_common(size)}
        oov[size] = round(100 * sum(w not in known for w in test_words) / len(test_words), 2)
    m["word_level_unknown_pct_on_unseen_book"] = oov
    m["word_level_distinct_words_in_training"] = len(counts)
    m["bpe_unknown_pct"] = 0.0
    print(f"  word-level unknown words on the unseen book: {oov}")

    out = FIG / "bpe" / "measurements.json"
    out.write_text(json.dumps(m, indent=2, ensure_ascii=False) + "\n")
    print("  wrote", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
