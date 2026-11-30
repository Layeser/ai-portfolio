"""Corpus BLEU (Papineni et al., 2002), the metric of machine translation and image captioning.

    BLEU-N = BP * exp( sum_{n=1..N} (1/N) * log p_n )

p_n is the *clipped* n-gram precision over the whole corpus: each n-gram of a candidate counts as correct at most as
many times as it appears in the reference that contains it most often ("the the the the" does not score on "the cat").
BP, the brevity penalty, punishes candidates shorter than their references, which precision alone would reward:

    BP = 1 if c > r else exp(1 - r / c)

c is the total candidate length, r the sum over sentences of the reference length closest to the candidate's.
"""

from __future__ import annotations

import math
from collections import Counter


def ngrams(tokens: list[str], n: int) -> Counter:
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def corpus_bleu(candidates: list[list[str]], references: list[list[list[str]]], max_n: int = 4) -> float:
    """BLEU-max_n of tokenized candidates, each with one or more tokenized references. Returns a value in [0, 1]."""
    if len(candidates) != len(references):
        raise ValueError("one list of references per candidate")
    matched, total = [0] * max_n, [0] * max_n
    c_len = r_len = 0
    for cand, refs in zip(candidates, references, strict=True):
        c_len += len(cand)
        # Closest reference length; on a tie, the shorter one (the convention of the reference implementation).
        r_len += min((abs(len(r) - len(cand)), len(r)) for r in refs)[1]
        for n in range(1, max_n + 1):
            counts = ngrams(cand, n)
            max_ref: Counter = Counter()
            for r in refs:
                max_ref |= ngrams(r, n)  # element-wise max over references
            matched[n - 1] += sum(min(c, max_ref[g]) for g, c in counts.items())
            total[n - 1] += max(len(cand) - n + 1, 0)
    if c_len == 0 or min(matched) == 0:
        return 0.0
    log_precision = sum(math.log(m / t) for m, t in zip(matched, total, strict=True)) / max_n
    brevity = 1.0 if c_len > r_len else math.exp(1 - r_len / c_len)
    return brevity * math.exp(log_precision)


def bleu_scores(candidates: list[list[str]], references: list[list[list[str]]]) -> dict[str, float]:
    """BLEU-1 to BLEU-4, the four numbers captioning papers report."""
    return {f"bleu{n}": corpus_bleu(candidates, references, n) for n in range(1, 5)}
