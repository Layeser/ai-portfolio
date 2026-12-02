"""Text normalization and error rates.

WER and CER are computed after the same normalization for the reference and the hypothesis: lower case, unicode
NFKC, typographic apostrophes unified, punctuation removed (apostrophes inside words kept: "l'homme", "don't"),
hyphens split. Accents are kept: in French they carry meaning ("a" / "à").
"""

from __future__ import annotations

import re
import unicodedata

import jiwer

_PUNCT = re.compile(r"[^\w\s']")
_EDGE_APOS = re.compile(r"(^|\s)'+|'+(\s|$)")


def normalize(text: str) -> str:
    t = unicodedata.normalize("NFKC", text).lower()
    t = t.replace("’", "'").replace("‘", "'").replace("`", "'")
    t = t.replace("-", " ").replace("_", " ")
    t = _PUNCT.sub(" ", t)
    t = _EDGE_APOS.sub(" ", t)
    return " ".join(t.split())


def wer(refs: list[str], hyps: list[str]) -> float:
    """Corpus WER: total errors / total reference words (not a mean of per-sentence WERs)."""
    r, h = [normalize(x) for x in refs], [normalize(x) for x in hyps]
    keep = [i for i, x in enumerate(r) if x]
    return jiwer.wer([r[i] for i in keep], [h[i] or "<empty>" for i in keep])


def cer(refs: list[str], hyps: list[str]) -> float:
    r, h = [normalize(x) for x in refs], [normalize(x) for x in hyps]
    keep = [i for i, x in enumerate(r) if x]
    return jiwer.cer([r[i] for i in keep], [h[i] or "<empty>" for i in keep])


def term_found(term: str, hyp: str) -> bool:
    """A domain term counts as recognised if its normalized form appears as whole words in the hypothesis."""
    t, h = normalize(term), normalize(hyp)
    return bool(t) and re.search(rf"(^|\s){re.escape(t)}(\s|$)", h) is not None
