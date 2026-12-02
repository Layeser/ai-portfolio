"""Paired comparisons of two configurations on the same utterances, with a bootstrap 95 % interval.

    python -m stt.compare        -> reports/comparisons.json

The WER difference is resampled by utterance (paired: both systems are scored on the same resampled set), so an
interval that contains zero means the two cannot be told apart on these 300 sentences per language.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import jiwer
from stt.text import normalize

REP = Path(__file__).resolve().parents[2] / "reports"
PAIRS = [("fw-turbo-fp16", "groq-turbo"), ("fw-turbo-int8", "fw-turbo-fp16"), ("fw-small-int8", "fw-small-fp16"),
         ("hf-small-fp16", "fw-small-fp16"), ("fw-small-int8-cpu", "fw-small-fp16"),
         ("fw-small-fp16", "fw-turbo-fp16")]


def errors(runs: list[dict]) -> dict[str, tuple[int, int]]:
    out = {}
    for r in runs:
        ref, hyp = normalize(r["ref"]), normalize(r["hyp"])
        if ref:
            m = jiwer.process_words(ref, hyp or "<empty>")
            out[r["id"]] = (m.substitutions + m.deletions + m.insertions, len(ref.split()))
    return out


def paired(a: dict, b: dict, ids: list[str], n: int = 2000, seed: int = 0) -> dict:
    def wer(sample, e):
        return sum(e[i][0] for i in sample) / sum(e[i][1] for i in sample)

    rng = random.Random(seed)
    diffs = sorted(wer(s, a) - wer(s, b) for s in ([rng.choice(ids) for _ in ids] for _ in range(n)))
    return {"diff": round(wer(ids, a) - wer(ids, b), 4), "ci95": [round(diffs[int(0.025 * n)], 4),
                                                                  round(diffs[int(0.975 * n)], 4)]}


def main() -> None:
    runs = {p.stem.removeprefix("asr_"): json.loads(p.read_text())["runs"] for p in REP.glob("asr_*.json")}
    out = []
    for x, y in PAIRS:
        if x not in runs or y not in runs:
            continue
        ex, ey = errors(runs[x]), errors(runs[y])
        row = {"a": x, "b": y}
        for lang in ("fr", "en"):
            ids = [i for i in ex if i.startswith(lang) and i in ey]
            row[lang] = paired(ex, ey, ids)
        out.append(row)
        print(row)
    (REP / "comparisons.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
