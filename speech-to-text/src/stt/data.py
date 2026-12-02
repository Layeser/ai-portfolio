"""FLEURS test sets (French, English): a fixed sample of utterances, stored as 16 kHz FLAC with a manifest.

    python -m stt.data --n 300

FLEURS (Conneau et al., 2022; CC BY 4.0) is read sentences from FLoRes, recorded by several speakers per language.
The parquet files are downloaded once, sampled with a fixed seed, and deleted: only the sample is kept (~60 MB).
"""

from __future__ import annotations

import argparse
import io
import json
import random
import shutil
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
LANGS = {"fr": "fr_fr", "en": "en_us"}
SR = 16_000


@dataclass(frozen=True)
class Utterance:
    id: str
    lang: str
    path: Path
    text: str
    seconds: float
    gender: str


def manifest(lang: str) -> list[Utterance]:
    rows = [json.loads(line) for line in (DATA / lang / "manifest.jsonl").read_text().splitlines()]
    return [Utterance(r["id"], lang, DATA / lang / r["file"], r["text"], r["seconds"], r["gender"]) for r in rows]


def fetch(n: int = 300, seed: int = 0) -> None:
    import numpy as np
    import pyarrow.parquet as pq
    import soundfile as sf
    from huggingface_hub import hf_hub_download

    raw = DATA / "raw"
    for lang, code in LANGS.items():
        out = DATA / lang
        out.mkdir(parents=True, exist_ok=True)
        path = hf_hub_download("google/fleurs", f"parquet-data/{code}/test-00000-of-00001.parquet",
                               repo_type="dataset", local_dir=raw)
        table = pq.read_table(path, columns=["id", "audio", "raw_transcription", "gender"]).to_pylist()
        # FLEURS has several recordings of the same sentence: keep one per sentence, then sample.
        seen, unique = set(), []
        for r in table:
            if r["raw_transcription"] not in seen:
                seen.add(r["raw_transcription"])
                unique.append(r)
        picked = random.Random(seed).sample(unique, min(n, len(unique)))
        lines = []
        for r in picked:
            wav, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            assert sr == SR, sr
            name = f"{r['id']}.flac"
            sf.write(out / name, np.clip(wav, -1, 1), SR)
            lines.append(json.dumps({"id": f"{lang}-{r['id']}", "file": name, "text": r["raw_transcription"],
                                     "seconds": round(len(wav) / SR, 2),
                                     "gender": {0: "male", 1: "female"}.get(r["gender"], "other")},
                                    ensure_ascii=False))
        (out / "manifest.jsonl").write_text("\n".join(lines) + "\n")
        print(lang, len(lines), "utterances,", round(sum(json.loads(x)["seconds"] for x in lines) / 60, 1), "min")
    shutil.rmtree(raw, ignore_errors=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    a = ap.parse_args()
    fetch(a.n)
