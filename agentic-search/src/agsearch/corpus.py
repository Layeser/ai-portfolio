"""The corpus: rag-mini-wikipedia (3,200 Wikipedia passages, 918 questions with answers; CC-BY 3.0)."""

from __future__ import annotations

import re
import shutil
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
REPO = "rag-datasets/rag-mini-wikipedia"


@dataclass(frozen=True)
class Passage:
    id: str
    text: str


@dataclass(frozen=True)
class Question:
    id: int
    question: str
    answer: str

    @property
    def yes_no(self) -> bool:
        return normalize(self.answer) in ("yes", "no")


def download() -> None:
    from huggingface_hub import hf_hub_download

    DATA.mkdir(parents=True, exist_ok=True)
    for remote, local in (("data/passages.parquet/part.0.parquet", "passages.parquet"),
                          ("data/test.parquet/part.0.parquet", "test.parquet")):
        if not (DATA / local).exists():
            shutil.copy(hf_hub_download(REPO, remote, repo_type="dataset"), DATA / local)


def passages() -> list[Passage]:
    import pandas as pd

    download()
    df = pd.read_parquet(DATA / "passages.parquet")
    return [Passage(f"p{i}", " ".join(str(t).split())) for i, t in enumerate(df["passage"]) if str(t).strip()]


def questions() -> list[Question]:
    import pandas as pd

    download()
    df = pd.read_parquet(DATA / "test.parquet")
    return [Question(i, " ".join(q.split()), " ".join(str(a).split())) for i, (q, a) in
            enumerate(zip(df["question"], df["answer"], strict=True))]


def normalize(text: str) -> str:
    text = re.sub(r"[^\w\s]", " ", text.lower())
    return " ".join(w for w in text.split() if w not in ("a", "an", "the"))
