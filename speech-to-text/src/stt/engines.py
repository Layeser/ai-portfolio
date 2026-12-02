"""Two Whisper back-ends behind one interface.

* faster-whisper: OpenAI's Whisper weights converted to CTranslate2 (fp16, int8 on GPU or CPU).
* transformers: the reference PyTorch implementation, to measure what the conversion buys.

Both decode with the same settings: beam search of 5, temperature 0, no conditioning on previous text.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

SR = 16_000
FW_MODELS = {"tiny": "tiny", "base": "base", "small": "small", "medium": "medium", "turbo": "large-v3-turbo"}
HF_MODELS = {"small": "openai/whisper-small", "turbo": "openai/whisper-large-v3-turbo"}


@dataclass
class Transcript:
    text: str
    language: str
    language_probability: float
    segments: list[dict]


class Engine(Protocol):
    name: str

    def transcribe(self, audio: np.ndarray, language: str | None = None, hotwords: str | None = None,
                   initial_prompt: str | None = None) -> Transcript: ...


def restrict(probs: list[tuple[str, float]], allowed: tuple[str, ...] = ("fr", "en")) -> tuple[str, float]:
    """Most likely language among the allowed ones, with its probability renormalized over them."""
    p = {lang: prob for lang, prob in probs if lang in allowed}
    total = sum(p.values()) or 1.0
    lang = max(allowed, key=lambda x: p.get(x, 0.0))
    return lang, p.get(lang, 0.0) / total


def preload_cuda() -> None:
    """CTranslate2 needs cuBLAS 12 and cuDNN 9. When they come from pip (torch's nvidia-* wheels) rather than a
    system CUDA install, they are not on the loader path: load them once, globally, so CTranslate2 finds them."""
    import ctypes
    import importlib.util
    from pathlib import Path

    for pkg, libs in (("nvidia.cublas", ("libcublasLt.so.12", "libcublas.so.12")),
                      ("nvidia.cudnn", ("libcudnn.so.9",))):
        spec = importlib.util.find_spec(pkg)
        if spec is None or not spec.submodule_search_locations:
            continue
        for lib in libs:
            path = Path(list(spec.submodule_search_locations)[0]) / "lib" / lib
            if path.exists():
                ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL)


class FasterWhisper:
    def __init__(self, size: str = "small", device: str = "cuda", compute_type: str = "float16", threads: int = 8):
        if device == "cuda":
            preload_cuda()
        from faster_whisper import WhisperModel

        self.name = f"faster-whisper {size} {compute_type} {device}"
        self.model = WhisperModel(FW_MODELS.get(size, size), device=device, compute_type=compute_type,
                                  cpu_threads=threads)

    def detect(self, audio: np.ndarray, allowed: tuple[str, ...] = ("fr", "en")) -> tuple[str, float]:
        _, _, probs = self.model.detect_language(audio)
        return restrict(probs, allowed)

    def transcribe(self, audio, language=None, hotwords=None, initial_prompt=None, word_timestamps=False,
                   vad_filter=False) -> Transcript:
        segs, info = self.model.transcribe(audio, language=language, beam_size=5, temperature=0.0,
                                           condition_on_previous_text=False, hotwords=hotwords,
                                           initial_prompt=initial_prompt, word_timestamps=word_timestamps,
                                           vad_filter=vad_filter)
        segs = list(segs)
        out = [{"start": round(s.start, 2), "end": round(s.end, 2), "text": s.text.strip(),
                **({"words": [{"word": w.word.strip(), "start": round(w.start, 2), "end": round(w.end, 2),
                               "p": round(w.probability, 3)} for w in s.words]} if word_timestamps else {})}
               for s in segs]
        return Transcript(" ".join(s["text"] for s in out).strip(), info.language, info.language_probability, out)


class GroqWhisper:
    """Whisper large-v3-turbo hosted by Groq: the managed-API alternative (network time included)."""

    def __init__(self, model: str = "whisper-large-v3-turbo"):
        from dotenv import load_dotenv
        from groq import Groq

        load_dotenv()
        self.name, self.model, self.client = f"groq {model}", model, Groq(max_retries=8)

    def transcribe(self, audio, language=None, hotwords=None, initial_prompt=None) -> Transcript:
        import io

        import soundfile as sf

        buf = io.BytesIO()
        sf.write(buf, audio, SR, format="FLAC")
        r = self.client.audio.transcriptions.create(file=("audio.flac", buf.getvalue()), model=self.model,
                                                    language=language, temperature=0.0,
                                                    prompt=initial_prompt or hotwords)
        return Transcript(r.text.strip(), language or "", 1.0, [])


class HFWhisper:
    def __init__(self, size: str = "small", device: str = "cuda"):
        import torch
        from transformers import pipeline

        self.name = f"transformers {size} fp16 {device}"
        self.pipe = pipeline("automatic-speech-recognition", model=HF_MODELS[size],
                             torch_dtype=torch.float16 if device == "cuda" else torch.float32, device=device)

    def transcribe(self, audio, language=None, hotwords=None, initial_prompt=None) -> Transcript:
        kw = {"task": "transcribe", "num_beams": 5, "do_sample": False}
        if language:
            kw["language"] = language
        r = self.pipe({"raw": audio, "sampling_rate": SR}, generate_kwargs=kw)
        return Transcript(r["text"].strip(), language or "", 1.0, [])


def load_audio(path) -> np.ndarray:
    import soundfile as sf

    wav, sr = sf.read(str(path), dtype="float32")
    assert sr == SR, sr
    return wav
