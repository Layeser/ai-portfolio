"""Speech in and out.

* ASR: faster-whisper (CTranslate2). The language is identified from the audio among French and English only, then the
  audio is transcribed in that language, with voice-activity detection trimming the silences around the command.
* TTS: Piper, one local voice per language, so the agent answers out loud in the language it was spoken to.
"""

from __future__ import annotations

import io
import os
import re
import threading
import time
import wave
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

SR = 16_000
MODELS = {"tiny": "tiny", "base": "base", "small": "small", "turbo": "large-v3-turbo"}
VOICES = {"fr": "fr/fr_FR/siwis/medium/fr_FR-siwis-medium", "en": "en/en_US/lessac/medium/en_US-lessac-medium"}
_gpu = threading.Lock()  # one transcription at a time on the GPU


@dataclass
class Heard:
    text: str
    lang: str
    lang_probability: float
    seconds: float
    ms: float


def decode(raw: bytes) -> np.ndarray:
    """Any container / codec FFmpeg knows (browser webm/opus, wav, mp3...) -> 16 kHz mono float32."""
    import av

    chunks = []
    with av.open(io.BytesIO(raw)) as container:
        resampler = av.AudioResampler(format="flt", layout="mono", rate=SR)
        for frame in container.decode(audio=0):
            chunks += [f.to_ndarray().reshape(-1) for f in resampler.resample(frame)]
        chunks += [f.to_ndarray().reshape(-1) for f in resampler.resample(None)]
    return np.concatenate(chunks).astype(np.float32) if chunks else np.zeros(0, np.float32)


def _preload_cuda() -> None:
    """cuBLAS 12 / cuDNN 9 from pip wheels are not on the loader path: load them globally for CTranslate2."""
    import ctypes
    import importlib.util
    from pathlib import Path

    for pkg, libs in (("nvidia.cublas", ("libcublasLt.so.12", "libcublas.so.12")),
                      ("nvidia.cudnn", ("libcudnn.so.9",))):
        spec = importlib.util.find_spec(pkg)
        if spec and spec.submodule_search_locations:
            for lib in libs:
                path = Path(list(spec.submodule_search_locations)[0]) / "lib" / lib
                if path.exists():
                    ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL)


class Ear:
    def __init__(self, size: str | None = None, device: str | None = None, compute: str | None = None):
        size = size or os.getenv("VOICEAGENT_ASR", "turbo")
        device = device or os.getenv("VOICEAGENT_ASR_DEVICE", "cuda")
        compute = compute or os.getenv("VOICEAGENT_ASR_COMPUTE", "int8_float16" if device == "cuda" else "int8")
        if device == "cuda":
            _preload_cuda()
        from faster_whisper import WhisperModel

        self.name = f"whisper {size} ({compute}, {device})"
        self.model = WhisperModel(MODELS.get(size, size), device=device, compute_type=compute)
        self.hear(np.zeros(SR, np.float32))  # warm-up: the first call pays CUDA initialisation

    def language(self, audio: np.ndarray, allowed=("fr", "en")) -> tuple[str, float]:
        _, _, probs = self.model.detect_language(audio)
        p = {lang: prob for lang, prob in probs if lang in allowed}
        lang = max(allowed, key=lambda x: p.get(x, 0.0))
        return lang, p.get(lang, 0.0) / (sum(p.values()) or 1.0)

    def hear(self, audio: np.ndarray, lang: str | None = None) -> Heard:
        t0 = time.perf_counter()
        kw = {"beam_size": 5, "temperature": 0.0, "condition_on_previous_text": False, "vad_filter": True}
        with _gpu:
            prob = 1.0
            # One pass: Whisper detects the language on the encoder output it then decodes from. Only if it picks a
            # language other than French / English is the audio decoded again, in the likelier of the two.
            segs, info = self.model.transcribe(audio, language=lang, **kw)
            segs = list(segs)
            if lang is None:
                p = {k: v for k, v in (info.all_language_probs or []) if k in ("fr", "en")}
                lang = info.language if info.language in ("fr", "en") else max(("fr", "en"), key=lambda x: p.get(x, 0))
                prob = p.get(lang, 0.0) / (sum(p.values()) or 1.0)
                if info.language != lang:
                    segs = list(self.model.transcribe(audio, language=lang, **kw)[0])
            text = " ".join(s.text.strip() for s in segs).strip()
        return Heard(text, lang, round(prob, 3), round(len(audio) / SR, 2),
                     round((time.perf_counter() - t0) * 1000))


@lru_cache(maxsize=1)
def ear() -> Ear:
    return Ear()


# --------------------------------------------------------------------------------------------------- TTS
@lru_cache(maxsize=2)
def _voice(lang: str):
    from huggingface_hub import hf_hub_download
    from piper import PiperVoice

    name = VOICES[lang]
    model = hf_hub_download("rhasspy/piper-voices", f"{name}.onnx")
    hf_hub_download("rhasspy/piper-voices", f"{name}.onnx.json")
    return PiperVoice.load(model)


def speakable(text: str) -> str:
    """What the TTS should read: no markdown, ids or exotic hyphens."""
    t = text.replace("‑", "-").replace(" ", " ").replace(" ", " ")
    t = re.sub(r"[*_#`>|]", "", t)
    return re.sub(r"\s+", " ", t).strip()


def speak(text: str, lang: str) -> tuple[bytes, float]:
    """WAV bytes of the spoken answer, and the synthesis time in ms."""
    t0 = time.perf_counter()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        _voice(lang if lang in VOICES else "en").synthesize_wav(speakable(text), w)
    return buf.getvalue(), round((time.perf_counter() - t0) * 1000)
