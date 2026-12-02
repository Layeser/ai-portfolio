"""Transcription API.

    uvicorn stt.api:app --port 8010   # STT_MODEL=turbo|small  STT_DEVICE=cuda|cpu  STT_COMPUTE=int8_float16|float16|int8

POST /transcribe (multipart: file; optional: language=fr|en, hotwords, word_timestamps=true)
  -> text, language (detected among French / English if not given) and its probability, segments with timestamps,
     duration, processing time and real-time factor.
Any format ffmpeg reads (wav, mp3, m4a, webm/opus from a browser) is accepted: decoding is done by PyAV.
"""

from __future__ import annotations

import io
import os
import time
from functools import lru_cache

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

SR = 16_000
MAX_SECONDS = 600


class Segment(BaseModel):
    start: float
    end: float
    text: str
    words: list[dict] | None = None


class Transcription(BaseModel):
    text: str
    language: str
    language_probability: float
    segments: list[Segment]
    duration_s: float
    processing_s: float
    rtf: float
    model: str


@lru_cache(maxsize=1)
def engine():
    from stt.engines import FasterWhisper

    return FasterWhisper(os.getenv("STT_MODEL", "turbo"), os.getenv("STT_DEVICE", "cuda"),
                         os.getenv("STT_COMPUTE", "int8_float16"))


def decode_audio(raw: bytes):
    """Any container / codec FFmpeg knows -> 16 kHz mono float32. (Written on PyAV directly: faster-whisper's own
    helper passes an argument that PyAV 15+ no longer accepts.)"""
    import av
    import numpy as np

    chunks = []
    with av.open(io.BytesIO(raw)) as container:
        resampler = av.AudioResampler(format="flt", layout="mono", rate=SR)
        for frame in container.decode(audio=0):
            chunks += [f.to_ndarray().reshape(-1) for f in resampler.resample(frame)]
        chunks += [f.to_ndarray().reshape(-1) for f in resampler.resample(None)]
    return np.concatenate(chunks).astype(np.float32) if chunks else np.zeros(0, np.float32)


def decode(raw: bytes):
    try:
        return decode_audio(raw)
    except Exception as exc:  # noqa: BLE001 - any decoding failure is the client's file
        raise HTTPException(415, f"cannot decode audio: {type(exc).__name__}") from exc


def transcribe(audio, language: str | None, hotwords: str | None, word_timestamps: bool, eng=None) -> Transcription:
    eng = eng or engine()
    duration = len(audio) / SR
    if duration > MAX_SECONDS:
        raise HTTPException(413, f"audio longer than {MAX_SECONDS} s")
    if duration < 0.1:
        raise HTTPException(422, "audio is empty")
    t0 = time.perf_counter()
    prob = 1.0
    if language is None:
        language, prob = eng.detect(audio)
    r = eng.transcribe(audio, language, hotwords=hotwords or None, word_timestamps=word_timestamps, vad_filter=True)
    took = time.perf_counter() - t0
    return Transcription(text=r.text, language=language, language_probability=round(prob, 4),
                         segments=[Segment(**s) for s in r.segments], duration_s=round(duration, 2),
                         processing_s=round(took, 3), rtf=round(took / duration, 4), model=eng.name)


app = FastAPI(title="Speech-to-text (French / English)", version="1.0")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/transcribe", response_model=Transcription)
async def transcribe_endpoint(file: UploadFile = File(...), language: str | None = Form(None),
                              hotwords: str | None = Form(None), word_timestamps: bool = Form(False)):
    if language not in (None, "", "fr", "en"):
        raise HTTPException(422, "language must be fr or en")
    audio = decode(await file.read())
    return transcribe(audio, language or None, hotwords, word_timestamps)
