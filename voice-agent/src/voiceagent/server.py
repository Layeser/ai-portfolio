"""Web server: the page, and one streamed endpoint per user turn.

    uvicorn voiceagent.server:app --port 7870      (or: make ui)

POST /api/turn     multipart: session, audio (any browser recording) or text  -> text/event-stream
POST /api/confirm  form: session, approve                                     -> text/event-stream
Events: heard (transcript, language, ASR time), trace (each graph step), pending (actions to confirm), answer,
speech (base64 WAV of the spoken answer), state (the workspace), done (timings of the turn).
"""

from __future__ import annotations

import base64
import json
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from voiceagent import agent as A
from voiceagent import voice
from voiceagent.workspace import Workspace

STATIC = Path(__file__).parent / "static"
SESSIONS: dict[str, tuple] = {}
_llm = None


def llm():
    global _llm
    if _llm is None:
        from voiceagent.llm import default

        _llm = default()
    return _llm


def session(sid: str | None):
    if sid not in SESSIONS:
        ws = Workspace.open()
        ws.seed()
        sid = sid or uuid.uuid4().hex[:12]
        SESSIONS[sid] = (A.build_graph(llm(), ws), ws)
    return sid, *SESSIONS[sid]


def sse(kind: str, data) -> str:
    return f"event: {kind}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"


def guess_lang(text: str) -> str:
    """For typed text: French if it has French markers, otherwise English."""
    t = f" {text.lower()} "
    fr = sum(w in t for w in (" le ", " la ", " les ", " un ", " une ", " de ", " du ", " des ", " et ", " pour ",
                              " à ", " é", "è", "ç", " mon ", " ma ", " mes ", " demain", " ajoute", " rappelle"))
    return "fr" if fr >= 2 else "en"


def run(events, app, ws, sid: str, lang: str, timings: dict, speak: bool):
    t0 = time.perf_counter()
    answer = None
    for kind, payload in events:
        if kind == "trace":
            yield sse("trace", payload)
        elif kind == "pending":
            timings["agent_ms"] = round((time.perf_counter() - t0) * 1000)
            yield sse("pending", payload)
            yield sse("state", ws.snapshot())
            yield sse("done", timings)
            return
        else:
            answer = payload
    timings["agent_ms"] = round((time.perf_counter() - t0) * 1000)
    yield sse("answer", {"text": answer, "lang": lang})
    yield sse("state", ws.snapshot())
    if speak and answer:
        wav, ms = voice.speak(answer, lang)
        timings["tts_ms"] = ms
        yield sse("speech", {"wav": base64.b64encode(wav).decode()})
    yield sse("done", timings)


app = FastAPI(title="Voice agent")
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/health")
def health():
    return {"status": "ok", "asr": voice.ear().name}


@app.post("/api/session")
def new_session():
    sid, _, ws = session(None)
    return {"session": sid, "state": ws.snapshot(), "asr": voice.ear().name,
            "llm": getattr(llm(), "model_name", None) or getattr(llm(), "model", "LLM")}


@app.post("/api/turn")
async def turn(session_id: str = Form(..., alias="session"), audio: UploadFile | None = File(None),
               text: str | None = Form(None), speak: bool = Form(True), language: str = Form("auto")):
    sid, app_, ws = session(session_id)
    raw = await audio.read() if audio else None
    if not raw and not (text and text.strip()):
        raise HTTPException(422, "send audio or text")

    def stream():
        timings = {}
        if raw:
            try:
                wav = voice.decode(raw)
            except Exception:  # noqa: BLE001
                yield sse("error", {"message": "could not decode the recording"})
                return
            heard = voice.ear().hear(wav, language if language in ("fr", "en") else None)
            timings |= {"audio_s": heard.seconds, "asr_ms": heard.ms}
            yield sse("heard", heard.__dict__)
            if not heard.text:
                yield sse("error", {"message": "nothing was heard"})
                yield sse("done", timings)
                return
            said, lang = heard.text, heard.lang
        else:
            said = text.strip()
            lang = language if language in ("fr", "en") else guess_lang(said)
            yield sse("heard", {"text": said, "lang": lang, "typed": True})
        yield from run(A.start_turn(app_, sid, said, lang), app_, ws, sid, lang, timings, speak)

    return StreamingResponse(stream(), media_type="text/event-stream")


@app.post("/api/confirm")
def confirm(session_id: str = Form(..., alias="session"), approve: bool = Form(...), lang: str = Form("en"),
            speak: bool = Form(True)):
    sid, app_, ws = session(session_id)
    return StreamingResponse(run(A.resume(app_, sid, approve), app_, ws, sid, lang, {}, speak),
                             media_type="text/event-stream")


def main() -> None:
    import argparse

    import uvicorn

    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7870)
    a = ap.parse_args()
    voice.ear()  # load the ASR model and both voices before the first request
    for lang in voice.VOICES:
        voice.speak("ok", lang)
    uvicorn.run(app, host="127.0.0.1", port=a.port)


if __name__ == "__main__":
    main()
