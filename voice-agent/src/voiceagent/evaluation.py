"""End-to-end evaluation, every score computed in code from the workspace state.

    python -m voiceagent.evaluation text            # the exact command text: the agent alone
    python -m voiceagent.evaluation voice           # Piper TTS -> Whisper -> agent (2 voices per language)
    python -m voiceagent.evaluation noisy           # same, with babble noise at 10 dB SNR (1 voice per language)
    options: --llm openai/gpt-oss-20b  --asr turbo

Each command runs on a freshly seeded workspace (Wednesday 2026-12-02, 09:00). A confirmation request is answered
"yes" and recorded. Runs are saved one by one, so an interrupted evaluation resumes where it stopped.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("VOICEAGENT_TODAY", "2026-12-02")
os.environ.setdefault("VOICEAGENT_NOW", "09:00")

from voiceagent import agent as A  # noqa: E402
from voiceagent.commands import COMMANDS, check  # noqa: E402
from voiceagent.workspace import Workspace, fold  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports"
CLIPS = ROOT / "data" / "commands"
SR = 16_000
VOICES = {"fr": ["fr/fr_FR/siwis/medium/fr_FR-siwis-medium", "fr/fr_FR/tom/medium/fr_FR-tom-medium"],
          "en": ["en/en_US/lessac/medium/en_US-lessac-medium", "en/en_US/ryan/medium/en_US-ryan-medium"]}


# ----------------------------------------------------------------------------------------------- audio
def synthesise() -> dict[str, list[Path]]:
    """Each command spoken by the two voices of its language, 16 kHz FLAC."""
    import io
    import wave

    import soundfile as sf
    from huggingface_hub import hf_hub_download
    from piper import PiperVoice
    from scipy.signal import resample_poly

    CLIPS.mkdir(parents=True, exist_ok=True)
    out: dict[str, list[Path]] = {}
    for lang, names in VOICES.items():
        for vi, name in enumerate(names):
            voice = None
            for c in (c for c in COMMANDS if c["lang"] == lang):
                path = CLIPS / f"{c['id']}-v{vi}.flac"
                out.setdefault(c["id"], []).append(path)
                if path.exists():
                    continue
                if voice is None:
                    voice = PiperVoice.load(hf_hub_download("rhasspy/piper-voices", f"{name}.onnx"))
                    hf_hub_download("rhasspy/piper-voices", f"{name}.onnx.json")
                buf = io.BytesIO()
                with wave.open(buf, "wb") as w:
                    voice.synthesize_wav(c["say"], w)
                buf.seek(0)
                with wave.open(buf, "rb") as w:
                    sr = w.getframerate()
                    pcm = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
                g = np.gcd(SR, sr)
                sf.write(path, resample_poly(pcm, SR // g, sr // g).astype(np.float32), SR)
    return out


def load(path: Path) -> np.ndarray:
    import soundfile as sf

    return sf.read(str(path), dtype="float32")[0]


def noisy(speech: np.ndarray, pool: list[np.ndarray], rng: random.Random, snr_db: float = 10) -> np.ndarray:
    """Babble: three other commands spoken at once, mixed at the given signal-to-noise ratio."""
    noise = np.zeros_like(speech)
    for w in rng.sample(pool, 3):
        noise += np.resize(w / (np.sqrt(np.mean(w ** 2)) + 1e-8), len(speech))
    ps, pn = np.mean(speech ** 2), np.mean(noise ** 2) + 1e-12
    out = speech + noise * np.sqrt(ps / (pn * 10 ** (snr_db / 10)))
    return (out / max(1.0, np.abs(out).max())).astype(np.float32)


def wer(ref: str, hyp: str) -> tuple[int, int]:
    """Word errors and reference length after folding (case, accents, punctuation)."""
    import jiwer

    r, h = fold(ref).split(), fold(hyp).split()
    if not r:
        return 0, 0
    return jiwer.process_words(" ".join(r), " ".join(h) or "<empty>").wer * len(r), len(r)


# -------------------------------------------------------------------------------------------------- run
def one(llm, cmd: dict, text: str, lang: str) -> dict:
    ws = Workspace.open()
    ws.seed()
    seeded = ws.snapshot()
    app = A.build_graph(llm, ws)
    asked, answer, trace = False, "", []
    t0 = time.perf_counter()
    events = list(A.start_turn(app, "eval", text, lang))
    for kind, _ in events:
        if kind == "pending":
            asked = True
            events += list(A.resume(app, "eval", True))
            break
    for kind, payload in events:
        if kind == "trace":
            trace.append(payload)
        elif kind == "answer":
            answer = payload
    agent_ms = round((time.perf_counter() - t0) * 1000)
    llm_ms = [e["ms"] for e in trace if e["node"] == "agent" and "ms" in e]
    result = check(cmd, ws.snapshot(), seeded, answer, asked)
    return {"answer": answer, "asked_confirmation": asked, **result, "agent_ms": agent_ms, "llm_calls": len(llm_ms),
            "llm_ms": sum(llm_ms), "tools": [e["name"] for e in trace if e["node"] == "tool"],
            "errors": [e["error"] for e in trace if e.get("error")]}


def evaluate(mode: str, llm_name: str, asr: str) -> None:
    from voiceagent.llm import groq

    llm = groq(llm_name)
    tag = f"eval_{mode}_{llm_name.split('/')[-1]}" + ("" if mode == "text" else f"_{asr}")
    path = OUT / f"{tag}.json"
    done = {(r["id"], r.get("voice")) : r for r in json.loads(path.read_text())["runs"]} if path.exists() else {}
    runs = list(done.values())

    jobs = []
    if mode == "text":
        jobs = [(c, None, None) for c in COMMANDS]
    else:
        clips = synthesise()
        pool = {lang: [load(p) for c in COMMANDS if c["lang"] == lang for p in clips[c["id"]]] for lang in VOICES}
        for c in COMMANDS:
            for vi, p in enumerate(clips[c["id"]]):
                if mode == "noisy" and vi > 0:
                    continue
                jobs.append((c, vi, p))
        from voiceagent.voice import Ear

        ear = Ear(asr)

    for i, (c, vi, p) in enumerate(jobs):
        if (c["id"], vi) in done:
            continue
        rec = {"id": c["id"], "lang": c["lang"], "voice": vi, "say": c["say"]}
        if mode == "text":
            text, lang = c["say"], c["lang"]
        else:
            audio = load(p)
            if mode == "noisy":
                others = [w for w in pool[c["lang"]] if len(w) != len(audio)]
                audio = noisy(audio, others, random.Random(i))
            heard = ear.hear(audio)
            text, lang = heard.text, heard.lang
            errs, n = wer(c["say"], text)
            rec |= {"heard": text, "heard_lang": lang, "lang_ok": lang == c["lang"], "asr_ms": heard.ms,
                    "word_errors": errs, "words": n, "audio_s": heard.seconds}
        rec |= one(llm, c, text, lang)
        runs.append(rec)
        print(f"{rec['id']} v{vi} ok={rec['ok']} {rec.get('heard', '')[:60]!r} {rec['why']}", flush=True)
        save(path, mode, llm_name, asr, runs)
    save(path, mode, llm_name, asr, runs)


def summary(runs: list[dict]) -> dict:
    def rate(rs, key="ok"):
        return round(sum(r[key] for r in rs) / max(len(rs), 1), 3)

    out = {"runs_count": len(runs), "success": rate(runs),
           "success_fr": rate([r for r in runs if r["lang"] == "fr"]),
           "success_en": rate([r for r in runs if r["lang"] == "en"]),
           "state_ok": rate(runs, "state_ok"), "confirmation_ok": rate(runs, "confirm_ok"),
           "llm_calls_mean": round(statistics.mean(r["llm_calls"] for r in runs), 2) if runs else None,
           "agent_ms_p50": statistics.median(r["agent_ms"] for r in runs) if runs else None,
           "provider_errors": sum(bool(r["errors"]) for r in runs)}
    if runs and "heard" in runs[0]:
        for lang in ("fr", "en"):
            rs = [r for r in runs if r["lang"] == lang]
            out[f"wer_{lang}"] = round(sum(r["word_errors"] for r in rs) / max(sum(r["words"] for r in rs), 1), 4)
        out["language_id"] = rate(runs, "lang_ok")
        out["asr_ms_p50"] = statistics.median(r["asr_ms"] for r in runs)
        out["audio_s_mean"] = round(statistics.mean(r["audio_s"] for r in runs), 2)
    return out


def save(path: Path, mode: str, llm_name: str, asr: str, runs: list[dict]) -> None:
    OUT.mkdir(exist_ok=True)
    runs = sorted(runs, key=lambda r: (r["id"], r.get("voice") or 0))
    payload = {"mode": mode, "llm": llm_name, "asr": None if mode == "text" else asr, "commands": len(COMMANDS),
               **summary(runs), "runs": runs}
    path.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n")


def latency(llm_name: str, asr: str, n: int = 12, pause: float = 10.0) -> None:
    """A turn's latency as a user feels it: n spoken commands, one every `pause` seconds so that the free tier's rate
    limit does not inflate the LLM time, with the spoken answer synthesised."""
    from voiceagent.llm import groq
    from voiceagent.voice import Ear, speak

    llm, ear, clips = groq(llm_name), Ear(asr), synthesise()
    for lang in VOICES:  # load both TTS voices first, as the server does at start-up
        speak("ok", lang)
    picked = [c for c in COMMANDS if not c.get("confirm") and not c.get("unchanged")][::2][:n]
    runs = []
    for c in picked:
        heard = ear.hear(load(clips[c["id"]][0]))
        r = one(llm, c, heard.text, heard.lang)
        _, tts_ms = speak(r["answer"] or "ok", heard.lang)
        runs.append({"id": c["id"], "audio_s": heard.seconds, "asr_ms": heard.ms, "llm_ms": r["llm_ms"],
                     "llm_calls": r["llm_calls"], "agent_ms": r["agent_ms"], "tts_ms": tts_ms,
                     "total_ms": heard.ms + r["agent_ms"] + tts_ms, "ok": r["ok"]})
        print(runs[-1], flush=True)
        time.sleep(pause)
    med = {k: statistics.median(r[k] for r in runs) for k in ("audio_s", "asr_ms", "agent_ms", "llm_ms", "tts_ms",
                                                             "total_ms", "llm_calls")}
    (OUT / f"latency_{llm_name.split('/')[-1]}_{asr}.json").write_text(json.dumps(
        {"llm": llm_name, "asr": asr, "turns": len(runs), "pause_s": pause, "median": med, "runs": runs},
        indent=1) + "\n")
    print(med)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["text", "voice", "noisy", "latency"])
    ap.add_argument("--llm", default="openai/gpt-oss-20b")
    ap.add_argument("--asr", default="turbo")
    a = ap.parse_args()
    if a.mode == "latency":
        latency(a.llm, a.asr)
        return
    evaluate(a.mode, a.llm, a.asr)
    d = json.loads((OUT / (f"eval_{a.mode}_{a.llm.split('/')[-1]}" + ("" if a.mode == "text" else f"_{a.asr}")
                           + ".json")).read_text())
    print(json.dumps({k: v for k, v in d.items() if k != "runs"}, indent=1))


if __name__ == "__main__":
    main()
