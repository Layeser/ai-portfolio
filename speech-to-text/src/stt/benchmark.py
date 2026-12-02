"""Every measurement of the README, computed in code and saved as JSON with each utterance's transcript.

    python -m stt.benchmark asr            # WER / CER / speed / memory of each model x back-end x precision
    python -m stt.benchmark lid            # language identification, French vs English, from the audio alone
    python -m stt.benchmark noise          # WER under babble noise (other speakers) at several SNRs
    python -m stt.benchmark vocab          # domain terms: recognised with and without hotwords / a prompt

Speed is the real-time factor (RTF): processing time / audio duration, measured after a warm-up, one utterance at a
time (latency setting, not batched throughput). GPU memory is the peak of nvidia-smi during the run, minus the usage
before the model was loaded. Each configuration is saved as soon as it ends; finished ones are skipped on re-runs.
"""

from __future__ import annotations

import argparse
import json
import random
import resource
import shutil
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
from stt import data
from stt.engines import FasterWhisper, GroqWhisper, HFWhisper, load_audio
from stt.text import cer, term_found, wer

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports"

# name: (back-end, size, precision, device)
CONFIGS = {
    "fw-tiny-fp16": ("fw", "tiny", "float16", "cuda"),
    "fw-base-fp16": ("fw", "base", "float16", "cuda"),
    "fw-small-fp16": ("fw", "small", "float16", "cuda"),
    "fw-small-int8": ("fw", "small", "int8_float16", "cuda"),
    "fw-small-int8-cpu": ("fw", "small", "int8", "cpu"),
    "fw-turbo-fp16": ("fw", "turbo", "float16", "cuda"),
    "fw-turbo-int8": ("fw", "turbo", "int8_float16", "cuda"),
    "hf-small-fp16": ("hf", "small", "float16", "cuda"),
    "groq-turbo": ("groq", "turbo", "hosted", "api"),
}


# ------------------------------------------------------------------------------------------------- helpers
def gpu_mib() -> int:
    exe = shutil.which("nvidia-smi") or "/usr/lib/wsl/lib/nvidia-smi"
    try:
        out = subprocess.run([exe, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        return int(out.split()[0])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return -1


class GpuPeak:
    """Polls nvidia-smi in the background and keeps the peak."""

    def __init__(self, every: float = 0.25):
        self.every, self.peak, self._stop = every, gpu_mib(), threading.Event()

    def __enter__(self):
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()
        return self

    def _run(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, gpu_mib())
            time.sleep(self.every)

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()


def engine(name: str):
    backend, size, precision, device = CONFIGS[name]
    if backend == "groq":
        return GroqWhisper()
    return FasterWhisper(size, device, precision) if backend == "fw" else HFWhisper(size, device)


def utterances(n: int | None = None) -> list[data.Utterance]:
    out = []
    for lang in ("fr", "en"):
        us = data.manifest(lang)
        out += us[:n] if n else us
    return out


def save(name: str, payload: dict) -> None:
    OUT.mkdir(exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n")
    print(name, json.dumps({k: v for k, v in payload.items() if k != "runs"}, ensure_ascii=False))


def scores(runs: list[dict]) -> dict:
    res = {}
    for lang in ("fr", "en"):
        rs = [r for r in runs if r["lang"] == lang]
        if rs:
            res[lang] = {"wer": round(wer([r["ref"] for r in rs], [r["hyp"] for r in rs]), 4),
                         "cer": round(cer([r["ref"] for r in rs], [r["hyp"] for r in rs]), 4),
                         "rtf": round(sum(r["seconds"] for r in rs) / sum(r["audio_s"] for r in rs), 4)}
    return res


# ----------------------------------------------------------------------------------------------------- ASR
def asr(names: list[str], force: bool = False) -> None:
    us = utterances()
    for name in names:
        if (OUT / f"asr_{name}.json").exists() and not force:
            print("skip", name)
            continue
        base = gpu_mib()
        rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        with GpuPeak() as peak:
            t0 = time.perf_counter()
            eng = engine(name)
            load_s = time.perf_counter() - t0
            warm = load_audio(us[0].path)
            eng.transcribe(warm, "fr")
            eng.transcribe(warm, "fr")
            runs = []
            for u in us:
                audio = load_audio(u.path)
                t = time.perf_counter()
                r = eng.transcribe(audio, u.lang)
                runs.append({"id": u.id, "lang": u.lang, "ref": u.text, "hyp": r.text, "audio_s": u.seconds,
                             "seconds": round(time.perf_counter() - t, 3)})
        backend, size, precision, device = CONFIGS[name]
        save(f"asr_{name}", {
            "config": name, "backend": backend, "model": size, "precision": precision, "device": device,
            "utterances": len(runs), "audio_minutes": round(sum(r["audio_s"] for r in runs) / 60, 1),
            **scores(runs), "load_seconds": round(load_s, 1),
            "gpu_mib": (peak.peak - base) if device == "cuda" else 0,
            "cpu_rss_mib_peak": round((resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - rss0) / 1024)
            if device == "cpu" else None,
            "runs": runs})
        del eng


# ----------------------------------------------------------------------------------------------------- LID
def lid(name: str = "fw-small-fp16") -> None:
    """Language identification from the audio, restricted to French / English (what the voice agent needs)."""
    us = utterances()
    eng = engine(name)
    runs = []
    for u in us:
        audio = load_audio(u.path)
        out = {"id": u.id, "lang": u.lang, "audio_s": u.seconds}
        for secs in (1, 2, 3, None):  # how much speech is needed to tell the language
            clip = audio if secs is None else audio[: int(secs * data.SR)]
            lang, p = eng.detect(clip)
            out[f"pred_{secs or 'full'}"], out[f"p_{secs or 'full'}"] = lang, round(p, 4)
        runs.append(out)
    acc = {k: round(sum(r[f"pred_{k}"] == r["lang"] for r in runs) / len(runs), 4) for k in (1, 2, 3, "full")}
    save(f"lid_{name}", {"config": name, "utterances": len(runs), "accuracy_by_seconds": acc, "runs": runs})


# --------------------------------------------------------------------------------------------------- noise
def babble(pool: list[np.ndarray], length: int, rng: random.Random, talkers: int = 4) -> np.ndarray:
    """Several other speakers talking at once, looped to the length of the utterance."""
    noise = np.zeros(length, dtype=np.float32)
    for wav in rng.sample(pool, talkers):
        wav = wav / (np.sqrt(np.mean(wav ** 2)) + 1e-8)
        noise += np.resize(wav, length)
    return noise


def mix(speech: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    ps, pn = np.mean(speech ** 2), np.mean(noise ** 2) + 1e-12
    out = speech + noise * np.sqrt(ps / (pn * 10 ** (snr_db / 10)))
    return (out / max(1.0, np.abs(out).max())).astype(np.float32)


def noise(names: list[str], n: int = 150, snrs: tuple[int, ...] = (20, 10, 5, 0)) -> None:
    """The first n utterances per language; babble made from the other utterances of the same language."""
    for name in names:
        if (OUT / f"noise_{name}.json").exists():
            print("skip", name)
            continue
        eng = engine(name)
        runs = []
        for lang in ("fr", "en"):
            all_us = data.manifest(lang)
            test, pool = all_us[:n], [load_audio(u.path) for u in all_us[n:]]
            for i, u in enumerate(test):
                speech = load_audio(u.path)
                rng = random.Random(i)
                nz = babble(pool, len(speech), rng)
                for snr in snrs:
                    r = eng.transcribe(mix(speech, nz, snr), lang)
                    runs.append({"id": u.id, "lang": lang, "snr": snr, "ref": u.text, "hyp": r.text})
        res = {lang: {str(s): round(wer([r["ref"] for r in runs if r["lang"] == lang and r["snr"] == s],
                                        [r["hyp"] for r in runs if r["lang"] == lang and r["snr"] == s]), 4)
                      for s in snrs} for lang in ("fr", "en")}
        save(f"noise_{name}", {"config": name, "utterances_per_language": n, "noise": "babble, 4 talkers",
                               "wer_by_snr": res, "runs": runs})
        del eng


# --------------------------------------------------------------------------------------------------- vocab
def vocab(name: str = "fw-small-fp16") -> None:
    """Domain terms (tools, products) spoken in sentences, synthesised with Piper TTS. Three settings: nothing,
    hotwords (the term list), an initial prompt (a sentence using the terms). Also checks that hotwords do not hurt
    general speech: WER on the first 100 FLEURS utterances per language, with and without them."""
    from stt import vocab as V

    clips = V.synthesise()
    eng = engine(name)
    runs = []
    for c in clips:
        audio = load_audio(c["path"])
        for mode in ("none", "hotwords", "prompt"):
            kw = {"hotwords": V.HOTWORDS} if mode == "hotwords" else \
                 {"initial_prompt": V.PROMPT[c["lang"]]} if mode == "prompt" else {}
            r = eng.transcribe(audio, c["lang"], **kw)
            runs.append({**{k: c[k] for k in ("id", "lang", "text", "terms")}, "mode": mode, "hyp": r.text,
                         "found": [t for t in c["terms"] if term_found(t, r.text)]})
    recall = {lang: {m: round(sum(len(r["found"]) for r in runs if r["lang"] == lang and r["mode"] == m)
                              / sum(len(r["terms"]) for r in runs if r["lang"] == lang and r["mode"] == m), 4)
                     for m in ("none", "hotwords", "prompt")} for lang in ("fr", "en")}
    wer_vocab = {lang: {m: round(wer([r["text"] for r in runs if r["lang"] == lang and r["mode"] == m],
                                     [r["hyp"] for r in runs if r["lang"] == lang and r["mode"] == m]), 4)
                        for m in ("none", "hotwords", "prompt")} for lang in ("fr", "en")}
    general = {}
    for lang in ("fr", "en"):
        us = data.manifest(lang)[:100]
        for mode in ("none", "hotwords"):
            hyps = [eng.transcribe(load_audio(u.path), lang, **({"hotwords": V.HOTWORDS} if mode == "hotwords"
                                                                  else {})).text for u in us]
            general.setdefault(lang, {})[mode] = round(wer([u.text for u in us], hyps), 4)
    save(f"vocab_{name}", {"config": name, "clips": len(clips), "terms": len(V.TERMS), "term_recall": recall,
                           "wer_on_domain_sentences": wer_vocab, "wer_general_speech_100": general, "runs": runs})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["asr", "lid", "noise", "vocab"])
    ap.add_argument("--configs", nargs="*", default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.cmd == "asr":
        asr(a.configs or list(CONFIGS), a.force)
    elif a.cmd == "lid":
        lid(*(a.configs or []))
    elif a.cmd == "noise":
        noise(a.configs or ["fw-small-fp16", "fw-turbo-fp16"])
    else:
        vocab(*(a.configs or []))


if __name__ == "__main__":
    main()
