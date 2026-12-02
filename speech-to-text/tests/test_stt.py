"""No model, no GPU: scoring, language restriction, noise mixing and the API with a fake engine."""

import io

import numpy as np
import pytest
import soundfile as sf
from stt.engines import Transcript, restrict
from stt.text import cer, normalize, term_found, wer


def test_normalize_keeps_accents_and_inner_apostrophes():
    assert normalize("L’hôpital, à Great-Yarmouth !") == "l'hôpital à great yarmouth"
    assert normalize("'quoted' don't") == "quoted don't"


def test_wer_is_a_corpus_rate_not_a_mean_of_sentences():
    refs = ["one two three four", "five"]
    hyps = ["one two three four", "six"]
    assert wer(refs, hyps) == pytest.approx(1 / 5)  # a mean of sentence WERs would give 0.5
    assert cer(["abc"], ["abd"]) == pytest.approx(1 / 3)


def test_punctuation_and_case_are_not_errors():
    assert wer(["Hello, World."], ["hello world"]) == 0.0


def test_term_found_needs_whole_words():
    assert term_found("Hugging Face", "on télécharge depuis hugging face hier")
    assert term_found("Redis", "le cache est dans Redis.")
    assert not term_found("Redis", "le cache est dans redistribution")


def test_restrict_picks_the_best_allowed_language_and_renormalizes():
    lang, p = restrict([("it", 0.5), ("fr", 0.3), ("en", 0.1)])
    assert lang == "fr" and p == pytest.approx(0.75)


def test_mix_reaches_the_requested_snr():
    from stt.benchmark import mix

    rng = np.random.default_rng(0)
    speech = (0.1 * rng.standard_normal(16000)).astype(np.float32)
    noise = rng.standard_normal(16000).astype(np.float32)
    out = mix(speech, noise, 10)
    residual = out - speech
    snr = 10 * np.log10(np.mean(speech ** 2) / np.mean(residual ** 2))
    assert snr == pytest.approx(10, abs=0.1)


def test_babble_has_the_utterance_length():
    import random

    from stt.benchmark import babble

    pool = [np.ones(100, np.float32) * i for i in range(1, 6)]
    assert babble(pool, 1234, random.Random(0)).shape == (1234,)


class FakeEngine:
    name = "fake"

    def detect(self, audio):
        return "fr", 0.97

    def transcribe(self, audio, language=None, hotwords=None, initial_prompt=None, word_timestamps=False,
                   vad_filter=False):
        return Transcript(f"bonjour ({language}, {hotwords})", language, 1.0,
                          [{"start": 0.0, "end": 1.0, "text": "bonjour"}])


@pytest.fixture
def client(monkeypatch):
    pytest.importorskip("av")
    from fastapi.testclient import TestClient
    from stt import api

    monkeypatch.setattr(api, "engine", lambda: FakeEngine())
    return TestClient(api.app)


def wav_bytes(seconds=1.0, sr=16000):
    buf = io.BytesIO()
    sf.write(buf, (0.1 * np.sin(np.arange(int(seconds * sr)) / 10)).astype(np.float32), sr, format="WAV")
    return buf.getvalue()


def test_api_detects_the_language_when_not_given(client):
    r = client.post("/transcribe", files={"file": ("a.wav", wav_bytes(), "audio/wav")})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["language"] == "fr" and body["language_probability"] == 0.97
    assert body["duration_s"] == pytest.approx(1.0) and body["segments"][0]["text"] == "bonjour"


def test_api_passes_language_and_hotwords(client):
    r = client.post("/transcribe", files={"file": ("a.wav", wav_bytes(), "audio/wav")},
                    data={"language": "en", "hotwords": "Qdrant"})
    assert r.json()["text"] == "bonjour (en, Qdrant)"


def test_api_rejects_bad_input(client):
    assert client.post("/transcribe", files={"file": ("a.wav", b"not audio", "audio/wav")}).status_code == 415
    assert client.post("/transcribe", files={"file": ("a.wav", wav_bytes(), "audio/wav")},
                       data={"language": "de"}).status_code == 422
