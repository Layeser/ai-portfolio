"""Domain vocabulary test: sentences full of tool and product names, as said in a tech team's meeting.

Whisper knows common words; it often mangles product names ("Qdrant", "LangGraph"). The fix that needs no training is
to bias decoding with the list of terms (faster-whisper `hotwords`) or with a prompt that uses them. The clips are
synthesised with Piper (two voices per language), so the test is cheap and reproducible; it says nothing about
accents or spontaneous speech (see the README limits).
"""

from __future__ import annotations

import json
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CLIPS = ROOT / "data" / "vocab"
SR = 16_000

VOICES = {
    "fr": ["fr/fr_FR/siwis/medium/fr_FR-siwis-medium", "fr/fr_FR/tom/medium/fr_FR-tom-medium"],
    "en": ["en/en_US/lessac/medium/en_US-lessac-medium", "en/en_US/ryan/medium/en_US-ryan-medium"],
}

TERMS = ["Kubernetes", "LangGraph", "Qdrant", "Pinecone", "Elasticsearch", "FastAPI", "PostgreSQL", "Grafana",
         "MLflow", "Airflow", "Databricks", "PyTorch", "LightGBM", "Hugging Face", "Kafka", "Terraform",
         "ServiceNow", "Snowflake", "OpenShift", "Redis"]

SENTENCES = {
    "fr": [
        "On déploie le service sur Kubernetes dès demain matin.",
        "L'agent est construit avec LangGraph et interroge Qdrant.",
        "Nous avons migré l'index vers Pinecone la semaine dernière.",
        "La recherche plein texte passe par Elasticsearch.",
        "L'API est écrite avec FastAPI et les données sont dans PostgreSQL.",
        "Le tableau de bord Grafana montre une hausse de la latence.",
        "Chaque entraînement est suivi dans MLflow.",
        "Le pipeline de nuit tourne sur Airflow.",
        "Les tables de ventes sont dans Databricks.",
        "Le modèle est entraîné avec PyTorch sur le GPU.",
        "LightGBM reste le meilleur modèle pour la fraude.",
        "On télécharge les poids depuis Hugging Face.",
        "Les transactions arrivent en temps réel par Kafka.",
        "L'infrastructure est décrite avec Terraform.",
        "Les incidents sont créés automatiquement dans ServiceNow.",
        "L'équipe finance veut les résultats dans Snowflake.",
        "La banque héberge ses applications sur OpenShift.",
        "Le cache des sessions est dans Redis.",
        "Il faut brancher Kafka sur PostgreSQL avant vendredi.",
        "Le cluster Kubernetes envoie ses métriques à Grafana.",
    ],
    "en": [
        "We deploy the service on Kubernetes tomorrow morning.",
        "The agent is built with LangGraph and queries Qdrant.",
        "We moved the index to Pinecone last week.",
        "Full text search goes through Elasticsearch.",
        "The API is written with FastAPI and the data lives in PostgreSQL.",
        "The Grafana dashboard shows a latency increase.",
        "Every training run is tracked in MLflow.",
        "The nightly pipeline runs on Airflow.",
        "The sales tables are in Databricks.",
        "The model is trained with PyTorch on the GPU.",
        "LightGBM is still the best model for fraud.",
        "We download the weights from Hugging Face.",
        "Transactions arrive in real time through Kafka.",
        "The infrastructure is described with Terraform.",
        "Incidents are created automatically in ServiceNow.",
        "The finance team wants the results in Snowflake.",
        "The bank hosts its applications on OpenShift.",
        "The session cache is in Redis.",
        "We need to connect Kafka to PostgreSQL before Friday.",
        "The Kubernetes cluster sends its metrics to Grafana.",
    ],
}

HOTWORDS = ", ".join(TERMS)
PROMPT = {
    "fr": "Réunion technique sur Kubernetes, LangGraph, Qdrant, Pinecone, Elasticsearch, FastAPI, PostgreSQL, "
          "Grafana, MLflow, Airflow, Databricks, PyTorch, LightGBM, Hugging Face, Kafka, Terraform, ServiceNow, "
          "Snowflake, OpenShift et Redis.",
    "en": "Technical meeting about Kubernetes, LangGraph, Qdrant, Pinecone, Elasticsearch, FastAPI, PostgreSQL, "
          "Grafana, MLflow, Airflow, Databricks, PyTorch, LightGBM, Hugging Face, Kafka, Terraform, ServiceNow, "
          "Snowflake, OpenShift and Redis.",
}


def terms_in(sentence: str) -> list[str]:
    return [t for t in TERMS if t.lower() in sentence.lower()]


def voice(name: str):
    from huggingface_hub import hf_hub_download
    from piper import PiperVoice

    model = hf_hub_download("rhasspy/piper-voices", f"{name}.onnx")
    hf_hub_download("rhasspy/piper-voices", f"{name}.onnx.json")
    return PiperVoice.load(model)


def tts(v, text: str, path: Path) -> float:
    """Synthesise to a 16 kHz mono FLAC; returns the duration in seconds."""
    import io

    import soundfile as sf
    from scipy.signal import resample_poly

    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        v.synthesize_wav(text, w)
    buf.seek(0)
    with wave.open(buf, "rb") as w:
        sr = w.getframerate()
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
    g = np.gcd(SR, sr)
    audio = resample_poly(pcm, SR // g, sr // g).astype(np.float32)
    sf.write(path, audio, SR)
    return len(audio) / SR


def synthesise() -> list[dict]:
    index = CLIPS / "clips.json"
    if index.exists():
        return json.loads(index.read_text())
    CLIPS.mkdir(parents=True, exist_ok=True)
    clips = []
    for lang, names in VOICES.items():
        for vi, name in enumerate(names):
            v = voice(name)
            for si, text in enumerate(SENTENCES[lang]):
                path = CLIPS / f"{lang}-{vi}-{si:02d}.flac"
                secs = tts(v, text, path)
                clips.append({"id": path.stem, "lang": lang, "voice": name.split("/")[-1], "text": text,
                              "terms": terms_in(text), "path": str(path), "seconds": round(secs, 2)})
    index.write_text(json.dumps(clips, indent=1, ensure_ascii=False))
    return clips
