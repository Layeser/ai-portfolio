"""Gradio chat UI:  python -m ragassist.ui  ->  http://127.0.0.1:7860

Two modes:
* RAG_API_URL set (Docker Compose): the UI is a thin client of the API (POST /ask), so the models are loaded once,
  in the API container.
* RAG_API_URL unset (local): the pipeline runs in the UI process, as before.
"""

from __future__ import annotations

import os

import gradio as gr

EXAMPLES = [
    "Quel est le plafond d'un repas pendant une mission à Madrid ?",
    "Mon PC de boulot a disparu dans le métro, je dois prévenir qui ?",
    "Combien de jours de RTT a un salarié non cadre ?",
    "Quel est le montant de la prime de fin d'année ?",
]


def _ask_api(url: str):
    """Yield ("token", text) then ("final", dict) from the API's streaming endpoint."""
    import json

    import httpx

    def ask(question: str):
        with httpx.stream("POST", f"{url.rstrip('/')}/ask/stream", json={"question": question}, timeout=120) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if line:
                    event = json.loads(line)
                    yield ("token", event["text"]) if event["type"] == "token" else ("final", event)

    return ask


def _ask_local():
    from ragassist.pipeline import build_pipeline

    pipeline = build_pipeline()

    def ask(question: str):
        for kind, value in pipeline.ask_stream(question):
            if kind == "token":
                yield kind, value
            else:
                yield "final", {"answer": value.answer, "refusal_reason": value.refusal_reason,
                                "timings_ms": value.timings_ms,
                                "citations": [{"n": c.n, "doc": c.doc, "section": c.section, "page": c.page}
                                              for c in value.citations]}

    return ask


def format_answer(result: dict) -> str:
    if result["citations"]:
        sources = "\n".join(f"- **[{c['n']}]** {c['doc']} — {c['section']}, p.{c['page']}" for c in result["citations"])
        body = f"{result['answer']}\n\n**Sources**\n{sources}"
    else:
        body = result["answer"]
    timings = result["timings_ms"]
    latency = timings.get("total") or sum(timings.values())
    return f"{body}\n\n<sub>{latency:.0f} ms · {result['refusal_reason'] or 'answered'}</sub>"


def main() -> None:
    api_url = os.getenv("RAG_API_URL")
    ask = _ask_api(api_url) if api_url else _ask_local()

    def respond(message: str, history: list):
        """Show the answer as it is generated, then the checked version with its sources."""
        text = ""
        try:
            for kind, value in ask(message):
                if kind == "token":
                    text += value
                    yield text
                else:
                    yield format_answer(value)
        except Exception as exc:  # API down or still loading: say so in the chat instead of crashing
            yield f"Le service ne répond pas pour le moment ({type(exc).__name__}). Réessayez dans un instant."

    gr.ChatInterface(
        respond,
        title="Atelier Nord — assistant des politiques internes",
        description="Réponses sourcées issues des documents RH, finance, IT et juridique. "
                    "Le système refuse de répondre quand l'information n'est pas dans les documents.",
        examples=EXAMPLES,
    ).launch()


if __name__ == "__main__":
    main()
