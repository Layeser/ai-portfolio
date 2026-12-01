"""Ask a question; watch the planner, the search, the answer and the critic in the trace beside the answer.

    python -m agsearch.ui        # http://127.0.0.1:7862 (needs `make up` and `make llm`, or --memory)
"""

from __future__ import annotations

import html
import os
import sys

import gradio as gr

from agsearch import graph as G
from agsearch.llm import vllm

ICON = {"planner": "🧭", "searcher": "🔍", "answerer": "💬", "critic": "✅"}
EXAMPLES = ["Who assassinated Lincoln?", "What is the smallest German-speaking country in the world?",
            "What is a roo?", "Did Wilson have any siblings?", "What is surplus killing?"]
CSS = """
.trace {list-style:none; padding:0; margin:0}
.trace li {border-left:3px solid #7da7ff; padding:6px 10px; margin:0 0 8px; background:rgba(125,167,255,.06); border-radius:6px}
.trace li.running {border-color:#f5b95a; animation: pulse 1.2s infinite}
.node {font-weight:600} .faint {opacity:.65; font-size:.85em} .ok {color:#16a34a} .warn {color:#d97706}
.hit {font-size:.85em; margin:2px 0} @keyframes pulse {50% {opacity:.55}}
"""


def render(trace: list[dict], running: str | None) -> str:
    items = []
    for e in trace:
        n = e["node"]
        if n == "planner":
            body = f"strategy <b>{e['strategy']}</b> · query <code>{html.escape(e['query'])}</code>" \
                   f"<div class=faint>{html.escape(e['reason'])}</div>"
        elif n == "searcher":
            body = f"back-end <b>{e['backend']}</b>" + "".join(
                f"<div class=hit><code>{h['id']}</code> {html.escape(h['text'][:110])}…</div>" for h in e["hits"])
        elif n == "answerer":
            body = (f"{html.escape(e['answer'])} <span class=faint>cites {', '.join(e['citations']) or 'nothing'}</span>"
                    if e["found"] else "<span class=warn>not found in the passages</span>")
        else:
            body = ("<span class=ok>accepted</span>" if e["ok"] else f"<span class=warn>refused: {html.escape(e['feedback'])}</span>"
                    + (" → retry" if e.get("retry") else ""))
        items.append(f"<li><span class=node>{ICON[n]} {n}</span> <span class=faint>{e['ms'] / 1000:.2f} s</span>"
                     f"<div>{body}</div></li>")
    if running:
        items.append(f"<li class=running><span class=node>{ICON[running]} {running}</span> working…</li>")
    return "<ol class=trace>" + "".join(items) + "</ol>"


NEXT = {"planner": "searcher", "searcher": "answerer", "answerer": "critic"}


def main() -> None:
    from agsearch.backends import memory, servers

    use_memory = "--memory" in sys.argv
    llm = vllm()
    apps: dict[tuple, object] = {}

    def app_for(backend: str, mode: str):
        key = (backend, mode)
        if key not in apps:
            stores = memory() if use_memory else servers(backend)
            apps[key] = G.build(llm, stores, fixed="hybrid" if mode == "fixed hybrid" else None)
        return apps[key]

    def ask(question: str, backend: str, mode: str):
        trace: list[dict] = []
        answer = ""
        yield answer, render(trace, "planner")
        for update in app_for(backend, mode).stream({"question": question, "attempts": 0, "tried": [], "trace": []},
                                                    config={"recursion_limit": 20}, stream_mode="updates"):
            for node, delta in update.items():
                trace += delta.get("trace", [])
                if node == "answerer":
                    a = delta["answer"]
                    answer = (f"### {a['answer']}\n\nSources: {', '.join(a['citations'])}" if a["found"]
                              else "### Not found in the corpus")
                nxt = NEXT.get(node) or ("planner" if delta.get("trace", [{}])[-1].get("retry") else None)
                yield answer, render(trace, nxt)

    with gr.Blocks(title="Agentic search", css=CSS) as demo:
        gr.Markdown(f"## Agentic search\nA planner, a searcher, an answerer and a critic over 3,200 Wikipedia passages "
                    f"(Elasticsearch, Qdrant, Pinecone). Model: `{llm.model_name}` served by vLLM.\n\n"
                    "Answers come from the passages only: see the "
                    "[corpus](https://huggingface.co/datasets/rag-datasets/rag-mini-wikipedia). A question it does not "
                    "cover is answered *Not found in the corpus*, by design.")
        with gr.Row():
            q = gr.Textbox(EXAMPLES[0], label="Question", scale=4)
            backend = gr.Radio(["qdrant", "pinecone"], value="qdrant", label="Vector store", scale=1)
            mode = gr.Radio(["agent", "fixed hybrid"], value="agent", label="Mode", scale=1)
        gr.Examples(EXAMPLES, q)
        go = gr.Button("Ask", variant="primary")
        with gr.Row():
            answer = gr.Markdown()
            trace = gr.HTML()
        go.click(ask, [q, backend, mode], [answer, trace])
    demo.queue().launch(server_name=os.getenv("GRADIO_SERVER_NAME", "127.0.0.1"),
                        server_port=int(os.getenv("GRADIO_SERVER_PORT", "7862")))


if __name__ == "__main__":
    main()
