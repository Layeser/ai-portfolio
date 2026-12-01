"""Chat-free UI: pick a dataset (or upload a CSV), run the team, watch every agent work in the trace beside the report.

    python -m teamreport.ui        # http://127.0.0.1:7861
"""

from __future__ import annotations

import html
import os
from pathlib import Path

import gradio as gr

from teamreport import data as D
from teamreport import graph as G
from teamreport.datasets import suite

ROOT = Path(__file__).resolve().parents[2]
DATASETS = {"ventes.csv (original)": lambda: D.load_csv(ROOT / "data" / "ventes.csv"),
            **{f"{k} (synthetic)": (lambda r=r: r) for k, r in suite(8).items()}}
ICON = {"supervisor": "🧭", "statistics": "🧮", "analyst": "🔎", "writer": "✍️", "verifier": "✅"}


def render(trace: list[dict], running: str | None) -> str:
    rows = []
    for e in trace:
        node, ms = e["node"], e.get("ms", 0)
        if node == "supervisor":
            body = f"→ <b>{e['decision']}</b> <span class=faint>{html.escape(e.get('reason', ''))}</span>"
            if e.get("guard_override"):
                body += " <span class=warn>guard override</span>"
        elif node == "statistics":
            body = "tools: " + ", ".join(f"<code>{t}</code>" for t in e.get("tools_called", [])) or "no tool called"
            body += "".join(f"<details><summary>{k}</summary><pre>{html.escape(v)}</pre></details>"
                            for k, v in e.get("tool_outputs", {}).items())
        elif node == "writer":
            body = f"draft {e['revision'] + 1}" if e.get("revision") else "first draft"
        elif node == "verifier":
            body = ("<span class=ok>every number traced, four sections</span>" if e["ok"] else
                    "<span class=warn>refused</span> untraced: " + ", ".join(f"{x:g}" for x in e["untraced"][:6])
                    + (" · missing: " + ", ".join(e["missing_sections"]) if e["missing_sections"] else ""))
        else:
            body = ""
        tok = e.get("tokens")
        tokens = f" · {tok['input'] + tok['output']} tokens" if tok else ""
        rows.append(f"<li><span class=node>{ICON.get(node, '•')} {node}</span> <span class=faint>{ms / 1000:.1f} s"
                    f"{tokens}</span><div>{body}</div></li>")
    if running:
        rows.append(f"<li class=running><span class=node>{ICON.get(running, '•')} {running}</span> working…</li>")
    return "<ol class=trace>" + "".join(rows) + "</ol>"


CSS = """
.trace {list-style:none; padding:0; margin:0}
.trace li {border-left:3px solid #7da7ff; padding:6px 10px; margin:0 0 8px; background:rgba(125,167,255,.06); border-radius:6px}
.trace li.running {border-color:#f5b95a; animation: pulse 1.2s infinite}
.node {font-weight:600} .faint {opacity:.65; font-size:.85em} .ok {color:#16a34a} .warn {color:#d97706}
@keyframes pulse {50% {opacity:.55}}
"""


def run(dataset: str, upload, request: str):
    rows = D.load_csv(upload) if upload else DATASETS[dataset]()
    app = G.build(G.groq_model(os.getenv("TEAMREPORT_MODEL", "qwen/qwen3.8-27b")), rows)
    trace: list[dict] = []
    state = G.initial_state(request, rows)
    yield "", render(trace, "supervisor"), D.text_summary(rows)
    report, nxt = "", "supervisor"
    for update in app.stream(state, config={"recursion_limit": 40}, stream_mode="updates"):
        for node, delta in update.items():
            trace += delta.get("trace", [])
            report = delta.get("report", report)
            nxt = delta.get("next") if node == "supervisor" else "supervisor"
            nxt = None if nxt == "FINISH" else nxt
            yield report, render(trace, nxt), D.text_summary(rows)


def main() -> None:
    with gr.Blocks(title="Multi-agent reporting", css=CSS) as demo:
        gr.Markdown("## Multi-agent reporting\nA supervisor and three agents write a business report; code checks "
                    "every number. The trace on the right shows each step as it happens.")
        with gr.Row():
            dataset = gr.Dropdown(list(DATASETS), value=list(DATASETS)[0], label="Dataset")
            upload = gr.File(label="…or your CSV (month, product, revenue, orders, customers)", type="filepath")
        request = gr.Textbox(value="Produis le rapport d’activité à partir des ventes de l’entreprise.", label="Request")
        go = gr.Button("Run the team", variant="primary")
        with gr.Row():
            with gr.Column(scale=3):
                report = gr.Markdown(label="Report")
            with gr.Column(scale=2):
                trace = gr.HTML(label="Trace")
                with gr.Accordion("Indicators computed in code", open=False):
                    stats = gr.Textbox(lines=12, show_label=False)
        go.click(run, [dataset, upload, request], [report, trace, stats])
    demo.queue().launch(server_name=os.getenv("GRADIO_SERVER_NAME", "127.0.0.1"),
                        server_port=int(os.getenv("GRADIO_SERVER_PORT", "7861")))


if __name__ == "__main__":
    main()
