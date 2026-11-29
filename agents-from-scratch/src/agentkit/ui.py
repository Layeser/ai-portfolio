"""Chat UI that shows what the agent does:  python -m agentkit.ui  ->  http://127.0.0.1:7860

Left: the conversation. Right: the trace of the last request (thoughts, tool calls, observations) and, when an action
needs approval, the exact call with Approve / Decline buttons. With AGENT_API_URL set (Docker Compose), the UI is a
client of the API; otherwise it runs the service in-process.
"""

from __future__ import annotations

import json
import os

import gradio as gr


class Backend:
    def __init__(self):
        self.url = os.getenv("AGENT_API_URL")
        if not self.url:
            from agentkit.api import default_service

            self.svc = default_service()

    def users(self) -> list[dict]:
        if self.url:
            import httpx

            return httpx.get(f"{self.url}/users", timeout=30).json()
        return [u.__dict__ for u in self.svc.users()]

    def chat(self, user_id: int, message: str, session_id: str | None, plan: bool) -> dict:
        if self.url:
            import httpx

            r = httpx.post(f"{self.url}/chat", json={"user_id": user_id, "message": message,
                                                     "session_id": session_id, "plan": plan}, timeout=300)
            r.raise_for_status()
            return r.json()
        return self.svc.chat(user_id, message, session_id, plan)

    def decide(self, session_id: str, approved: bool) -> dict:
        if self.url:
            import httpx

            r = httpx.post(f"{self.url}/decide", json={"session_id": session_id, "approved": approved}, timeout=300)
            r.raise_for_status()
            return r.json()
        return self.svc.decide(session_id, approved)


def render_trace(result: dict) -> str:
    lines = []
    if result.get("plan"):
        lines.append("**Plan**\n" + "\n".join(f"{i}. {s}" for i, s in enumerate(result["plan"], 1)))
    for i, step in enumerate(result.get("steps", []), 1):
        lines.append(f"**Step {i}**")
        if step.get("thought"):
            lines.append(f"> {step['thought']}")
        for call, obs in zip(step.get("calls", []), step.get("observations", []), strict=False):
            lines.append(f"- `{call['name']}({json.dumps(call['arguments'], ensure_ascii=False)})` → "
                         f"`{json.dumps(obs.get('output', obs.get('error')), ensure_ascii=False, default=str)[:300]}`")
        if step.get("error"):
            lines.append(f"- ⚠️ {step['error']}")
    if result.get("status") == "approval_required":
        for call in result.get("pending", []):
            lines.append(f"\n**Waiting for your approval:** `{call['name']}({json.dumps(call['arguments'], ensure_ascii=False)})`")
    return "\n\n".join(lines) or "_No step yet._"


def answer_text(result: dict) -> str:
    if result.get("status") == "approval_required":
        call = result["pending"][0]
        return f"I am about to run **{call['name']}** with `{json.dumps(call['arguments'], ensure_ascii=False)}`. Approve?"
    return result.get("answer") or "(no answer)"


def main() -> None:
    backend = Backend()
    people = backend.users()
    choices = [f"{u['id']} · {u['name']} ({u['role']})" for u in people]

    with gr.Blocks(title="Atelier Nord assistant") as demo:
        gr.Markdown("## Atelier Nord assistant — an agent built from scratch\nTool calling, ReAct, memory, "
                    "reflection, planning and human approval, without an agent framework.")
        session = gr.State(None)
        with gr.Row():
            with gr.Column(scale=3):
                who = gr.Dropdown(choices, value=choices[0], label="Logged in as")
                plan = gr.Checkbox(False, label="Plan first (plan-and-execute)")
                chat = gr.Chatbot(type="messages", height=430)
                msg = gr.Textbox(placeholder="e.g. How many leave days do I have left? / I lost my laptop in the train",
                                 label="Message")
                with gr.Row(visible=False) as approval:
                    yes = gr.Button("Approve", variant="primary")
                    no = gr.Button("Decline")
            with gr.Column(scale=2):
                trace = gr.Markdown("_The agent's steps appear here._")

        def send(text, history, who_value, plan_value, sid):
            uid = int(who_value.split(" · ")[0])
            result = backend.chat(uid, text, sid, plan_value)
            history = history + [{"role": "user", "content": text}, {"role": "assistant", "content": answer_text(result)}]
            return "", history, render_trace(result), result["session_id"], gr.update(
                visible=result.get("status") == "approval_required")

        def decide(approved, history, sid):
            result = backend.decide(sid, approved)
            history = history + [{"role": "assistant", "content": answer_text(result)}]
            return history, render_trace(result), gr.update(visible=result.get("status") == "approval_required")

        def switch_user(_):
            return [], "_The agent's steps appear here._", None, gr.update(visible=False)

        msg.submit(send, [msg, chat, who, plan, session], [msg, chat, trace, session, approval])
        yes.click(lambda h, s: decide(True, h, s), [chat, session], [chat, trace, approval])
        no.click(lambda h, s: decide(False, h, s), [chat, session], [chat, trace, approval])
        who.change(switch_user, who, [chat, trace, session, approval])

    demo.launch()


if __name__ == "__main__":
    main()
