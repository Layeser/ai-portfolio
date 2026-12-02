"""The tools the agent can call, each a thin wrapper over the workspace. Two of them change something that cannot be
taken back (deleting a task, sending an e-mail): they are SENSITIVE, and the graph asks the user before running them."""

from __future__ import annotations

from typing import Literal

from langchain_core.tools import StructuredTool
from voiceagent.workspace import Workspace

SENSITIVE = {"delete_task", "send_email"}


def build(ws: Workspace) -> list[StructuredTool]:
    def add_task(title: str, due: str | None = None, priority: Literal["low", "normal", "high"] = "normal") -> dict:
        """Add a task to the to-do list. due: YYYY-MM-DD, only if the user gave a date."""
        return ws.add_task(title, due, priority)

    def list_tasks(include_done: bool = False) -> list[dict]:
        """List the tasks (open ones only unless include_done)."""
        return [t for t in ws.rows("tasks") if include_done or not t["done"]]

    def find_tasks(query: str) -> list[dict]:
        """Find tasks whose title contains the query (use it to get a task id from what the user said)."""
        return ws.find_tasks(query)

    def complete_task(task_id: int) -> dict:
        """Mark a task as done."""
        return ws.complete_task(task_id) or {"error": f"no task {task_id}"}

    def delete_task(task_id: int) -> dict:
        """Delete a task for good. The user is asked to confirm before it runs."""
        return {"deleted": ws.delete_task(task_id), "task_id": task_id}

    def add_event(title: str, date: str, time: str | None = None, duration_min: int = 60,
                  attendees: str = "") -> dict:
        """Add a calendar event. date: YYYY-MM-DD; time: HH:MM (24 h)."""
        return ws.add_event(title, date, time, duration_min, attendees)

    def day_overview(date: str) -> dict:
        """Everything planned on a day (YYYY-MM-DD): events, tasks due, reminders. Use it for "what do I have ...?"."""
        return ws.day(date)

    def set_reminder(text: str, at: str) -> dict:
        """Remind the user of something. at: 'YYYY-MM-DD HH:MM' (24 h)."""
        return ws.add_reminder(text, at)

    def add_note(text: str, tags: str = "") -> dict:
        """Save a note. tags: a few comma-separated keywords."""
        return ws.add_note(text, tags)

    def search_notes(query: str) -> list[dict]:
        """Search the notes by keywords."""
        return ws.search_notes(query)

    def draft_email(recipient: str, subject: str, body: str) -> dict:
        """Write an e-mail draft (not sent). Write the body in the language the user spoke."""
        return ws.add_draft(recipient, subject, body)

    def send_email(draft_id: int) -> dict:
        """Send a drafted e-mail. The user is asked to confirm before it runs."""
        return ws.send_draft(draft_id) or {"error": f"no draft {draft_id}"}

    fns = [add_task, list_tasks, find_tasks, complete_task, delete_task, add_event, day_overview, set_reminder,
           add_note, search_notes, draft_email, send_email]
    return [StructuredTool.from_function(f) for f in fns]
