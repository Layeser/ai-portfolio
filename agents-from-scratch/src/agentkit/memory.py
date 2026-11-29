"""Memory for a model that has none.

* Short-term memory: the conversation of the current session. The last turns are kept verbatim; older turns are folded
  into a running summary written by the model, so the prompt stays within a budget however long the session lasts.
* Long-term memory: facts and preferences stored in SQLite per user, found again with BM25 and injected into the
  prompt of later sessions. The agent writes to it through a `remember` tool.
"""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path

from agentkit.llm import LLM
from agentkit.text import BM25

SUMMARY_PROMPT = ("Summarise this conversation between an employee and the company assistant in at most 5 short "
                  "bullet points. Keep facts, decisions, numbers and open requests; drop small talk.")


@dataclass
class ShortTermMemory:
    max_turns: int = 6  # turns kept verbatim (one turn = user message + assistant answer)
    summarizer: LLM | None = None
    turns: list[tuple[str, str]] = field(default_factory=list)
    summary: str = ""

    def add(self, user_message: str, answer: str) -> None:
        self.turns.append((user_message, answer))
        if len(self.turns) > self.max_turns:
            overflow, self.turns = self.turns[: -self.max_turns], self.turns[-self.max_turns:]
            self._fold(overflow)

    def _fold(self, old_turns: list[tuple[str, str]]) -> None:
        text = "\n".join(f"Employee: {u}\nAssistant: {a}" for u, a in old_turns)
        if self.summarizer is None:  # no model: keep a truncated trace rather than nothing
            self.summary = (self.summary + "\n" + text)[-1500:].strip()
            return
        previous = f"Previous summary:\n{self.summary}\n\n" if self.summary else ""
        self.summary = self.summarizer.chat([{"role": "system", "content": SUMMARY_PROMPT},
                                             {"role": "user", "content": previous + text}])

    def as_messages(self) -> list[dict]:
        messages = []
        if self.summary:
            messages.append({"role": "system", "content": f"Summary of the earlier conversation:\n{self.summary}"})
        for u, a in self.turns:
            messages += [{"role": "user", "content": u}, {"role": "assistant", "content": f"<final>{a}</final>"}]
        return messages


class LongTermMemory:
    def __init__(self, path: str | Path = ":memory:"):
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.execute("""CREATE TABLE IF NOT EXISTS memories (
            id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL, kind TEXT NOT NULL, content TEXT NOT NULL,
            created_at REAL NOT NULL)""")
        self.db.commit()

    def add(self, user_id: int, content: str, kind: str = "fact") -> int:
        content = " ".join(content.split())
        existing = self.db.execute("SELECT id FROM memories WHERE user_id = ? AND content = ?",
                                   (user_id, content)).fetchone()
        if existing:  # do not store the same fact twice
            return existing[0]
        cur = self.db.execute("INSERT INTO memories (user_id, kind, content, created_at) VALUES (?, ?, ?, ?)",
                              (user_id, kind, content, time.time()))
        self.db.commit()
        return cur.lastrowid

    def all(self, user_id: int) -> list[str]:
        rows = self.db.execute("SELECT content FROM memories WHERE user_id = ? ORDER BY created_at", (user_id,))
        return [r[0] for r in rows]

    def search(self, user_id: int, query: str, k: int = 3) -> list[str]:
        """The k memories of this user most relevant to the query (BM25); only this user's memories are searched."""
        items = self.all(user_id)
        if not items:
            return []
        return [items[i] for i, _ in BM25(items).top(query, k)]

    def forget(self, user_id: int) -> None:
        self.db.execute("DELETE FROM memories WHERE user_id = ?", (user_id,))
        self.db.commit()
