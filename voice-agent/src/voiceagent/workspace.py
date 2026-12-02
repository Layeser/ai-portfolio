"""The agent's workspace: tasks, notes, calendar events, reminders and e-mail drafts, in SQLite.

Everything the agent does is a row here, so the evaluation checks the resulting state, not the agent's wording.
E-mails are only drafted, never sent.
"""

from __future__ import annotations

import sqlite3
import unicodedata
from dataclasses import dataclass
from pathlib import Path

SCHEMA = """
create table if not exists tasks (id integer primary key, title text not null, due text, priority text default 'normal',
                                  done integer default 0);
create table if not exists notes (id integer primary key, text text not null, tags text default '');
create table if not exists events (id integer primary key, title text not null, date text not null, time text,
                                   duration_min integer default 60, attendees text default '');
create table if not exists reminders (id integer primary key, text text not null, at text not null);
create table if not exists drafts (id integer primary key, recipient text not null, subject text not null,
                                   body text not null, status text default 'draft');
"""


def fold(text: str) -> str:
    """Lower case, accents removed, punctuation as spaces."""
    t = "".join(c for c in unicodedata.normalize("NFKD", text.lower()) if not unicodedata.combining(c))
    return "".join(c if c.isalnum() else " " for c in t)


@dataclass
class Workspace:
    db: sqlite3.Connection

    @classmethod
    def open(cls, path: str | Path = ":memory:") -> Workspace:
        db = sqlite3.connect(str(path), check_same_thread=False)
        db.row_factory = sqlite3.Row
        db.executescript(SCHEMA)
        return cls(db)

    def _insert(self, table: str, **values) -> int:
        cols = ", ".join(values)
        cur = self.db.execute(f"insert into {table} ({cols}) values ({', '.join('?' * len(values))})",  # noqa: S608
                              tuple(values.values()))
        self.db.commit()
        return cur.lastrowid

    def rows(self, table: str, where: str = "1=1", args: tuple = ()) -> list[dict]:
        return [dict(r) for r in self.db.execute(f"select * from {table} where {where} order by id", args)]  # noqa: S608

    # ------------------------------------------------------------------------------------------------ tasks
    def add_task(self, title: str, due: str | None = None, priority: str = "normal") -> dict:
        return self.rows("tasks", "id=?", (self._insert("tasks", title=title, due=due, priority=priority),))[0]

    def find_tasks(self, query: str) -> list[dict]:
        """Tasks sharing words with the query, best match first ("contrat Dupont" finds "Relire le contrat de
        Dupont"); accents and case ignored, words of 1-2 letters skipped."""
        words = {w for w in fold(query).split() if len(w) > 2}
        scored = [(len(words & set(fold(t["title"]).split())), t) for t in self.rows("tasks")]
        return [t for s, t in sorted(scored, key=lambda x: -x[0]) if s > 0]

    def complete_task(self, task_id: int) -> dict | None:
        self.db.execute("update tasks set done=1 where id=?", (task_id,))
        self.db.commit()
        found = self.rows("tasks", "id=?", (task_id,))
        return found[0] if found else None

    def delete_task(self, task_id: int) -> bool:
        cur = self.db.execute("delete from tasks where id=?", (task_id,))
        self.db.commit()
        return cur.rowcount > 0

    # ------------------------------------------------------------------------------------------- the rest
    def add_note(self, text: str, tags: str = "") -> dict:
        return self.rows("notes", "id=?", (self._insert("notes", text=text, tags=tags),))[0]

    def search_notes(self, query: str) -> list[dict]:
        words = [w for w in query.lower().split() if len(w) > 2] or [query.lower()]
        return [n for n in self.rows("notes") if any(w in (n["text"] + " " + n["tags"]).lower() for w in words)]

    def add_event(self, title: str, date: str, time: str | None = None, duration_min: int = 60,
                  attendees: str = "") -> dict:
        eid = self._insert("events", title=title, date=date, time=time, duration_min=duration_min,
                           attendees=attendees)
        return self.rows("events", "id=?", (eid,))[0]

    def events_on(self, date: str) -> list[dict]:
        return self.rows("events", "date=?", (date,))

    def add_reminder(self, text: str, at: str) -> dict:
        return self.rows("reminders", "id=?", (self._insert("reminders", text=text, at=at),))[0]

    def add_draft(self, recipient: str, subject: str, body: str) -> dict:
        return self.rows("drafts", "id=?", (self._insert("drafts", recipient=recipient, subject=subject,
                                                         body=body),))[0]

    def send_draft(self, draft_id: int) -> dict | None:
        """Marks the draft as sent. Nothing leaves the machine: this is a demo workspace."""
        self.db.execute("update drafts set status='sent' where id=?", (draft_id,))
        self.db.commit()
        found = self.rows("drafts", "id=?", (draft_id,))
        return found[0] if found else None

    def day(self, date: str) -> dict:
        """Everything on a given day: events, open tasks due that day, reminders."""
        return {"date": date, "events": self.events_on(date),
                "tasks_due": self.rows("tasks", "due=? and done=0", (date,)),
                "reminders": self.rows("reminders", "at like ?", (f"{date}%",))}

    def snapshot(self) -> dict[str, list[dict]]:
        return {t: self.rows(t) for t in ("tasks", "events", "reminders", "notes", "drafts")}

    def seed(self) -> None:
        """A few existing items, so that "what do I have tomorrow?" or "mark the report as done" mean something."""
        from voiceagent.clock import today

        d = today()
        self.add_task("Envoyer le rapport mensuel", due=str(d.plus(1)), priority="high")
        self.add_task("Prepare the client demo", due=str(d.plus(3)))
        self.add_task("Relire le contrat de Dupont")
        self.add_event("Point d'équipe", str(d.plus(1)), "10:00", 30, "équipe data")
        self.add_event("Lunch with Sarah", str(d.plus(2)), "12:30", 60, "Sarah")
        self.add_note("Le client Dupont préfère être contacté le matin", "client dupont")
        self.add_note("Wi-Fi password for the office guest network is in the shared vault", "office")
