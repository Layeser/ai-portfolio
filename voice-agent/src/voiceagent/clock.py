"""The agent's notion of "today". Fixed by VOICEAGENT_TODAY (YYYY-MM-DD) in the evaluation, so that "tomorrow at 3 pm"
always resolves to the same date and runs are reproducible."""

from __future__ import annotations

import datetime as dt
import os

WEEKDAYS = {"fr": ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"],
            "en": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]}


class Day(dt.date):
    def plus(self, days: int) -> Day:
        d = self + dt.timedelta(days=days)
        return Day(d.year, d.month, d.day)


def today() -> Day:
    fixed = os.getenv("VOICEAGENT_TODAY")
    d = dt.date.fromisoformat(fixed) if fixed else dt.date.today()
    return Day(d.year, d.month, d.day)


def now_time() -> str:
    return os.getenv("VOICEAGENT_NOW", dt.datetime.now().strftime("%H:%M"))


def describe(lang: str = "en") -> str:
    """'Wednesday 2026-12-02, 09:00', with the next 7 days spelled out, for the system prompt."""
    d = today()
    week = ", ".join(f"{WEEKDAYS[lang][d.plus(i).weekday()]} = {d.plus(i)}" for i in range(1, 8))
    return f"{WEEKDAYS[lang][d.weekday()]} {d}, {now_time()} (Europe/Paris). Next days: {week}."
