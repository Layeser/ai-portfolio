"""Atelier Nord, the fictional company the assistant works for: a SQLite database (employees, leave balances, IT
tickets, room bookings), a small policy base, and the tools that operate on them.

Tools are created per employee (`build_tools(user, ...)`): "my leave balance" means the logged-in user, and access
rules are enforced inside the tools, so they hold whatever the model asks.
"""

from __future__ import annotations

import ast
import datetime as dt
import operator
import sqlite3
from pathlib import Path

from agentkit.guardrails import User
from agentkit.memory import LongTermMemory
from agentkit.text import BM25
from agentkit.tools import ToolRegistry, tool

ROOT = Path(__file__).resolve().parents[2]
POLICIES = ROOT / "data" / "policies.md"
ROOMS = {"Atelier": ("Lille", 8), "Verrière": ("Lille", 4), "Seine": ("Paris", 12)}

EMPLOYEES = [  # id, name, role, department, manager_id, paid leave days, RTT days
    (1, "Claire Martin", "employee", "finance", 4, 18.5, 6),
    (2, "Hugo Bernard", "it", "it", 4, 21.0, 8),
    (3, "Nadia Haddad", "hr", "hr", None, 12.0, 4),
    (4, "Julien Petit", "manager", "finance", None, 9.5, 2),
    (5, "Lucas Moreau", "employee", "sales", 4, 4.0, 0),
]


def connect(path: str | Path = ":memory:") -> sqlite3.Connection:
    db = sqlite3.connect(str(path), check_same_thread=False)
    db.row_factory = sqlite3.Row
    db.executescript("""
    CREATE TABLE IF NOT EXISTS employees (id INTEGER PRIMARY KEY, name TEXT, role TEXT, department TEXT,
        manager_id INTEGER, paid_leave REAL, rtt REAL);
    CREATE TABLE IF NOT EXISTS tickets (id INTEGER PRIMARY KEY, employee_id INTEGER, category TEXT, priority TEXT,
        description TEXT, status TEXT, created_at TEXT);
    CREATE TABLE IF NOT EXISTS bookings (id INTEGER PRIMARY KEY, employee_id INTEGER, room TEXT, day TEXT,
        start TEXT, end TEXT);
    CREATE TABLE IF NOT EXISTS leave_requests (id INTEGER PRIMARY KEY, employee_id INTEGER, start TEXT, end TEXT,
        kind TEXT, days REAL, status TEXT);
    """)
    if db.execute("SELECT COUNT(*) FROM employees").fetchone()[0] == 0:
        db.executemany("INSERT INTO employees VALUES (?, ?, ?, ?, ?, ?, ?)", EMPLOYEES)
        db.commit()
    return db


def users(db: sqlite3.Connection) -> list[User]:
    return [User(r["id"], r["name"], r["role"]) for r in db.execute("SELECT id, name, role FROM employees")]


def policy_sections() -> list[tuple[str, str, str]]:
    """(title, text, French keywords). The policies are in English; the keywords let a French query find them."""
    sections, title = [], None
    for line in POLICIES.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            title = line[3:].strip()
        elif title and line.startswith("Mots-clés"):
            sections[-1] = (*sections[-1][:2], line.split(":", 1)[1].strip())
        elif title and line.strip():
            sections.append((title, line.strip(), ""))
    return sections


_SECTIONS = policy_sections()
_INDEX = BM25([f"{t} {t} {body} {kw}" for t, body, kw in _SECTIONS])  # title counted twice: it names the topic


def working_days(start: dt.date, end: dt.date) -> int:
    return sum(1 for i in range((end - start).days + 1) if (start + dt.timedelta(i)).weekday() < 5)


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.Mod: operator.mod, ast.USub: operator.neg, ast.UAdd: operator.pos}


def safe_eval(expression: str) -> float:
    """Arithmetic only: the expression is parsed and only numbers and + - * / % ** are evaluated (never eval())."""
    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            if isinstance(node.op, ast.Pow) and abs(ev(node.right)) > 100:
                raise ValueError("exponent too large")
            return _OPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        raise ValueError("only numbers and + - * / % ** are allowed")
    return round(ev(ast.parse(expression, mode="eval")), 6)


def build_tools(user: User, db: sqlite3.Connection, memory: LongTermMemory | None = None,
                today: dt.date | None = None) -> ToolRegistry:
    today = today or dt.date.today()

    def employee(eid: int) -> sqlite3.Row:
        row = db.execute("SELECT * FROM employees WHERE id = ?", (eid,)).fetchone()
        if row is None:
            raise LookupError(f"no employee with id {eid}")
        return row

    def can_see(target: sqlite3.Row) -> bool:
        return target["id"] == user.id or user.role == "hr" or target["manager_id"] == user.id

    @tool
    def search_policies(query: str) -> list[dict]:
        """Search Atelier Nord's internal policies (travel, expenses, leave, remote work, IT, rooms, onboarding).

        Args:
            query: What to look for, in a few keywords (English or French).
        """
        return [{"section": _SECTIONS[i][0], "text": _SECTIONS[i][1]} for i, _ in _INDEX.top(query, 3)]

    @tool
    def get_leave_balance(employee_id: int = 0) -> dict:
        """Remaining paid-leave and RTT days of an employee.

        Args:
            employee_id: Employee id; 0 means the current employee. Others are visible to HR and to their manager.
        """
        target = employee(employee_id or user.id)
        if not can_see(target):
            raise PermissionError("you can only see your own balance, or your team's if you are their manager")
        return {"employee": target["name"], "paid_leave_days": target["paid_leave"], "rtt_days": target["rtt"]}

    @tool(roles={"hr", "manager"})
    def find_employee(name: str) -> list[dict]:
        """Find employees by name (HR and managers only).

        Args:
            name: Part of the first or last name.
        """
        rows = db.execute("SELECT id, name, role, department FROM employees WHERE name LIKE ?", (f"%{name}%",))
        return [dict(r) for r in rows]

    @tool(requires_approval=True)
    def request_leave(start_date: str, end_date: str, kind: str = "paid") -> dict:
        """Submit a leave request to the manager (dates YYYY-MM-DD, weekends not counted).

        Args:
            start_date: First day of leave, YYYY-MM-DD.
            end_date: Last day of leave, YYYY-MM-DD.
            kind: "paid" or "rtt".
        """
        start, end = dt.date.fromisoformat(start_date), dt.date.fromisoformat(end_date)
        if end < start:
            raise ValueError("end_date is before start_date")
        if start < today:
            raise ValueError("leave cannot start in the past")
        if kind not in ("paid", "rtt"):
            raise ValueError('kind must be "paid" or "rtt"')
        days = working_days(start, end)
        balance = employee(user.id)["paid_leave" if kind == "paid" else "rtt"]
        if days > balance:
            raise ValueError(f"{days} working days requested but only {balance} {kind} days left")
        cur = db.execute("INSERT INTO leave_requests (employee_id, start, end, kind, days, status) VALUES "
                         "(?, ?, ?, ?, ?, 'pending manager approval')", (user.id, start_date, end_date, kind, days))
        db.commit()
        return {"request_id": cur.lastrowid, "working_days": days, "status": "pending manager approval"}

    @tool(requires_approval=True)
    def create_it_ticket(category: str, description: str, priority: str = "normal") -> dict:
        """Open an IT ticket.

        Args:
            category: "hardware", "software", "access" or "security" (lost or stolen equipment).
            description: What is needed or what happened.
            priority: "low", "normal" or "high" (blocking problems and security incidents).
        """
        if category not in ("hardware", "software", "access", "security"):
            raise ValueError('category must be "hardware", "software", "access" or "security"')
        if priority not in ("low", "normal", "high"):
            raise ValueError('priority must be "low", "normal" or "high"')
        cur = db.execute("INSERT INTO tickets (employee_id, category, priority, description, status, created_at) "
                         "VALUES (?, ?, ?, ?, 'open', ?)", (user.id, category, priority, description, today.isoformat()))
        db.commit()
        return {"ticket_id": cur.lastrowid, "status": "open", "category": category, "priority": priority}

    @tool
    def list_my_tickets() -> list[dict]:
        """The current employee's IT tickets."""
        rows = db.execute("SELECT id, category, priority, description, status, created_at FROM tickets "
                          "WHERE employee_id = ? ORDER BY id", (user.id,))
        return [dict(r) for r in rows]

    @tool
    def room_availability(room: str, day: str) -> dict:
        """Bookings of a meeting room on a day.

        Args:
            room: "Atelier", "Verrière" (Lille) or "Seine" (Paris).
            day: Date, YYYY-MM-DD.
        """
        if room not in ROOMS:
            raise ValueError(f"unknown room; rooms are {list(ROOMS)}")
        rows = db.execute("SELECT start, end FROM bookings WHERE room = ? AND day = ? ORDER BY start", (room, day))
        return {"room": room, "city": ROOMS[room][0], "capacity": ROOMS[room][1], "day": day,
                "booked": [dict(r) for r in rows]}

    @tool(requires_approval=True)
    def book_room(room: str, day: str, start: str, end: str) -> dict:
        """Book a meeting room (08:00-20:00, at most 4 hours).

        Args:
            room: "Atelier", "Verrière" (Lille) or "Seine" (Paris).
            day: Date, YYYY-MM-DD.
            start: Start time, HH:MM.
            end: End time, HH:MM.
        """
        if room not in ROOMS:
            raise ValueError(f"unknown room; rooms are {list(ROOMS)}")
        date = dt.date.fromisoformat(day)
        t0, t1 = dt.time.fromisoformat(start), dt.time.fromisoformat(end)
        if date < today:
            raise ValueError("cannot book a day in the past")
        if not (dt.time(8) <= t0 < t1 <= dt.time(20)):
            raise ValueError("bookings must be between 08:00 and 20:00, with start before end")
        if (dt.datetime.combine(date, t1) - dt.datetime.combine(date, t0)) > dt.timedelta(hours=4):
            raise ValueError("a booking lasts at most 4 hours")
        clash = db.execute("SELECT start, end FROM bookings WHERE room = ? AND day = ? AND start < ? AND end > ?",
                           (room, day, end, start)).fetchone()
        if clash:
            raise ValueError(f"{room} is already booked from {clash['start']} to {clash['end']} that day")
        cur = db.execute("INSERT INTO bookings (employee_id, room, day, start, end) VALUES (?, ?, ?, ?, ?)",
                         (user.id, room, day, start, end))
        db.commit()
        return {"booking_id": cur.lastrowid, "room": room, "day": day, "start": start, "end": end}

    @tool
    def calculator(expression: str) -> float:
        """Exact arithmetic (+ - * / % **), for totals, budgets or day counts.

        Args:
            expression: For example "3 * 140 + 2 * 22".
        """
        return safe_eval(expression)

    registry = ToolRegistry().register(search_policies, get_leave_balance, find_employee, request_leave,
                                       create_it_ticket, list_my_tickets, room_availability, book_room, calculator)
    if memory is not None:
        @tool
        def remember(fact: str) -> str:
            """Save a durable fact or preference about the current employee for later sessions (not a passing detail).

            Args:
                fact: One short sentence, e.g. "Works from the Lille office on Mondays".
            """
            memory.add(user.id, fact)
            return "saved"

        registry.register(remember)
    return registry


PERSONA = ("You are the internal assistant of Atelier Nord (a fictional company). You help employees with HR, travel, "
           "expenses, IT and meeting rooms, using the company's tools and policies.")
