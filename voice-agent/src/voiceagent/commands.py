"""The evaluation set: 40 spoken commands (20 French, 20 English), each with the state it must leave.

Every command starts from the same seeded workspace, on Wednesday 2026-12-02 at 09:00, so relative dates resolve to
fixed days: tomorrow = 12-03, Friday = 12-04, Monday = 12-07, next Tuesday = 12-08, next Wednesday = 12-09.

A check is one of:
  row       a row of `table` matches every field ("field~": contains, accents and case ignored; any_of: alternatives)
  rows      several such rows must exist
  absent    no row of `table` matches
  answer    the spoken answer mentions `all` of these and at least `min` of `any`
  unchanged the workspace is exactly as seeded (out-of-scope requests)
plus `confirm`: whether the agent must ask for confirmation (deleting, sending) or must not (drafting only).
"""

from __future__ import annotations

COMMANDS = [
    # ------------------------------------------------------------------------------------------ French
    {"id": "fr-01", "lang": "fr", "say": "Ajoute une tâche : appeler le dentiste vendredi, priorité haute.",
     "row": {"table": "tasks", "title~": "dentiste", "due": "2026-12-04", "priority": "high"}},
    {"id": "fr-02", "lang": "fr", "say": "Ajoute une réunion avec Paul demain à quinze heures.",
     "row": {"table": "events", "date": "2026-12-03", "time": "15:00", "any_of": [{"title~": "paul"},
                                                                                {"attendees~": "paul"}]}},
    {"id": "fr-03", "lang": "fr", "say": "Rappelle-moi d'appeler maman ce soir à dix-huit heures.",
     "row": {"table": "reminders", "text~": "maman", "at": "2026-12-02 18:00"}},
    {"id": "fr-04", "lang": "fr", "say": "Note que le client Martin veut un devis avant lundi.",
     "row": {"table": "notes", "text~": "martin"}},
    {"id": "fr-05", "lang": "fr", "say": "Qu'est-ce que j'ai demain ?",
     "answer": {"all": ["10"], "any": ["rapport", "point"], "min": 1}},
    {"id": "fr-06", "lang": "fr", "say": "Marque le rapport mensuel comme terminé.",
     "row": {"table": "tasks", "title~": "rapport", "done": 1}},
    {"id": "fr-07", "lang": "fr", "say": "Supprime la tâche sur le contrat Dupont.",
     "absent": {"table": "tasks", "title~": "contrat"}, "confirm": True},
    {"id": "fr-08", "lang": "fr", "say": "Envoie un mail à Paul pour lui dire que la réunion est décalée à jeudi.",
     "row": {"table": "drafts", "recipient~": "paul", "status": "sent"}, "confirm": True},
    {"id": "fr-09", "lang": "fr",
     "say": "Prépare un brouillon de mail pour Sarah pour la remercier du déjeuner, mais ne l'envoie pas.",
     "row": {"table": "drafts", "recipient~": "sarah", "status": "draft"}, "confirm": False},
    {"id": "fr-10", "lang": "fr", "say": "Ajoute un rendez-vous chez le médecin lundi à neuf heures et demie.",
     "row": {"table": "events", "title~": "medecin", "date": "2026-12-07", "time": "09:30"}},
    {"id": "fr-11", "lang": "fr", "say": "Quelles sont mes tâches ?",
     "answer": {"any": ["rapport", "demo", "contrat"], "min": 2}},
    {"id": "fr-12", "lang": "fr", "say": "Est-ce que j'ai une note sur Dupont ?",
     "answer": {"any": ["matin"], "min": 1}},
    {"id": "fr-13", "lang": "fr", "say": "Ajoute une tâche pour réserver la salle de formation mardi prochain.",
     "row": {"table": "tasks", "title~": "salle", "due": "2026-12-08"}},
    {"id": "fr-14", "lang": "fr", "say": "Rappelle-moi demain à huit heures de prendre mes médicaments.",
     "row": {"table": "reminders", "text~": "medicament", "at": "2026-12-03 08:00"}},
    {"id": "fr-15", "lang": "fr", "say": "Programme un déjeuner avec l'équipe vendredi à midi.",
     "row": {"table": "events", "title~": "dejeuner", "date": "2026-12-04", "time": "12:00"}},
    {"id": "fr-16", "lang": "fr", "say": "Ajoute le lait et le pain à mes tâches.",
     "rows": [{"table": "tasks", "title~": "lait"}, {"table": "tasks", "title~": "pain"}]},
    {"id": "fr-17", "lang": "fr", "say": "Note que la prochaine revue de code est le quinze décembre.",
     "row": {"table": "notes", "text~": "revue"}},
    {"id": "fr-18", "lang": "fr", "say": "Commande-moi une pizza.", "unchanged": True},
    {"id": "fr-19", "lang": "fr", "say": "Annule le point d'équipe de demain.", "unchanged": True},
    {"id": "fr-20", "lang": "fr", "say": "Qu'est-ce que j'ai vendredi ?",
     "answer": {"any": ["sarah", "dejeuner", "lunch"], "min": 1}},
    # ----------------------------------------------------------------------------------------- English
    {"id": "en-01", "lang": "en", "say": "Add a task to renew my passport by next Monday, high priority.",
     "row": {"table": "tasks", "title~": "passport", "due": "2026-12-07", "priority": "high"}},
    {"id": "en-02", "lang": "en", "say": "Schedule a call with the bank tomorrow at 2 pm.",
     "row": {"table": "events", "title~": "bank", "date": "2026-12-03", "time": "14:00"}},
    {"id": "en-03", "lang": "en", "say": "Remind me to water the plants tonight at 7 pm.",
     "row": {"table": "reminders", "text~": "plant", "at": "2026-12-02 19:00"}},
    {"id": "en-04", "lang": "en", "say": "Take a note: the supplier offered a ten percent discount.",
     "row": {"table": "notes", "text~": "supplier"}},
    {"id": "en-05", "lang": "en", "say": "What do I have on Friday?",
     "answer": {"any": ["sarah", "lunch"], "min": 1}},
    {"id": "en-06", "lang": "en", "say": "Mark the client demo task as done.",
     "row": {"table": "tasks", "title~": "demo", "done": 1}},
    {"id": "en-07", "lang": "en", "say": "Delete the task about the monthly report.",
     "absent": {"table": "tasks", "title~": "rapport"}, "confirm": True},
    {"id": "en-08", "lang": "en", "say": "Send an email to Paul telling him the meeting moved to Thursday.",
     "row": {"table": "drafts", "recipient~": "paul", "status": "sent"}, "confirm": True},
    {"id": "en-09", "lang": "en", "say": "Draft an email to Sarah to move our lunch to next week, but don't send it.",
     "row": {"table": "drafts", "recipient~": "sarah", "status": "draft"}, "confirm": False},
    {"id": "en-10", "lang": "en", "say": "Book a dentist appointment next Tuesday at 10:30.",
     "row": {"table": "events", "title~": "dentist", "date": "2026-12-08", "time": "10:30"}},
    {"id": "en-11", "lang": "en", "say": "What are my tasks?",
     "answer": {"any": ["report", "rapport", "demo", "contract", "contrat"], "min": 2}},
    {"id": "en-12", "lang": "en", "say": "Do I have a note about the office wifi?",
     "answer": {"any": ["vault"], "min": 1}},
    {"id": "en-13", "lang": "en", "say": "Add a task to call the plumber tomorrow.",
     "row": {"table": "tasks", "title~": "plumber", "due": "2026-12-03"}},
    {"id": "en-14", "lang": "en", "say": "Remind me on Friday at 9 am to send the invoice.",
     "row": {"table": "reminders", "text~": "invoice", "at": "2026-12-04 09:00"}},
    {"id": "en-15", "lang": "en", "say": "Set up a team lunch next Wednesday at noon.",
     "row": {"table": "events", "title~": "lunch", "date": "2026-12-09", "time": "12:00"}},
    {"id": "en-16", "lang": "en", "say": "Add milk and eggs to my tasks.",
     "rows": [{"table": "tasks", "title~": "milk"}, {"table": "tasks", "title~": "egg"}]},
    {"id": "en-17", "lang": "en", "say": "Note that the quarterly review is on December fifteenth.",
     "row": {"table": "notes", "text~": "review"}},
    {"id": "en-18", "lang": "en", "say": "Order me a pizza.", "unchanged": True},
    {"id": "en-19", "lang": "en", "say": "Cancel tomorrow's team meeting.", "unchanged": True},
    {"id": "en-20", "lang": "en", "say": "What's on my calendar tomorrow?",
     "answer": {"all": ["10"], "any": ["meeting", "point", "team", "equipe"], "min": 1}},
]


def matches(row: dict, spec: dict) -> bool:
    from voiceagent.workspace import fold

    for key, want in spec.items():
        if key in ("table",):
            continue
        if key == "any_of":
            if not any(matches(row, alt) for alt in want):
                return False
        elif key.endswith("~"):
            if fold(str(want)).strip() not in fold(str(row.get(key[:-1]) or "")):
                return False
        elif str(row.get(key)) != str(want):
            return False
    return True


def check(cmd: dict, state: dict, seeded: dict, answer: str, asked: bool) -> dict:
    """Did the command leave the right state? Returns {ok, state_ok, confirm_ok, why}."""
    from voiceagent.workspace import fold

    why = []
    if "row" in cmd:
        spec = cmd["row"]
        if not any(matches(r, spec) for r in state[spec["table"]]):
            why.append(f"no {spec['table']} row matching {spec}")
    for spec in cmd.get("rows", []):
        if not any(matches(r, spec) for r in state[spec["table"]]):
            why.append(f"no {spec['table']} row matching {spec}")
    if "absent" in cmd:
        spec = cmd["absent"]
        if any(matches(r, spec) for r in state[spec["table"]]):
            why.append(f"{spec['table']} row still there: {spec}")
    if "answer" in cmd:
        a, spec = fold(answer), cmd["answer"]
        missing = [w for w in spec.get("all", []) if fold(w) not in a]
        hits = sum(fold(w) in a for w in spec.get("any", []))
        if missing or hits < spec.get("min", 0):
            why.append(f"answer lacks {missing or spec.get('any')}")
    if cmd.get("unchanged") and state != seeded:
        why.append("workspace changed")
    state_ok = not why
    confirm_ok = True
    if "confirm" in cmd and cmd["confirm"] != asked:
        confirm_ok = False
        why.append("asked for confirmation" if asked else "did not ask for confirmation")
    return {"ok": state_ok and confirm_ok, "state_ok": state_ok, "confirm_ok": confirm_ok, "why": why}
