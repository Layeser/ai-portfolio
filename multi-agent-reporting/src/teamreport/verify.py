"""Deterministic checks on the report: the code, not an LLM, decides whether a number is allowed.

A number in the report is accepted only if it appears in the output of the statistics tools (same value, up to the
rounding a writer naturally does: "140,0 %" may become "140 %", "189 000 €" may become "189 k€").
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

SECTIONS = ("Synthèse", "Chiffres clés", "Analyse", "Recommandations")

_SP = "[   ]"
_NUM = re.compile(rf"(?<![\w.,])([+\-−]?)(\d{{1,3}}(?:{_SP}\d{{3}})+|\d+)(?:[.,](\d+))?{_SP}?([kKmM](?:€|EUR)?)?(?![\w])")
_DATE = re.compile(r"\b(19|20)\d{2}-\d{2}\b")
_LIST = re.compile(r"(?m)^\s*\d+[.)]\s")


def numbers(text: str) -> list[float]:
    """Every number written in the text, as a float ("189 000 €" -> 189000, "+12,5 %" -> 12.5, "1,2 M€" -> 1.2e6)."""
    text = _LIST.sub(" ", _DATE.sub(" ", text))
    out = []
    for sign, whole, frac, unit in _NUM.findall(text):
        value = float(re.sub(_SP, "", whole) + (f".{frac}" if frac else ""))
        if unit and unit[0] in "kK":  # careful: "" is "in" every string
            value *= 1_000
        elif unit and unit[0] in "mM":
            value *= 1_000_000
        out.append(-value if sign and sign in "-−" else value)
    return out


def _exempt(x: float) -> bool:
    """Small counts ("trois actions", "6 mois") and years are not indicators."""
    return (float(x).is_integer() and 0 <= x <= 12) or (float(x).is_integer() and 2000 <= x <= 2100)


def _matches(x: float, allowed: list[float]) -> bool:
    for a in allowed:
        for v in (x, abs(x)):
            if abs(v - a) <= 0.51 or abs(v - abs(a)) <= 0.51 or (abs(a) >= 1000 and abs(v - abs(a)) <= 0.005 * abs(a)):
                return True
    return False


@dataclass
class Verdict:
    ok: bool
    untraced: list[float] = field(default_factory=list)
    missing_sections: list[str] = field(default_factory=list)

    def feedback(self) -> str:
        parts = []
        if self.untraced:
            vals = ", ".join(f"{v:g}" for v in self.untraced[:8])
            parts.append(f"Ces nombres ne figurent dans aucun résultat des outils statistiques : {vals}. "
                         "Supprime-les ou remplace-les par un chiffre fourni, sans recalculer.")
        if self.missing_sections:
            parts.append(f"Parties manquantes : {', '.join(self.missing_sections)}.")
        return " ".join(parts)


def verify(report: str, statistics_text: str) -> Verdict:
    allowed = numbers(statistics_text)
    untraced = [x for x in numbers(report) if not _exempt(x) and not _matches(x, allowed)]
    missing = [s for s in SECTIONS if s.lower() not in report.lower()]
    return Verdict(ok=not untraced and not missing, untraced=untraced, missing_sections=missing)
