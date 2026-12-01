"""Sales data and every indicator the agents may quote, computed in code.

The agents never compute a number themselves: the statistics agent calls these functions as tools, and the verifier
checks that every number in the final report comes from their output.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, pstdev

REQUIRED = ("month", "product", "revenue", "orders", "customers")


@dataclass(frozen=True)
class Row:
    month: str  # YYYY-MM
    product: str
    revenue: float
    orders: int
    customers: int


def parse(records: list[dict]) -> list[Row]:
    rows = []
    for i, r in enumerate(records, 1):
        missing = [k for k in REQUIRED if k not in r or str(r[k]).strip() == ""]
        if missing:
            raise ValueError(f"row {i}: missing {', '.join(missing)}")
        row = Row(str(r["month"]).strip(), str(r["product"]).strip(), float(r["revenue"]), int(r["orders"]),
                  int(r["customers"]))
        if row.revenue < 0 or row.orders < 0 or row.customers < 0:
            raise ValueError(f"row {i}: negative value")
        rows.append(row)
    if not rows:
        raise ValueError("no data")
    return rows


def load_csv(path) -> list[Row]:
    with Path(path).open(newline="", encoding="utf-8") as f:
        return parse(list(csv.DictReader(f)))


def months(rows: list[Row]) -> list[str]:
    return sorted({r.month for r in rows})


def products(rows: list[Row]) -> list[str]:
    return sorted({r.product for r in rows})


def _sum(rows, key):
    return sum(getattr(r, key) for r in rows)


def by_month(rows: list[Row]) -> dict[str, dict]:
    return {m: {"revenue": _sum([r for r in rows if r.month == m], "revenue"),
                "orders": _sum([r for r in rows if r.month == m], "orders"),
                "customers": _sum([r for r in rows if r.month == m], "customers")} for m in months(rows)}


def by_product(rows: list[Row]) -> dict[str, dict]:
    out = {}
    ms = months(rows)
    for p in products(rows):
        sub = [r for r in rows if r.product == p]
        first = _sum([r for r in sub if r.month == ms[0]], "revenue")
        last = _sum([r for r in sub if r.month == ms[-1]], "revenue")
        revenue, orders = _sum(sub, "revenue"), _sum(sub, "orders")
        out[p] = {"revenue": revenue, "orders": orders, "basket": revenue / orders if orders else 0.0,
                  "first": first, "last": last, "growth_pct": (last - first) / first * 100 if first else None}
    return out


def summary(rows: list[Row]) -> dict:
    monthly = by_month(rows)
    ms = list(monthly)
    rev = [monthly[m]["revenue"] for m in ms]
    total, orders = sum(rev), sum(monthly[m]["orders"] for m in ms)
    changes = {f"{a} -> {b}": (monthly[b]["revenue"] - monthly[a]["revenue"]) / monthly[a]["revenue"] * 100
               for a, b in zip(ms, ms[1:], strict=False) if monthly[a]["revenue"]}
    return {"total": total, "orders": orders, "basket": total / orders if orders else 0.0, "monthly_mean": mean(rev),
            "min": min(rev), "min_month": ms[rev.index(min(rev))], "max": max(rev), "max_month": ms[rev.index(max(rev))],
            "std": pstdev(rev) if len(rev) > 1 else 0.0,
            "growth_pct": (rev[-1] - rev[0]) / rev[0] * 100 if rev[0] else None, "first": ms[0], "last": ms[-1],
            "changes": changes}


def ground_truth(rows: list[Row]) -> dict:
    """What a correct report must say: the product that grew the most, and the products that shrank."""
    bp = by_product(rows)
    growth = {p: v["growth_pct"] for p, v in bp.items() if v["growth_pct"] is not None}
    return {"top_growth": max(growth, key=growth.get), "declining": sorted(p for p, g in growth.items() if g < 0)}


# ---- text the tools return: numbers formatted once, so the verifier can trace them ---------------------------------

def eur(x: float) -> str:
    return f"{x:,.0f}".replace(",", " ") + " €"


def pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x:+.1f} %".replace(".", ",")


def text_by_month(rows: list[Row]) -> str:
    return "\n".join(f"{m} : {eur(v['revenue'])}, {v['orders']} commandes, {v['customers']} clients"
                     for m, v in by_month(rows).items())


def text_by_product(rows: list[Row]) -> str:
    return "\n".join(f"{p} : {eur(v['revenue'])}, {v['orders']} commandes, panier moyen {eur(v['basket'])}, "
                     f"évolution {pct(v['growth_pct'])} ({eur(v['first'])} -> {eur(v['last'])})"
                     for p, v in by_product(rows).items())


def text_summary(rows: list[Row]) -> str:
    s = summary(rows)
    lines = [f"Chiffre d’affaires total : {eur(s['total'])}", f"Commandes totales : {s['orders']}",
             f"Panier moyen : {eur(s['basket'])}", f"Moyenne mensuelle : {eur(s['monthly_mean'])}",
             f"Minimum mensuel : {eur(s['min'])} ({s['min_month']})", f"Maximum mensuel : {eur(s['max'])} ({s['max_month']})",
             f"Écart-type des mois : {eur(s['std'])}", f"Évolution {s['first']} à {s['last']} : {pct(s['growth_pct'])}",
             "Variations mensuelles :"]
    lines += [f"{k} : {pct(v)}" for k, v in s["changes"].items()]
    return "\n".join(lines)


def describe(rows: list[Row]) -> str:
    ms = months(rows)
    return (f"{len(rows)} lignes, mois {ms[0]} à {ms[-1]}, produits : {', '.join(products(rows))}. "
            "Colonnes : month, product, revenue, orders, customers.")
