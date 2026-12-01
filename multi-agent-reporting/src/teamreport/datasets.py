"""Synthetic companies with a known answer, to evaluate the reports.

Each company sells 3 to 5 products for 6 to 12 months. One product is given a strong trend upwards, one a decline,
the others drift; noise is added. The correct answer (which product grew most, which ones shrank) is then computed from
the generated numbers by `data.ground_truth`, never assumed from the recipe.
"""

from __future__ import annotations

import random

from teamreport.data import Row

PRODUCTS = ["Formation", "Conseil", "Licence", "Support", "Audit", "Hébergement", "Maintenance", "Données"]


def company(seed: int) -> list[Row]:
    rng = random.Random(seed)
    n_months = rng.randint(6, 12)
    names = rng.sample(PRODUCTS, rng.randint(3, 5))
    months = [f"2026-{m:02d}" for m in range(1, n_months + 1)] if n_months <= 12 else []
    trend = {p: rng.uniform(-0.01, 0.03) for p in names}
    trend[names[0]] = rng.uniform(0.08, 0.15)  # the growth driver
    trend[names[1]] = rng.uniform(-0.08, -0.04)  # the declining product
    base = {p: rng.randint(8, 40) * 1000 for p in names}
    basket = {p: rng.choice([150, 300, 450, 900, 2500]) for p in names}
    rows = []
    for i, m in enumerate(months):
        for p in names:
            revenue = round(base[p] * (1 + trend[p]) ** i * rng.uniform(0.93, 1.07), -2)
            orders = max(1, round(revenue / basket[p] * rng.uniform(0.9, 1.1)))
            rows.append(Row(m, p, revenue, orders, max(1, round(orders * rng.uniform(0.7, 0.95)))))
    return rows


def suite(n: int = 8, start: int = 1) -> dict[str, list[Row]]:
    return {f"company-{s:02d}": company(s) for s in range(start, start + n)}
