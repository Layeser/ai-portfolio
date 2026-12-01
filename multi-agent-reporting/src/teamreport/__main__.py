"""python -m teamreport data/ventes.csv  -> prints the verified report and the trace summary."""

import sys

from teamreport import data as D
from teamreport import graph as G

rows = D.load_csv(sys.argv[1] if len(sys.argv) > 1 else "data/ventes.csv")
state = G.run("Produis le rapport d’activité à partir des ventes de l’entreprise.", rows)
print(state["report"])
print("\n--- trace ---")
for e in state["trace"]:
    extra = e.get("decision") or e.get("tools_called") or ("ok" if e.get("ok") else e.get("untraced", ""))
    print(f"{e['node']:<11} {e['ms'] / 1000:5.1f} s  {extra}")
