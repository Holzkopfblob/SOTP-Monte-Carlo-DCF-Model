"""Prüfgrenze Außensicht (Nutzerentscheid 10.12.2026): Liegt der Median-Umsatzpfad (5 J.) einer Bewertung über dem
90. Perzentil vergleichbarer Firmen (Branche, Größe, Startwachstum, Startmarge; SEC-Basisraten)? Warnt nur.

Aufruf (aus dem Repo, mit .venv):
  python scripts/wachstum_check.py                      # alle Titel im Depot
  python scripts/wachstum_check.py <Bewertungs-JSON>…   # einzelne Dateien
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402

from application.base_rate_service import H_GROWTH, _outcomes, model_paths  # noqa: E402
from application.portfolio_service import find_valuations, load_depot  # noqa: E402
from application.universe_simulation import LOCKERUNG_ZENTRUM, start_conditions  # noqa: E402
from domain.base_rates import conditional  # noqa: E402
from infrastructure.config_io import build_simulation_config  # noqa: E402
from infrastructure.monte_carlo_engine import MonteCarloEngine  # noqa: E402

DEPOT = Path(r"C:\Users\westphal\Documents\Holzkopf\05_PRIVAT\Finanzen\depot.json")
QUANTIL = 0.90
MIN_N = 50   # kleiner als beim Schock: Größe + Startwachstum sollen zusammen erhalten bleiben (97 Fälle in der Spitze)


def pruefe(path: Path, sektor: str | None = None) -> dict:
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    meta = cfg["metadata"]
    sim = build_simulation_config(cfg)
    bed = start_conditions(sim, sektor or meta.get("sektor"), meta.get("report_currency", "EUR"))
    ref, used = conditional(_outcomes(H_GROWTH), "cagr", min_n=MIN_N, lockerung=LOCKERUNG_ZENTRUM, **bed)
    sim.n_simulations = 2000
    modell = float(np.median(model_paths(MonteCarloEngine(sim, diagnostics=False).run())[0]))
    x = np.asarray(ref, float)
    return {"firma": meta["company"], "modell": modell, "grenze": float(np.quantile(x, QUANTIL)),
            "anteil": float(np.mean(x >= modell)), "n": len(x), "bedingungen": used}


def main(argv: list[str]) -> int:
    if argv:
        items = [(Path(a), None) for a in argv]
    else:
        depot = load_depot(str(DEPOT))
        vals = find_valuations(depot["bewertungen_ordner"])
        folder = Path(depot["bewertungen_ordner"])
        items = [(folder / p["datei"] if p.get("datei") else Path(vals[p["firma"]][-1]), p.get("sektor"))
                 for p in depot["positionen"]]
    rows = [pruefe(f, s) for f, s in items]
    ueber = sorted((r for r in rows if r["modell"] > r["grenze"]), key=lambda r: r["anteil"])
    print(f"Wachstums-Check: {len(ueber)} von {len(rows)} über dem {QUANTIL:.0%}-Perzentil der Vergleichsgruppe")
    for r in ueber:
        print(f"  ⚠ {r['firma'][:42]:42} Modell {r['modell']:6.1%} p. a. | Grenze {r['grenze']:6.1%} | "
              f"nur {r['anteil']:5.1%} schafften das (n={r['n']}, {','.join(r['bedingungen'])})")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
