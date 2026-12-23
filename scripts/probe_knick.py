"""Probelauf stückweise Schrumpfung (Spec 2026-12-23-labor-naeher, Abschnitt 13): rebalance für V0 linear, V1, V2 im selben Prozess,
gleiche Kurse, gleiche Simulation. Aufruf: python -X utf8 scripts/probe_knick.py <depot.json> [--n 20000]  (Ausgabe nur Konsole, Depotwerte!)"""
from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd  # noqa: E402

from application.labor import labor_parameter  # noqa: E402
from application.lauf import bund, jgb, treasury  # noqa: E402
from application.portfolio_service import Params, find_valuations, load_depot, rebalance  # noqa: E402
from application.universe_simulation import simulate_universe  # noqa: E402
from infrastructure.market_data import fetch_closes, fetch_damodaran_erp  # noqa: E402

SAETZE = {"knick": {"V0 linear": (None, None), "V1 Standard": (1.076, 0.010), "V2 ohne Abgänge": (0.350, 0.168)},
          # Horizont (Spec labor-naeher Abschnitt 19): k_unten None ⇒ linear; zweiter Wert = Faktor auf das Labor-k aus labor_parameter()
          "horizont": {"V0 linear": (None, 1.0), "H1 k×5/10": (None, 0.5), "H2 untere Grenze": (None, 0.031), "H3 obere Grenze": (None, 0.112)}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("depot")
    ap.add_argument("--n", type=int, default=20_000)
    ap.add_argument("--satz", choices=SAETZE, default="knick")
    a = ap.parse_args()
    depot = load_depot(a.depot)
    pos = depot["positionen"]
    vals = find_valuations(depot["bewertungen_ordner"])
    folder = Path(depot["bewertungen_ordner"])
    files = [folder / p["datei"] if p.get("datei") else Path(vals[p["firma"]][-1]) for p in pos]
    (rf, _), (rf_usd, _), (rf_jpy, _) = bund(), treasury(), jgb()
    cash_zins = float(depot.get("cash_zins_pa", Params.cash_zins))
    erp, _, _ = fetch_damodaran_erp()
    lp = labor_parameter()
    closes = fetch_closes(sorted({p["ticker"] for p in pos}))
    v = simulate_universe([(p["firma"], f, p.get("sektor")) for p, f in zip(pos, files)], n=a.n, seed=0)
    basis = Params(kappa=0.01, horizon_years=10, rf=rf, cash_zins=cash_zins, rf_usd=rf_usd, rf_jpy=rf_jpy, faktor_szenarien=True,
                   erp=erp, **lp)
    res, foot = {}, {}
    for name, (ku, ko) in SAETZE[a.satz].items():
        if a.satz == "horizont":       # H1 skaliert das Labor-k, H2/H3 setzen k absolut (Faktor ≥ 1 gilt nur für V0)
            k_neu = basis.k_vorsprung * ko if ko in (1.0, 0.5) else ko
            p = replace(basis, k_vorsprung=k_neu)
        else:
            p = basis if ku is None else replace(basis, k_unten=ku, k_vorsprung=ko)
        r = rebalance(pos, v, closes, depot["cash_eur"], p, date.today(), depot.get("verlusttopf_eur", 0.0),
                      etf_stueck=depot.get("etf_stueck", 0.0))
        t = r.table.set_index("Firma")
        res[name] = t
        foot[name] = {"Titel > 0,5 %": int((t["Ziel-Gewicht"].iloc[:-1] > 0.005).sum()), "10 J. P5 €": round(r.wealth_ziel["p5"]),
                      "10 J. P50 €": round(r.wealth_ziel["p50"]), "Umschlag €": round(t["Order €"].abs().sum()),
                      "Orders": int((t["Order €"].abs() > 0).sum())}
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    tab = pd.concat({n: t[["Vorsprung p. a.", "Ziel-Gewicht"]] for n, t in res.items()}, axis=1)
    tab.insert(0, "Ist", res["V0 linear"]["Ist-Gewicht"])
    tab = tab.sort_values(("V0 linear", "Ziel-Gewicht"), ascending=False)
    print(tab.map(lambda x: f"{x:6.2%}" if pd.notna(x) else "").to_string())
    print(pd.DataFrame(foot).to_string())
    v1 = list(SAETZE[a.satz])[1]
    d1 = (tab[(v1, "Ziel-Gewicht")] - tab[("V0 linear", "Ziel-Gewicht")])
    print(f"\nGrößte Änderungen {v1} gegen V0 (Gewicht, Prozentpunkte):")
    print((d1.abs().sort_values(ascending=False).head(10).index.to_series().map(lambda f: f"{d1[f] * 100:+.1f}")).to_string())


if __name__ == "__main__":
    main()
