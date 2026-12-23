"""Depot-Optimierung ohne UI (wie die Portfolio-Seite im Faktor-Modus, 10 J. auf IRR-Basis).

Aufruf (aus dem Repo, mit .venv):
  python scripts/depot_run.py <depot.json> [--kappa 0,0.005,0.01] [--detail 0.01] [--n 20000] [--min-order 100]
                              [--gebuehr 1] [--band 0.05] [--trigger trigger.csv] [--journal]
Mehrere κ ⇒ Vergleichstabelle der Ziel-Gewichte; --detail κ ⇒ Orders und Sparpläne für dieses κ.
--journal ⇒ Detail-Lauf ins Entscheidungsjournal neben der Depot-Datei (ersetzt einen Lauf vom selben Tag).
--trigger ⇒ Kauf-/Verkaufslimits (κ aus --detail, sonst das letzte κ) als Semikolon-CSV für Kursalarme.
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd  # noqa: E402

from application.portfolio_service import (  # noqa: E402
    Params, find_valuations, journal_append, journal_path, kurs_trigger, load_depot, rebalance,
)
from application.universe_simulation import simulate_universe  # noqa: E402
from application.labor import labor_parameter  # noqa: E402
from application.lauf import bund, jgb, treasury  # noqa: E402
from infrastructure.market_data import fetch_closes, fetch_damodaran_erp  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("depot")
    ap.add_argument("--kappa", default="0,0.005,0.01,0.02,0.05")
    ap.add_argument("--detail", type=float)
    ap.add_argument("--n", type=int, default=20_000)
    ap.add_argument("--min-order", type=float, default=Params.min_order_eur)
    ap.add_argument("--erp", type=float, default=None, help="Standard: Damodaran live (monatlich)")
    ap.add_argument("--gebuehr", type=float, default=Params.gebuehr_eur, help="Ordergebühr je Order (EUR)")
    ap.add_argument("--band", type=float, default=Params.band_abbau, help="Toleranzband Regel a)")
    ap.add_argument("--trigger", help="CSV-Datei für Kauf-/Verkaufslimits")
    ap.add_argument("--journal", action="store_true", help="Detail-Lauf (--detail) ins Entscheidungsjournal schreiben")
    a = ap.parse_args()

    depot = load_depot(a.depot)
    pos = depot["positionen"]
    vals = find_valuations(depot["bewertungen_ordner"])
    folder = Path(depot["bewertungen_ordner"])
    files = [folder / p["datei"] if p.get("datei") else Path(vals[p["firma"]][-1]) for p in pos]
    (rf, s_eur), (rf_usd, s_usd), (rf_jpy, s_jpy) = bund(), treasury(), jgb()   # 10 J.; ohne Abruf: letzter Wert wie App
    cash_zins = float(depot.get("cash_zins_pa", Params.cash_zins))             # TR-Satz für Cash
    erp, erp_day, frisch = fetch_damodaran_erp()
    erp = a.erp if a.erp is not None else erp
    lp = labor_parameter()
    print(f"ERP {erp:.2%} (Damodaran {erp_day}{'' if frisch else ', gespeichert'}); Labor-Parameter: {lp or 'Standard'}")
    closes = fetch_closes(sorted({p["ticker"] for p in pos}))
    v = simulate_universe([(p["firma"], f, p.get("sektor")) for p, f in zip(pos, files)], n=a.n, seed=0)
    print(f"rf 10 J. EUR {rf:.4f} ({s_eur}), USD {rf_usd:.4f} ({s_usd}), JPY {rf_jpy:.4f} ({s_jpy}), Cash {cash_zins:.4f}; {len(pos)} Titel; Bewertungen: "
          + ", ".join(f"{p['ticker']}={f.stem.split('_')[1]}" for p, f in zip(pos, files)))

    def params(k):
        return Params(kappa=k, horizon_years=10, rf=rf, cash_zins=cash_zins, rf_usd=rf_usd, rf_jpy=rf_jpy,
                      faktor_szenarien=True,
                      min_order_eur=a.min_order, erp=erp, gebuehr_eur=a.gebuehr, band_abbau=a.band, **lp)

    def run(k):
        p = params(k)
        return rebalance(pos, v, closes, depot["cash_eur"], p, date.today(), depot.get("verlusttopf_eur", 0.0),
                         etf_stueck=depot.get("etf_stueck", 0.0))

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    ks = [float(x) for x in a.kappa.split(",") if x]
    cols, foot = {}, {}
    for k in ks:
        r = run(k)
        t = r.table.set_index("Firma")
        cols[f"κ={k:g}"] = t["Ziel-Gewicht"]
        foot[f"κ={k:g}"] = {"Titel > 0,5 %": int((t["Ziel-Gewicht"].iloc[:-1] > 0.005).sum()),
                            "10 J. P5 €": r.wealth_ziel["p5"], "10 J. P50 €": r.wealth_ziel["p50"],
                            "Sparpläne": int((t["Umsetzung"] == "Sparplan").sum())}
        base = t
    tab = pd.DataFrame(cols)
    tab.insert(0, "Vorsprung p. a.", base["Vorsprung p. a."])
    tab.insert(0, "Ist", base["Ist-Gewicht"])
    print("\n=== Ziel-Gewichte je κ ===")
    print(tab.map(lambda x: f"{x:6.1%}" if pd.notna(x) else "").to_string())
    print(pd.DataFrame(foot).round(0).to_string())

    if a.detail is not None:
        r = run(a.detail)
        t = r.table
        print(f"\n=== Detail κ = {a.detail:g} ===")
        print(t[["Firma", "Upside P50", "Rendite p. a.", "Beta", "Beta-Gewicht Regression", "Hürde p. a.", "Vorsprung p. a.", "Restrisiko p. a.", "Ist-Gewicht", "Ziel-Gewicht", "Order €", "Umsetzung",
                 "Sparplan €/Monat"]].round(4).to_string(index=False))
        for w in r.warnings:
            print("  ⚠", w)
        if r.stress is not None:
            print("\n=== Stress (Median-Endvermögen 10 J.) ===")
            print(r.stress.round(0).to_string(index=False))
        if a.journal:
            jp = journal_path(a.depot)
            print(f"\nJournal: {journal_append(jp, pos, r, params(a.detail))} Zeilen → {jp}")

    if a.trigger:
        k = a.detail if a.detail is not None else ks[-1]
        r = run(k)
        t0 = time.perf_counter()
        trig = kurs_trigger(pos, v, r.table, params(k))
        trig.to_csv(a.trigger, sep=";", index=False, decimal=",", encoding="utf-8")
        print(f"\n=== Kurs-Trigger κ = {k:g} ({time.perf_counter() - t0:.1f} s) → {a.trigger} ===")
        print(trig[["Firma", "Währung", "Kurs", "Kauflimit", "Abstand Kauf", "Verkaufslimit", "Abstand Verkauf",
                    "Gebühr im Limit"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
