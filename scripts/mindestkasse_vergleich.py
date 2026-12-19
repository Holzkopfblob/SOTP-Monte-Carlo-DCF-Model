"""Vergleich Hebel vorher/nachher je Depot-Titel (Spec 2026-12-19-mindestkasse-brueckenfeld, 4.5). Nur lesen.

„Vorher“ = Mindestkasse als Fremdkapital (debt_like + Median bridge_mk), „nachher“ = wie hold_returns.
Schreibt vergleich.md und vergleich.csv nach ~/Documents/KALIBRIERUNG-2026-12/mindestkasse/ (privat).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from application.portfolio_service import Params, find_valuations, kd_after_tax  # noqa: E402
from application.universe_simulation import simulate_universe  # noqa: E402
from domain.irr import hold_returns  # noqa: E402
from infrastructure import paths  # noqa: E402

ZIEL = Path.home() / "Documents" / "KALIBRIERUNG-2026-12" / "mindestkasse"


def main() -> None:
    depot = json.loads(paths.depot().read_text(encoding="utf-8"))
    vals = find_valuations(paths.bewertungen())
    items = [(p, Path(vals[p["firma"]][-1])) for p in depot["positionen"] if p["firma"] in vals]
    v = simulate_universe([(p["firma"], f, p.get("sektor")) for p, f in items], n=2000, seed=0)
    j = pd.read_csv(paths.depot().parent / "depot_journal.csv", sep=None, engine="python")
    j = j[j.datum == j.datum.max()].set_index("firma")
    p0 = Params()
    rows = []
    for (p, f), x in zip(items, v):
        mk = float(np.median(x["results"].bridge_samples.get("mindestkasse", 0.0)))
        if mk == 0:
            continue
        kurs = x.get("kurs_recherche") or json.loads(f.read_text(encoding="utf-8"))["metadata"].get("kurs")
        rf = {"USD": p0.rf_usd, "JPY": p0.rf_jpy}.get(x["waehrung"], p0.rf)
        kd = kd_after_tax(x.get("kd"), rf, p0.kd_spread)[0]
        h = hold_returns(x["results"], float(kurs), kd, p0.horizon_years)
        e = float(kurs) * float(np.median(x["results"].bridge_samples["aktien"]))
        de0 = h["d_e"] + mk / e
        re0 = max(h["irr"] + de0 * (h["irr"] - kd), -0.99)
        roh = None
        if p["firma"] in j.index:
            z = j.loc[p["firma"]]
            roh = float(z.vorsprung_pa / z.k) if z.k else None
        rows.append({"firma": p["firma"], "mindestkasse_mio": mk, "d_e_vorher": de0, "d_e_nachher": h["d_e"],
                     "r_e_vorher": re0, "r_e_nachher": h["irr_ek"], "delta_r_e": h["irr_ek"] - re0,
                     "vorsprung_roh_journal": roh})
    d = pd.DataFrame(rows).sort_values("delta_r_e", key=abs, ascending=False)
    ZIEL.mkdir(parents=True, exist_ok=True)
    d.to_csv(ZIEL / "vergleich.csv", index=False)
    zeilen = [f"| {r['firma']} | {r['d_e_vorher']:.2f} → {r['d_e_nachher']:.2f} | {r['r_e_vorher']:.1%} → "
              f"{r['r_e_nachher']:.1%} | {r['delta_r_e']:+.1%} |" for r in d.to_dict("records")]
    md = ["# Mindestkasse aus dem Hebel: Vergleich je Depot-Titel", "",
          "Kurs zum Bewertungsstichtag; roher Vorsprung im Journal ist noch der alte (vor dem nächsten Depotlauf).", "",
          "| Titel | D/E | EK-Rendite | Δ |", "|---|---|---|---|", *zeilen]
    (ZIEL / "vergleich.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
