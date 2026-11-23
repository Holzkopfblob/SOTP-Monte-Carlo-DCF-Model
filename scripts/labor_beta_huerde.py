"""Messlatte gleich für alle (rf + ERP) oder Beta-bereinigt (rf + β·ERP)? Labor-Test vom 23.11.2026.

β je Fall = Damodaran-Branchenbeta (Global, unlevered, cash-korrigiert, Mittel der zugeordneten Branchen) relevered mit
D/E des Falls (Hamada, Steuer 25 %), begrenzt auf 0,3–2,5. Vorsprung gleich = r_E − (rf + ERP) (wie im Labor),
Vorsprung β = r_E − (rf + β·ERP). Ergebnisse (5 J., Variante vorsichtig):
  roh   = Überrendite gegen S&P 500 TR (was das Depot gegen den ETF gewinnt)
  alpha = Jensen-Alpha = TSR − (rf + β·(Index − rf))   (Rendite je getragenem Marktrisiko)

Regel, festgelegt vor dem Lauf: Beta-Messlatte nur, wenn auf Lernen UND Prüfen
  (1) Spearman(Vorsprung β, alpha) > Spearman(Vorsprung gleich, alpha) + 0,02, und
  (2) die strittigen Fälle (gleich ≤ 0 < β, also Titel, die die heutige Regel ausschließt) im Mittel ein positives
      Alpha UND keine negative Überrendite unter −2 % p. a. haben.
Sonst bleibt die Messlatte gleich für alle.

Aufruf:  python scripts/labor_beta_huerde.py
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from infrastructure.sec_xbrl import data_dir  # noqa: E402

LERN, PRUEF = range(2014, 2018), range(2018, 2021)
BRANCHEN = {
    "Auto": ["Auto & Truck", "Auto Parts"],
    "Energie": ["Oil/Gas (Integrated)", "Oil/Gas (Production and Exploration)", "Oilfield Svcs/Equip.",
                "Oil/Gas Distribution"],
    "Gesundheit": ["Drugs (Pharmaceutical)", "Drugs (Biotechnology)", "Healthcare Products",
                   "Healthcare Support Services", "Hospitals/Healthcare Facilities"],
    "Halbleiter/Elektronik": ["Semiconductor", "Electronics (General)", "Computers/Peripherals"],
    "Immobilien": ["R.E.I.T.", "Real Estate (Operations & Services)"],
    "Industrie": ["Machinery", "Electrical Equipment", "Aerospace/Defense", "Transportation",
                  "Engineering/Construction"],
    "Konsum": ["Food Processing", "Household Products", "Retail (General)", "Apparel", "Beverage (Soft)"],
    "Konsum/Dienste": ["Business & Consumer Services", "Restaurant/Dining", "Hotel/Gaming", "Entertainment"],
    "Rohstoffe/Chemie": ["Chemical (Diversified)", "Chemical (Specialty)", "Metals & Mining", "Steel",
                         "Paper/Forest Products", "Packaging & Container"],
    "Software/IT": ["Software (System & Application)", "Computer Services", "Software (Internet)"],
    "Sonstige": ["Total Market (without financials)"],
    "Telko": ["Telecom. Services", "Telecom (Wireless)", "Cable TV"],
    "Versorger": ["Utility (General)", "Power", "Utility (Water)"],
}


def branchenbeta() -> dict[str, float]:
    with open(data_dir() / "damodaran_beta_global_2026-01.csv", encoding="utf-8") as f:
        b = {r["branche"]: float(r["beta_u_cash"]) for r in csv.DictReader(f, delimiter=";")}
    return {s: float(np.mean([b[x] for x in xs])) for s, xs in BRANCHEN.items()}


def main() -> None:
    d = pd.read_parquet(data_dir() / "labor_faelle.parquet")
    d = d[(d.am_rand <= 0.05) & d.ueber_vorsichtig.notna()].copy()
    bu = branchenbeta()
    d["beta"] = (d.sektor.map(bu) * (1 + 0.75 * d.d_e.clip(0, 3))).clip(0.3, 2.5)
    erp = d.etf - d.rf
    r_e = d.vorsprung + d.etf
    d["v_gleich"] = d.vorsprung
    d["v_beta"] = r_e - (d.rf + d.beta * erp)
    d["alpha"] = d.tsr_pa_vorsichtig - (d.rf + d.beta * (d.index_pa - d.rf))
    print("β je Sektor (Median):", d.groupby("sektor").beta.median().round(2).to_dict())
    ok = []
    for name, jahre in (("Lernen 2014–17", LERN), ("Prüfen 2018–20", PRUEF)):
        x = d[d.t.isin(jahre)]
        sp = {(v, z): np.mean([spearmanr(g[v], g[z])[0] for _, g in x.groupby("t")])
              for v in ("v_gleich", "v_beta") for z in ("ueber_vorsichtig", "alpha")}
        s = x[(x.v_gleich <= 0) & (x.v_beta > 0)]
        print(f"\n{name}  (n {len(x)})")
        print(f"  Spearman mit Überrendite: gleich {sp['v_gleich', 'ueber_vorsichtig']:.3f}, "
              f"β {sp['v_beta', 'ueber_vorsichtig']:.3f}")
        print(f"  Spearman mit Alpha:       gleich {sp['v_gleich', 'alpha']:.3f}, β {sp['v_beta', 'alpha']:.3f}")
        print(f"  strittige Fälle (heute ausgeschlossen, β-Regel nähme sie): n {len(s)}, "
              f"Überrendite Mittel {s.ueber_vorsichtig.mean():+.2%} / Median {s.ueber_vorsichtig.median():+.2%}, "
              f"Alpha Mittel {s.alpha.mean():+.2%} / Median {s.alpha.median():+.2%}")
        print("    nach Sektor:", s.sektor.value_counts().head(5).to_dict())
        ok.append(sp["v_beta", "alpha"] > sp["v_gleich", "alpha"] + 0.02
                  and s.alpha.mean() > 0 and s.ueber_vorsichtig.mean() > -0.02)
    print("\nRegel:", "Beta-Messlatte übernehmen" if all(ok) else "Messlatte bleibt gleich für alle",
          f"(Lernen {'erfüllt' if ok[0] else 'nicht erfüllt'}, Prüfen {'erfüllt' if ok[1] else 'nicht erfüllt'})")


if __name__ == "__main__":
    main()
