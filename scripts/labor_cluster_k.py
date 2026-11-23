"""Baustein 7, Phase C1: k getrennt für Niedrig-Beta-Sektoren (Versorger, Telko, Immobilien) und den Rest.

Der Vorsprung im Labor hängt nicht vom WACC ab (IRR aus Cashflows und Preis; geprüft 23.11.2026: WACC 5 % statt 8 %
⇒ Δ Vorsprung 0), deshalb braucht der Test keine Labor-Variante mit Branchen-WACC (C0 entfällt).
k = Steigung der Median-Regression Überrendite (5 J.) auf Vorsprung wie kalibriere(); 90-%-Band per Bootstrap über
Firmen. Regel: eigenes k nur, wenn sich die Bänder auf Lernen UND Prüfen nicht überlappen.

Aufruf:  python scripts/labor_cluster_k.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from application.labor import lad  # noqa: E402
from infrastructure.sec_xbrl import data_dir  # noqa: E402

NIEDRIG_BETA = {"Versorger", "Telko", "Immobilien"}
LERN, PRUEF = range(2014, 2018), range(2018, 2021)
B = 1000


def k(x: pd.DataFrame) -> float:
    v = x.vorsprung.clip(*x.vorsprung.quantile([.01, .99]))
    return float(lad(v.to_numpy(), x.ueber_vorsichtig.to_numpy(), it=50)[1])


def band(x: pd.DataFrame, rng) -> tuple[float, float, float]:
    g = x.groupby("cik").indices
    ciks = np.array(list(g))
    boot = [k(x.iloc[np.concatenate([g[c] for c in rng.choice(ciks, len(ciks))])]) for _ in range(B)]
    return k(x), *np.percentile(boot, [5, 95])


def main() -> None:
    d = pd.read_parquet(data_dir() / "labor_faelle.parquet")
    d = d[(d.am_rand <= 0.05) & d.ueber_vorsichtig.notna()]
    d = d.assign(cluster=np.where(d.sektor.isin(NIEDRIG_BETA), "Niedrig-Beta", "Rest"))
    rng = np.random.default_rng(5)
    getrennt = []
    for name, jahre in (("Lernen 2014–17", LERN), ("Prüfen 2018–20", PRUEF)):
        print(f"\n{name}")
        b = {}
        for c, x in d[d.t.isin(jahre)].groupby("cluster"):
            b[c] = band(x, rng)
            print(f"  {c:13s} n {len(x):5d}  k {b[c][0]:.3f}  90 % [{b[c][1]:.3f}; {b[c][2]:.3f}]")
        lo, hi = sorted(b.values())
        getrennt.append(lo[2] < hi[1])
    print("\nje Sektor, alle Jahre (nur Beschreibung):")
    for s, x in d.groupby("sektor"):
        print(f"  {s:22s} n {len(x):5d}  k {k(x):+.3f}")
    print("\nRegel:", "eigenes k je Cluster" if all(getrennt) else "ein k für alle (Bänder überlappen)")


if __name__ == "__main__":
    main()
