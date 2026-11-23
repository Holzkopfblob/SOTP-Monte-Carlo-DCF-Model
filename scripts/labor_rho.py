"""Baustein 7, Phase A: ρ_world aus den Labor-Fällen messen (Plan Hyperparameter-Erweiterung).

ρ koppelt in mix_worlds die Gruppen: irrt das Modell in einem Jahr in allen Sektoren zugleich? Gemessen als Anteil der
Varianz eines Sektor-Jahr-Fehlers, der auf den Jahrgang entfällt (Zwei-Wege-Zerlegung Sektor + Jahrgang, Stichproben-
rauschen der Zellen herausgerechnet). Zwei Fehlermaße je Zelle (Sektor g, Jahrgang t, n ≥ N_MIN):
  zahlt  = Überrendite oberer minus unterer Hälfte nach Vorsprung (zahlt sich der Vorsprung aus? = Modell- vs. Markt-Welt)
  niveau = mittlerer Fehler Überrendite − k · Vorsprung (enthält Jahreseffekte Index vs. breiter Markt ⇒ eher Obergrenze)
Band: Bootstrap über Jahrgänge (Jahrgänge ziehen, nicht Fälle).

Aufruf:  python scripts/labor_rho.py [N_MIN]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from infrastructure.sec_xbrl import data_dir  # noqa: E402

N_MIN = int(sys.argv[1]) if len(sys.argv) > 1 else 30
B = 2000


def zellen(d: pd.DataFrame, k: float) -> pd.DataFrame:
    u = d.ueber_vorsichtig.clip(*d.ueber_vorsichtig.quantile([.01, .99]))
    d = d.assign(u=u, e=u - k * d.vorsprung.clip(*d.vorsprung.quantile([.01, .99])))
    rows = []
    for (g, t), x in d.groupby(["sektor", "t"]):
        if len(x) < N_MIN:
            continue
        oben = x.vorsprung > x.vorsprung.median()
        a, b = x.u[oben], x.u[~oben]
        rows.append({"g": g, "t": t, "n": len(x),
                     "zahlt": a.mean() - b.mean(), "zahlt_se2": a.var() / len(a) + b.var() / len(b),
                     "niveau": x.e.mean(), "niveau_se2": x.e.var() / len(x)})
    return pd.DataFrame(rows)


def rho(c: pd.DataFrame, m: str) -> float:
    """Zwei-Wege-Zerlegung x = a_g + b_t + ε; ρ = σ²_Jahr / (σ²_Jahr + σ²_Sektor×Jahr), Zellrauschen abgezogen."""
    G = pd.get_dummies(c.g, drop_first=True, dtype=float)
    T = pd.get_dummies(c.t, dtype=float)
    X = np.column_stack([T.to_numpy(), G.to_numpy()])
    y = c[m].to_numpy()
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ beta
    dof = len(y) - np.linalg.matrix_rank(X)
    s2_e = max(res @ res / dof - c[f"{m}_se2"].mean(), 1e-8)     # echte Sektor×Jahr-Streuung ohne Zellrauschen
    b_t = beta[:T.shape[1]]
    n_t = T.sum().to_numpy()
    s2_t = max(np.var(b_t, ddof=1) - np.mean((res @ res / dof) / n_t), 0.0)
    return s2_t / (s2_t + s2_e)


def main() -> None:
    k = json.loads((data_dir() / "labor_parameter.json").read_text(encoding="utf-8"))["k_vorsprung"]
    d = pd.read_parquet(data_dir() / "labor_faelle.parquet")
    d = d[(d.am_rand <= 0.05) & d.ueber_vorsichtig.notna()]
    c = zellen(d, k)
    jahre = sorted(c.t.unique())
    print(f"Zellen {len(c)} (n ≥ {N_MIN}), Sektoren {c.g.nunique()}, Jahrgänge {jahre}, k {k}")
    print("\nZahlt sich der Vorsprung aus? Überrendite obere − untere Hälfte, je Sektor × Jahrgang:")
    print(c.pivot(index="g", columns="t", values="zahlt").round(3).to_string())
    print("Jahresmittel:", {int(t): f"{v:+.1%}" for t, v in c.groupby("t").zahlt.mean().items()})
    rng = np.random.default_rng(7)
    for m in ("zahlt", "niveau"):
        r0 = rho(c, m)
        boot = []
        for _ in range(B):
            z = rng.choice(jahre, len(jahre), replace=True)
            cb = pd.concat([c[c.t == t].assign(t=i) for i, t in enumerate(z)], ignore_index=True)
            boot.append(rho(cb, m))
        lo, hi = np.percentile(boot, [5, 95])
        loo = [rho(c[c.t != t], m) for t in jahre]
        print(f"\nρ ({m}): {r0:.2f}, 90-%-Band [{lo:.2f}; {hi:.2f}] (Breite {hi - lo:.2f}), "
              f"ohne je einen Jahrgang {min(loo):.2f}–{max(loo):.2f}")
        urteil = ("nicht aussagekräftig (Band > 0,6) ⇒ 0,4 bleibt" if hi - lo > 0.6 else
                  "Band schließt 0,4 ein ⇒ 0,4 bleibt" if lo <= 0.4 <= hi else f"Band schließt 0,4 aus ⇒ {r0:.2f}")
        print(f"  Regel Plan Phase A: {urteil}")


if __name__ == "__main__":
    main()
