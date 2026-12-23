"""Stufe A2 der Spec 2026-12-23-labor-naeher-design (Abschnitt 11): Knick-Regression, k je Horizont, Achsenabschnitt.

Aufruf:  python -X utf8 scripts/labor_schnitte2.py     (Bericht nach <SOTP_DATA>/labor_schnitte2_2026-12-23.md)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from application.labor import lad  # noqa: E402
from infrastructure.sec_xbrl import data_dir  # noqa: E402
from labor_auswertung import LERN, PRUEF  # noqa: E402
from labor_schnitte import GROSS, basis  # noqa: E402

N_BOOT, SEED = 1000, 20261224


def boot(d: pd.DataFrame, fit, rng) -> tuple[np.ndarray, np.ndarray]:
    """Punktschätzung und Bootstrap-Ziehungen (nach cik) der Koeffizienten von fit(d) → Vektor."""
    d = d.reset_index(drop=True)
    gi = list(d.groupby(d.cik.to_numpy()).indices.values())
    b0 = np.asarray(fit(d))
    bs = [np.asarray(fit(d.iloc[np.concatenate([gi[i] for i in rng.integers(0, len(gi), len(gi))])])) for _ in range(N_BOOT)]
    return b0, np.array(bs)


def ci(a: np.ndarray) -> tuple[float, float]:
    lo, hi = np.percentile(a, [5, 95])
    return float(lo), float(hi)


def lin(d):                       # [a, k]
    return lad(d.x.to_numpy(), d.ueber_vorsichtig.to_numpy())


def knick(m0):
    def fit(d):                   # [a, k_u, k_o]
        x = d.x.to_numpy()
        X = np.column_stack([np.minimum(x - m0, 0), np.maximum(x - m0, 0)])
        return lad(X, d.ueber_vorsichtig.to_numpy())
    return fit


def main() -> None:
    md = ["# Labor-Schnitte A2\n"]
    rng = np.random.default_rng(SEED)
    # Frage 1: Knick, h = 5
    d5, _ = basis(5)
    m0 = float(d5.vorsprung.median())
    md += [f"## Frage 1: Knick-Regression (h = 5, Knick bei Vorsprung m₀ = {m0:+.4f})\n",
           "| Stichprobe | Fälle | a | k_u (unter m₀) | k_o (über m₀) | k_u − k_o | konkav (Intervall ohne 0)? |", "|---|---|---|---|---|---|---|"]
    konkav = {}
    for name, sub in (("Gesamt", d5), ("Lernjahre 2014–2017", d5[d5.t.isin(LERN)]), ("Prüfjahre 2018–2020", d5[d5.t.isin(PRUEF)])):
        b0, bs = boot(sub, knick(m0), rng)
        dif = bs[:, 1] - bs[:, 2]
        lo, hi = ci(dif)
        konkav[name] = lo > 0
        md.append(f"| {name} | {len(sub)} | {b0[0]:+.3f} | {b0[1]:.3f} ({ci(bs[:, 1])[0]:.3f} bis {ci(bs[:, 1])[1]:.3f}) | "
                  f"{b0[2]:.3f} ({ci(bs[:, 2])[0]:.3f} bis {ci(bs[:, 2])[1]:.3f}) | {b0[1] - b0[2]:+.3f} ({lo:+.3f} bis {hi:+.3f}) | {'ja' if lo > 0 else 'nein'} |")
        print("F1", name, b0, flush=True)
    md.append(f"\nKonkav bestätigt (alle drei Zeilen): **{'ja' if all(konkav.values()) else 'nein'}**\n")
    # Frage 2: Horizont auf identischen Fällen
    ds = {h: basis(h)[0] for h in (1, 2, 3, 4, 5)}
    keys = set.intersection(*(set(zip(x.cik, x.t)) for x in ds.values()))
    md += [f"## Frage 2: k je Horizont auf identischen Fällen ({len(keys)} Fälle)\n", "| Horizont | k | 90 %-Intervall | a |", "|---|---|---|---|"]
    for h, d in ds.items():
        sub = d[[(c, t) in keys for c, t in zip(d.cik, d.t)]]
        b0, bs = boot(sub, lin, rng)
        lo, hi = ci(bs[:, 1])
        md.append(f"| {h} J. | {b0[1]:.3f} | {lo:.3f} bis {hi:.3f} | {b0[0]:+.3f} |")
        print("F2", h, b0, flush=True)
    # Frage 3: Achsenabschnitt
    md += ["\n## Frage 3: Achsenabschnitt a (Median-Überrendite gegen S&P 500 bei Vorsprung 0, p. a.)\n", "| Horizont | Stichprobe | Fälle | a | 90 %-Intervall |", "|---|---|---|---|---|"]
    for h in (3, 5):
        d = ds[h]
        for name, sub in (("Gesamt", d), ("Float ≥ 10 Mrd. $", d[d.public_float >= GROSS])):
            b0, bs = boot(sub, lin, rng)
            lo, hi = ci(bs[:, 0])
            md.append(f"| {h} J. | {name} | {len(sub)} | {b0[0]:+.3f} | {lo:+.3f} bis {hi:+.3f} |")
            print("F3", h, name, b0, flush=True)
    p = data_dir() / "labor_schnitte2_2026-12-23.md"
    p.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("->", p)


if __name__ == "__main__":
    main()
