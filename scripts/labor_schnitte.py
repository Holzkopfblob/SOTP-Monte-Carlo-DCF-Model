"""Stufe A der Spec 2026-12-23-labor-naeher-design: k je Teilstichprobe des Rückblick-Labors (Median-Regression, Bootstrap nach cik).

Aufruf:  python -X utf8 scripts/labor_schnitte.py     (Bericht nach <SOTP_DATA>/labor_schnitte_2026-12-23.md)
Schnitte stehen in der Spec und werden hier nicht verändert: Größe (Float ≥ 10 Mrd. $), Vorsprungs-Quartile, Zeit (Lern/Prüf), Sektorgruppe (≥ 150 Fälle).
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
from labor_auswertung import LERN, PRUEF, faelle_mit_ergebnis  # noqa: E402

N_BOOT, GROSS, MIN_GRUPPE, SEED = 2000, 10e9, 150, 20261223


def basis(h: int) -> tuple[pd.DataFrame, tuple[float, float]]:
    """Fälle wie `labor.kalibriere`: Rand-Anteil ≤ 5 %, Ergebnis vorhanden; Grenzen für den Vorsprung aus der Gesamtstichprobe."""
    d = faelle_mit_ergebnis(h)
    d = d[(d.am_rand <= 0.05) & d.tsr_pa_vorsichtig.notna() & d.ueber_vorsichtig.notna()].copy()
    lo, hi = d.vorsprung.quantile([.01, .99])
    d["x"] = d.vorsprung.clip(lo, hi)
    return d, (float(lo), float(hi))


def k_boot(d: pd.DataFrame, rng) -> tuple[float, float, float, int, int]:
    """k (Median-Regression) mit 90-%-Intervall, Bootstrap über Firmen (cik); Rückgabe k, lo, hi, Fälle, Firmen."""
    x, y = d.x.to_numpy(), d.ueber_vorsichtig.to_numpy()
    k0 = float(lad(x, y)[1])
    gruppen = list(d.reset_index(drop=True).groupby(d.cik.to_numpy()).indices.values())
    ks = []
    for _ in range(N_BOOT):
        idx = np.concatenate([gruppen[i] for i in rng.integers(0, len(gruppen), len(gruppen))])
        ks.append(lad(x[idx], y[idx])[1])
    lo, hi = np.percentile(ks, [5, 95])
    return k0, float(lo), float(hi), len(d), len(gruppen)


def schnitte(d: pd.DataFrame) -> list[tuple[str, str, pd.DataFrame]]:
    out = [("Gesamt", "alle Fälle", d)]
    out += [("Größe", "Float ≥ 10 Mrd. $", d[d.public_float >= GROSS]), ("Größe", "Float < 10 Mrd. $", d[d.public_float < GROSS])]
    q = d.vorsprung.quantile([.25, .5, .75]).to_numpy()
    kl = pd.cut(d.vorsprung, [-np.inf, *q, np.inf], labels=["Q1 (kleinster Vorsprung)", "Q2", "Q3", "Q4 (größter Vorsprung)"])
    out += [("Vorsprung", f"{k}", d[kl == k]) for k in kl.cat.categories]
    out += [("Zeit", "Lernjahre 2014–2017", d[d.t.isin(LERN)]), ("Zeit", "Prüfjahre 2018–2020", d[d.t.isin(PRUEF)])]
    n = d.groupby("sektor").size()
    gross = set(n[n >= MIN_GRUPPE].index)
    out += [("Sektor", s, d[d.sektor == s]) for s in sorted(gross)]
    rest = d[~d.sektor.isin(gross)]
    if len(rest):
        out.append(("Sektor", f"übrige ({rest.sektor.nunique()} Sektoren)", rest))
    return out


def main() -> None:
    zeilen, md = [], []
    for h in (5, 3):
        d, (lo, hi) = basis(h)
        rng = np.random.default_rng(SEED + h)
        kg = None
        md.append(f"\n## Horizont {h} Jahre (Vorsprung begrenzt auf {lo:+.3f} bis {hi:+.3f}; {len(d)} Fälle, {d.cik.nunique()} Firmen)\n")
        md.append("| Schnitt | Gruppe | Fälle | Firmen | k | 90 %-Intervall | Gesamt-k im Intervall? |\n|---|---|---|---|---|---|---|")
        for kat, name, sub in schnitte(d):
            if len(sub) < 30:
                md.append(f"| {kat} | {name} | {len(sub)} | – | zu wenig Fälle | | |")
                continue
            k, a, b, n, nf = k_boot(sub, rng)
            kg = k if kat == "Gesamt" else kg
            drin = "–" if kat == "Gesamt" else ("ja" if a <= kg <= b else "**nein**")
            md.append(f"| {kat} | {name} | {n} | {nf} | {k:.3f} | {a:.3f} bis {b:.3f} | {drin} |")
            print(h, kat, name, n, f"{k:.3f} [{a:.3f}; {b:.3f}]", drin, flush=True)
    p = data_dir() / "labor_schnitte_2026-12-23.md"
    p.write_text("# Labor-Schnitte (Stufe A)\n" + "\n".join(md) + "\n", encoding="utf-8")
    print("->", p)


if __name__ == "__main__":
    main()
