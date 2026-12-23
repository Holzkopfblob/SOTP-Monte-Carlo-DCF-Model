"""Stufe H der Spec 2026-12-23-labor-naeher-design (Abschnitt 17): k je Horizont h = 1–5, Hypothese k × h flach.

Fälle: Hauptdatei (Stichtage 2014–2020) und labor_bewertungen_ext.parquet (2021–2024), nur mit t + h ≤ 2025 (letztes vollständiges Float-Jahr).
Zwei Stichproben: „alle“ (je Horizont alle Stichtage, die ihn tragen) und „gemeinsam“ (Stichtage 2014–2020, die für alle h = 1–5 tragen).
Aufruf:  python -X utf8 scripts/labor_horizont.py     (Bericht nach <SOTP_DATA>/labor_horizont_2026-12-23.md)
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
from labor_auswertung import faelle_mit_ergebnis  # noqa: E402

BIS, N_BOOT, SEED = 2025, 1000, 20261225
DATEIEN = ("labor_bewertungen.parquet", "labor_bewertungen_ext.parquet")


def k_boot(d: pd.DataFrame, rng, lo, hi):
    d = d.reset_index(drop=True)
    x, y = d.vorsprung.clip(lo, hi).to_numpy(), d.ueber_vorsichtig.to_numpy()
    gi = list(d.groupby(d.cik.to_numpy()).indices.values())
    a, k = lad(x, y)
    ks = []
    for _ in range(N_BOOT):
        i = np.concatenate([gi[j] for j in rng.integers(0, len(gi), len(gi))])
        ks.append(lad(x[i], y[i])[1])
    return a, k, np.percentile(ks, [5, 95])


def main() -> None:
    rng = np.random.default_rng(SEED)
    ds = {h: faelle_mit_ergebnis(h, DATEIEN, BIS) for h in range(1, 6)}
    allv = pd.concat([d.vorsprung for d in ds.values()])
    lo, hi = allv.quantile([.01, .99])
    md = ["# Labor Horizont (Stufe H)\n", f"Vorsprung begrenzt auf {lo:+.3f} … {hi:+.3f} (1.–99. Perzentil über alle Horizonte), 1.000 Ziehungen nach Firma, Regel t + h ≤ {BIS}.\n"]
    gem = set.intersection(*(set(zip(d[d.t <= 2020].cik, d[d.t <= 2020].t)) for d in ds.values()))
    for titel, filt in (("alle Stichtage, die den Horizont tragen", lambda d: d),
                        (f"gemeinsame Fälle (Stichtage 2014–2020, {len(gem)} Fälle, alle h)", lambda d: d[[(c, t) in gem for c, t in zip(d.cik, d.t)]])):
        md += [f"## {titel}\n", "| Horizont | Stichtage | Fälle | k | 90 %-Intervall | k × h | Intervall k × h | a |", "|---|---|---|---|---|---|---|---|"]
        for h, d in ds.items():
            s = filt(d)
            a, k, (l, u) = k_boot(s, rng, lo, hi)
            md.append(f"| {h} J. | {s.t.min()}–{s.t.max()} | {len(s)} | {k:.3f} | {l:.3f} bis {u:.3f} | {k * h:.2f} | {l * h:.2f} bis {u * h:.2f} | {a:+.3f} |")
            print(titel[:12], h, len(s), round(k, 3), flush=True)
        md.append("")
    p = data_dir() / "labor_horizont_2026-12-23.md"
    p.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("->", p)


if __name__ == "__main__":
    main()
