"""Labor v2: Fälle je Variante parallel bewerten ⇒ <SOTP_DATA>/labor_v2_bewertungen.parquet (v1-Dateien bleiben unberührt).

Aufruf:  python -X utf8 scripts/labor_v2_run.py [--jahre 2014-2020] [--varianten v1,voll,…] [--limit N]     (setzt fort: fertige Variante × Jahr wird übersprungen)
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from application.labor import basisraten, faelle  # noqa: E402
from application.labor_v2 import VARIANTEN, bewerte_v2, ergaenze, zusatz_panel  # noqa: E402
from application.research_kit import parallel  # noqa: E402
from infrastructure.sec_xbrl import build_lab_panel, data_dir  # noqa: E402

DATEI, TEILE = "labor_v2_bewertungen.parquet", 10


@lru_cache(1)
def basis() -> tuple:
    d = data_dir()
    sic = pd.read_parquet(d / "sic.parquet").set_index("cik").sic
    panel = pd.read_parquet(d / "panel.parquet")
    return panel.assign(sic=panel.cik.map(sic)), build_lab_panel(), pd.read_parquet(d / "labor_v2_zusatz.parquet"), pd.read_csv(d / "labor_betas.csv", sep=";")


@lru_cache(2)
def jahrgang(t: int) -> tuple:
    panel, lab, zus, betas = basis()
    return ergaenze(faelle(panel, lab, t), panel, lab, zus, betas, t), basisraten(panel, t)


def rechne(auftrag: tuple) -> pd.DataFrame:
    variante, t, teil, limit, rf = auftrag
    f, ob = jahrgang(t)
    f = f.head(limit) if limit else f
    zeilen = []
    for _, fall in f.iloc[teil::TEILE].iterrows():
        try:
            zeilen.append({**bewerte_v2(fall, ob, t, rf, variante), "variante": variante})
        except Exception as e:                      # ein kaputter Fall stoppt nicht den Lauf
            zeilen.append({"cik": int(fall.cik), "t": t, "name": fall["name"], "variante": variante, "fehler": str(e)[:200]})
    return pd.DataFrame(zeilen)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jahre", default="2014-2020")
    ap.add_argument("--varianten", default=",".join(VARIANTEN))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--datei", default=DATEI)
    a = ap.parse_args()
    y0, y1 = map(int, a.jahre.split("-"))
    d, aus = data_dir(), data_dir() / a.datei
    if not (d / "labor_v2_zusatz.parquet").exists():
        zusatz_panel().to_parquet(d / "labor_v2_zusatz.parquet")
    alt = pd.concat([pd.read_parquet(d / n) for n in ("labor_bewertungen.parquet", "labor_bewertungen_ext.parquet")])
    rf = alt.groupby("t").rf.first()                # derselbe Zins je Stichtag wie in v1
    fertig = pd.read_parquet(aus) if aus.exists() else pd.DataFrame(columns=["variante", "t"])
    have = set(zip(fertig.variante, fertig.t))
    offen = [(v, t) for v in a.varianten.split(",") for t in range(y0, y1 + 1) if (v, t) not in have]
    t0, teile = time.time(), {}
    for (v, t, *_), r in parallel(rechne, [(v, t, i, a.limit, float(rf[t])) for v, t in offen for i in range(TEILE)]):
        if isinstance(r, Exception):
            raise r
        teile.setdefault((v, t), []).append(r)
        if len(teile[v, t]) == TEILE:               # nur vollständige Variante × Jahr sichern
            fertig = pd.concat([fertig, *teile[v, t]], ignore_index=True) if len(fertig) else pd.concat(teile[v, t], ignore_index=True)
            fertig.to_parquet(aus)
            print(f"{v} {t}: {sum(map(len, teile[v, t]))} Fälle ({time.time() - t0:.0f} s)", flush=True)
    n = fertig.fehler.notna().sum() if "fehler" in fertig else 0
    print(f"fertig: {len(fertig)} Zeilen, {n} Fehler, Mittel c {np.nanmean(fertig.c.astype(float)):.2f} -> {aus}")


if __name__ == "__main__":
    main()
