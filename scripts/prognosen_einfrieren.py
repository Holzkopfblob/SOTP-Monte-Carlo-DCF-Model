"""Jahr-1-Prognosen (Umsatzwachstum, EBITDA-Marge) aller bewerteten Firmen vor einer Meldewelle einfrieren.

Aufruf:  python -X utf8 scripts/prognosen_einfrieren.py            einfrieren
         python -X utf8 scripts/prognosen_einfrieren.py --pruefen   alle Stände gegen ihre Prüfsummen halten
Schreibt nach <SOTP_BEWERTUNGEN>/prognosen/:
  JJJJ-MM-TT.csv      Quantile je Firma, Ebene, Segment und Feld in %, dazu Bilanzstichtag, nächster Zahlentermin, SHA-256 der Bewertung
  JJJJ-MM-TT.zip      die Bewertungen selbst (Migrationen ändern die Originale nachträglich)
  PRUEFSUMMEN.txt     SHA-256 beider Dateien; nur diese Zeilen gehören ins öffentliche oder private Git (keine Zahlen darin)
Ein vorhandener Stand wird nie überschrieben. ponytail: Der Zeitbeleg ist so gut wie der Ort der Prüfsumme; ein Git-Push
belegt die Zeit nur gegenüber GitHub. Upgrade für Veröffentlichung: Prüfsumme bei einem Zeitstempeldienst hinterlegen.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
import zipfile
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from application.calibration_service import MELDUNG, year1_distributions  # noqa: E402
from application.portfolio_service import find_valuations  # noqa: E402
from application.research_kit import basis_marge_von, parallel  # noqa: E402
from infrastructure import paths  # noqa: E402

QUANTILE = (5, 10, 25, 50, 75, 90, 95)


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def quantile(pfad: str) -> list[dict]:
    out = []
    for name, felder in year1_distributions(pfad).items():
        for feld, x in felder.items():
            x = 100 * np.asarray(x, dtype=float)
            if not np.isfinite(x).all():
                raise ValueError(f"nicht endliche Werte in {name}/{feld}")
            out.append({"ebene": "konzern" if name == "Konzern" else "segment", "segment": "" if name == "Konzern" else name,
                        "feld": feld, **{f"p{q}": round(float(v), 3) for q, v in zip(QUANTILE, np.percentile(x, QUANTILE))},
                        "mittel": round(float(x.mean()), 3)})
    return out


def naechster_termin(termine: pd.DataFrame, ticker: str, heute: str) -> str:
    t = termine[(termine.ticker == ticker) & (termine.datum >= heute) & (termine.status != "erledigt") & termine.ereignis.str.contains(MELDUNG)]
    return t.datum.min() if len(t) else ""


def pruefen(ordner: Path) -> list[str]:
    """Fehlende oder veränderte Dateien; leer = alles unverändert."""
    zeilen = [z.split() for z in (ordner / "PRUEFSUMMEN.txt").read_text(encoding="utf-8").splitlines() if z.strip()]
    return [n for s, n in zeilen if not (ordner / n).exists() or sha(ordner / n) != s]


def einfrieren(heute: date) -> Path:
    ordner, tag = paths.bewertungen() / "prognosen", heute.isoformat()
    ziel, zipf = ordner / f"{tag}.csv", ordner / f"{tag}.zip"
    if ziel.exists() or zipf.exists():
        raise SystemExit(f"{tag} ist schon eingefroren, nichts geändert")
    ordner.mkdir(exist_ok=True)
    termine = pd.read_csv(paths.research() / "termine.csv", sep=";", dtype=str, encoding="utf-8-sig").fillna("")
    vals = find_valuations(paths.bewertungen())
    ticker = {p["firma"]: p["ticker"] for p in json.loads(paths.depot().read_text(encoding="utf-8"))["positionen"]}
    dateien = {str(vals[f][-1]): (f, t) for f, t in ticker.items() if f in vals}
    zeilen, fehler = [], [f"{f}: keine Bewertung" for f in ticker if f not in vals]
    for pfad, r in parallel(quantile, sorted(dateien)):
        firma, t = dateien[pfad]
        if isinstance(r, Exception):
            fehler.append(f"{firma}: {r}")
            continue
        c = json.loads(Path(pfad).read_text(encoding="utf-8"))
        m, b = c["metadata"], basis_marge_von(c)
        kopf = {"eingefroren": tag, "ticker": t, "firma": firma, "datei": Path(pfad).name, "stichtag": m.get("stichtag", ""),
                "bilanzstichtag": str(m.get("bilanzstichtag", ""))[:10], "naechster_termin": naechster_termin(termine, t, tag),
                "basis_marge": b["pct"] if b else "", "sha256": sha(Path(pfad))}
        zeilen += [{**kopf, **z} for z in r]
    if not zeilen:
        raise SystemExit("keine Prognosen berechnet: " + "; ".join(fehler))
    zeilen.sort(key=lambda z: (z["ticker"], z["ebene"], z["segment"], z["feld"]))
    with open(ziel, "x", encoding="utf-8", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(zeilen[0]), delimiter=";")
        w.writeheader()
        w.writerows(zeilen)
    with zipfile.ZipFile(zipf, "x", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(dateien):
            z.write(p, Path(p).name)
    with open(ordner / "PRUEFSUMMEN.txt", "a", encoding="utf-8") as h:
        h.writelines(f"{sha(p)}  {p.name}\n" for p in (ziel, zipf))
    print(f"{len({z['ticker'] for z in zeilen})} Firmen, {len(zeilen)} Prognosen eingefroren; Fehler: {fehler or 'keine'}")
    return ziel


if __name__ == "__main__":
    if "--pruefen" in sys.argv:
        kaputt = pruefen(paths.bewertungen() / "prognosen")
        sys.exit(f"VERÄNDERT: {kaputt}" if kaputt else print("alle Stände unverändert"))
    einfrieren(date.today())
    print((paths.bewertungen() / "prognosen" / "PRUEFSUMMEN.txt").read_text(encoding="utf-8"))
