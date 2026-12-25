"""Spur 2, S1 (Spec 2026-12-23-labor-naeher-design, Abschnitt 16): Ist-Umsatz und EBITDA-Marge je Quartal (Konzern) aus SEC-XBRL.

Aufruf:  python -X utf8 scripts/realisierungen_sec.py [--ticker MU,PAYX]
Schreibt neben realisierungen.csv:
  realisierungen_auto.csv        Vorschläge je Firma und neuem Quartal. Die App liest sie nicht; übernommen wird erst nach Prüfung.
  realisierungen_definition.csv  je Firma: passt (OI + D&A) / Umsatz der SEC zur Definition der Bewertung? Vergleich zum Bilanzstichtag.
Regeln wie bisher: Marge ab dem ersten Quartal, Wachstum erst ab drei Quartalen von Jahr 1; Vergleich mit der jüngsten Bewertung
VOR der Meldung. ponytail: nur Konzern, companyfacts kennt keine Segmente; Upgrade: XBRL-Instanz der Einreichung (Segment-Achse).
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from application.research_kit import basis_marge_von, parallel  # noqa: E402
from infrastructure import paths  # noqa: E402
from infrastructure.sec_xbrl import _get_json  # noqa: E402

FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
TAGS = {"umsatz": ["RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", "RevenueFromContractWithCustomerIncludingAssessedTax",
                   "SalesRevenueNet", "RegulatedAndUnregulatedOperatingRevenue"],
        "oi": ["OperatingIncomeLoss"],
        "da": ["DepreciationDepletionAndAmortization", "DepreciationAmortizationAndAccretionNet", "DepreciationAndAmortization",
               "DepreciationAmortizationAndOther"]}
# Ersatz, wo der Haupt-Tag für einen Zeitraum fehlt: Summe der Teile. Vorsteuergewinn + Zinsaufwand enthält auch das übrige
# Finanzergebnis; ob die Näherung trägt, entscheidet die Definitionsprüfung (status), nicht der Tag.
ERSATZ = {"da": (["Depreciation", "OtherDepreciationAndAmortization"], ["AmortizationOfIntangibleAssets"]),
          "oi": (["IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
                  "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments"],
                 ["InterestExpense", "InterestExpenseNonoperating", "InterestAndDebtExpense"])}
QTAGE = (80, 118)                        # Quartalslänge; PepsiCo hat 12- und 16-Wochen-Quartale
TOL_UMSATZ, TOL_MARGE = 0.02, 1.5        # Basisumsatz auf 2 %, LTM-Marge auf 1,5 Punkte gegen Jahr-1-Median der Bewertung
ABSTAND_MAX = 5.0                        # größerer Rest-Abstand ist eher Einmaleffekt als Definition ⇒ von Hand
TAKT, SPERRE = 0.15, threading.Lock()


def zeitraeume(facts: dict, tags: list[str]) -> dict:
    """{(Start, Ende): Wert} in USD über alle Tags; der frühere Tag hat Vorrang, bei Korrekturen zählt die letzte Einreichung."""
    out: dict = {}
    for tag in tags:
        x = facts.get("facts", {}).get("us-gaap", {}).get(tag, {}).get("units", {}).get("USD", [])
        neu = {(pd.Timestamp(e["start"]), pd.Timestamp(e["end"])): float(e["val"]) for e in sorted(x, key=lambda e: e["filed"]) if "start" in e}
        out = {**neu, **out}
    return out


def quartal(z: dict, ende: pd.Timestamp) -> float:
    """Quartalswert zum *ende*: direkt gemeldet (Länge QTAGE), sonst Jahresauflauf minus Auflauf bis zum Vorquartal (Q4 = GJ − 9M)."""
    for (s, e), v in z.items():
        if e == ende and QTAGE[0] <= (e - s).days <= QTAGE[1]:
            return v
    for (s, e), v in z.items():
        if e == ende and (e - s).days > QTAGE[1]:
            for (s2, e2), v2 in z.items():
                if s2 == s and QTAGE[0] <= (e - e2).days <= QTAGE[1]:
                    return v - v2
    return np.nan


def enden(z: dict) -> list[pd.Timestamp]:
    """Quartalsenden mit Umsatz, neueste zuerst."""
    return [e for e in sorted({e for _, e in z}, reverse=True) if np.isfinite(quartal(z, e))]


def summe(z: dict, ende: pd.Timestamp, alle: list[pd.Timestamp], n: int = 4) -> float:
    """Summe der *n* Quartale bis *ende*; NaN, wenn eines fehlt oder die Quartale nicht aneinander anschließen."""
    i = [k for k, e in enumerate(alle) if abs((e - ende).days) <= 7]
    q = alle[i[0]:i[0] + n] if i else []
    if len(q) < n or any(not QTAGE[0] <= (a - b).days <= QTAGE[1] for a, b in zip(q, q[1:])):
        return np.nan
    return float(sum(quartal(z, e) for e in q))


def kennzahlen(facts: dict) -> dict:
    z = {k: zeitraeume(facts, t) for k, t in TAGS.items()}
    for k, (a, b) in ERSATZ.items():
        a, b = zeitraeume(facts, a), zeitraeume(facts, b)
        z[k] = {**{p: a[p] + b[p] for p in a.keys() & b.keys()}, **z[k]}
    return {**z, "enden": enden(z["umsatz"])}


def marge(k: dict, ende: pd.Timestamp, n: int) -> float:
    return 100 * (summe(k["oi"], ende, k["enden"], n) + summe(k["da"], ende, k["enden"], n)) / summe(k["umsatz"], ende, k["enden"], n)


def abstand(k: dict, b: dict | None) -> float:
    """Definitionsabstand in Punkten: Basismarge der Analyse − SEC-Marge über denselben Zeitraum, ohne die von der Analyse
    herausgerechneten Einmalposten (die wiederholen sich nicht). NaN ohne Feld."""
    if not b:
        return np.nan
    e = pd.Timestamp(b["ende"])
    return b["pct"] - marge(k, e, b["quartale"]) - 100 * b["einmal_mio"] * 1e6 / summe(k["umsatz"], e, k["enden"], b["quartale"])


def wachstum(k: dict, ende: pd.Timestamp, n: int) -> float:
    """Umsatz der *n* Quartale bis *ende* gegen dieselben Quartale des Vorjahrs, in %."""
    vj = [e for e in k["enden"] if 350 <= (ende - e).days <= 378]
    return 100 * (summe(k["umsatz"], ende, k["enden"], n) / summe(k["umsatz"], vj[0], k["enden"], n) - 1) if vj else np.nan


def bewertungen() -> pd.DataFrame:
    fi = pd.read_csv(paths.research() / "firmen.csv", sep=";", dtype=str, encoding="utf-8-sig").fillna("")
    depot = json.loads(paths.depot().read_text(encoding="utf-8"))["positionen"]
    ticker = {**{p["firma"]: p["ticker"] for p in depot}, **dict(zip(fi.firma, fi.ticker))}
    cik, zeilen = dict(zip(fi.ticker, fi.sec_cik)), []
    for f in paths.bewertungen().glob("*.json"):
        c = json.loads(f.read_text(encoding="utf-8"))
        m, t = c.get("metadata") or {}, ticker.get((c.get("metadata") or {}).get("company"))
        if str(cik.get(t, "")).isdigit() and m.get("bilanzstichtag") and m.get("stichtag"):
            zeilen.append({"ticker": t, "cik": int(cik[t]), "firma": m["company"], "stichtag": m["stichtag"], "bilanz": str(m["bilanzstichtag"])[:10],
                           "waehrung": m.get("report_currency"), "datei": f.name, "basis_marge": basis_marge_von(c),
                           "basis_mio": sum(s[f"seg_{i}_basrev"] for i, s in enumerate(c["ui_state"]["segments"]))})
    return pd.DataFrame(zeilen).sort_values(["ticker", "stichtag", "bilanz"])   # gleicher Tag: neuere Bilanz gilt (MRVL 02.12.)


def modell(datei: str) -> dict:
    from application.calibration_service import year1_distributions
    k = year1_distributions(str(paths.bewertungen() / datei))["Konzern"]
    return {f"{n}_p50": 100 * float(np.median(k[n])) for n in ("marge", "wachstum")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticker", default="")
    a = ap.parse_args()
    b = bewertungen()
    b = b[b.ticker.isin(a.ticker.split(","))] if a.ticker else b

    def hole(cik):
        with SPERRE:
            time.sleep(TAKT)
        facts = _get_json(FACTS_URL.format(cik=cik)) or {}
        gemeldet: dict = {}                       # Periodenende → erste Einreichung
        for tag in TAGS["umsatz"]:
            for e in facts.get("facts", {}).get("us-gaap", {}).get(tag, {}).get("units", {}).get("USD", []):
                gemeldet[e["end"]] = min(gemeldet.get(e["end"], ("9999", "")), (e["filed"], e["accn"]))
        return {**kennzahlen(facts), "gemeldet": gemeldet}
    ciks = b.cik.unique()
    with ThreadPoolExecutor(5) as ex:
        kz = dict(zip(ciks, ex.map(hole, ciks)))

    neu, brauch = [], set()
    for t, g in b.groupby("ticker"):
        k = kz[g.cik.iloc[0]]
        brauch.add(g.datei.iloc[-1])
        for e in k["enden"]:
            filed, acc = k["gemeldet"].get(str(e.date()), ("", ""))
            vor = g[(g.bilanz < str(e.date())) & (g.stichtag <= filed)]
            if len(vor):
                neu.append((vor.iloc[-1], e, filed, acc))
                brauch.add(vor.datei.iloc[-1])
    mod = {}
    for f, r in parallel(modell, sorted(brauch)):
        if isinstance(r, Exception):
            print("Bewertung nicht lesbar:", f, r)
        else:
            mod[f] = r

    dfn = []
    for t, g in b.groupby("ticker"):
        r, k = g.iloc[-1], kz[g.cik.iloc[0]]
        ende = pd.Timestamp(r.bilanz)
        u, m, p = summe(k["umsatz"], ende, k["enden"]) / 1e6, marge(k, ende, 4), mod.get(r.datei, {}).get("marge_p50", np.nan)
        ab = abstand(k, r.basis_marge)             # mit Feld zählt der Abstand, sonst ersatzweise der Jahr-1-Median
        ok_u, ok_m = abs(r.basis_mio / u - 1) <= TOL_UMSATZ, abs(ab) <= ABSTAND_MAX if np.isfinite(ab) else abs(m - p) <= TOL_MARGE
        fehlt = [n for n in TAGS if not np.isfinite(summe(k[n], ende, k["enden"]))]
        dfn.append({"ticker": t, "datei": r.datei, "bilanz": r.bilanz, "umsatz_modell": r.basis_mio, "umsatz_sec": round(u, 0), "marge_p50_modell": round(p, 1),
                    "marge_sec_ltm": round(m, 1), "abstand": round(ab, 1), "status": "daten_fehlen: " + ",".join(fehlt) if fehlt else
                    "passt" if ok_u and ok_m else "+".join(n for n, ok in (("umsatz", ok_u), ("marge", ok_m)) if not ok) + " weicht ab"})
    dfn = pd.DataFrame(dfn)
    dfn.to_csv(paths.bewertungen() / "realisierungen_definition.csv", sep=";", index=False)
    status = dfn.set_index("ticker").status

    zeilen = []
    for r, e, filed, acc in neu:
        k = kz[r.cik]
        n = round((e - pd.Timestamp(r.bilanz)).days / 91.3)          # so viele Quartale von Jahr 1 sind gemeldet
        if not 1 <= n <= 4:
            continue
        ltm, vj = marge(k, pd.Timestamp(r.bilanz), 4), [x for x in k["enden"] if 350 <= (e - x).days <= 378]
        saison = marge(k, vj[0], 1) - ltm if vj and n == 1 else np.nan
        ab = abstand(k, r.basis_marge)
        ab = ab if abs(ab) <= ABSTAND_MAX else 0.0                    # auch ohne Feld (NaN): roher SEC-Wert
        werte = [("marge", marge(k, e, n) + ab)] + ([("wachstum", wachstum(k, e, n))] if n >= 3 else [])
        for feld, w in werte:
            if np.isfinite(w):
                zeilen.append({"firma": r.firma, "datei": r.datei, "ebene": "konzern", "segment": "", "feld": feld, "ist_pct": round(w, 1),
                               "zeitraum": f"{n} Quartal(e) von Jahr 1 bis {e.date()}", "quelle": f"SEC companyfacts, {acc} ({filed}): (OperatingIncomeLoss + D&A) / Umsatz",
                               "pruefstatus": "automatisch, " + status[r.ticker] + ("" if r.basis_marge or feld != "marge" else " (roher SEC-Wert, Version ohne basis_marge)"), "erfasst_am": str(date.today()),
                               "notiz": f"Jahr-1-Median {mod[r.datei][feld + '_p50']:.1f}; LTM vor Bewertung {ltm:.1f}"
                                        + (f"; Definitionsabstand {ab:+.1f} eingerechnet" if ab and feld == "marge" else "")
                                        + (f"; Vorjahresquartal {saison:+.1f} Punkte gegen LTM (Saison)" if np.isfinite(saison) else ""), "ticker": r.ticker})
    auto = pd.DataFrame(zeilen)
    auto.to_csv(paths.bewertungen() / "realisierungen_auto.csv", sep=";", index=False)
    print(dfn.status.str.split(":").str[0].value_counts().to_string(), "\n")
    print(dfn.drop(columns="datei").to_string(index=False), "\n")
    print(auto[["ticker", "feld", "ist_pct", "zeitraum", "pruefstatus", "notiz"]].to_string(index=False) if len(auto) else "keine neuen Quartale")


if __name__ == "__main__":
    main()
