"""L3 (Spec labor-naeher, Abschnitt 20): Abgänge mit Grund „unbekannt“ aus den SEC-Einreichungen klassifizieren
⇒ <SOTP_DATA>/labor_abgang_v2.parquet (abgang.parquet bleibt unberührt).    Aufruf: python -X utf8 scripts/labor_abgang.py
"""
from __future__ import annotations

import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from infrastructure.sec_xbrl import SUBMISSIONS_URL, _get_json, data_dir  # noqa: E402

UEBERNAHME = ("SC 13E3", "DEFM14A", "PREM14A", "DEFM14C", "SC TO-T", "SC 14D9", "S-4", "425")
DELISTING = ("25", "25-NSE", "15-12B", "15-12G", "15-15D")
TAKT, SPERRE = 0.15, threading.Lock()              # gemeinsamer Takt: < 7 Abrufe/s


def einreichungen(cik: int) -> pd.DataFrame:
    with SPERRE:
        time.sleep(TAKT)
    r = (_get_json(SUBMISSIONS_URL.format(cik=cik)) or {}).get("filings", {}).get("recent", {})
    df = pd.DataFrame({k: r.get(k, []) for k in ("form", "filingDate", "items")})
    return df.assign(filingDate=pd.to_datetime(df.filingDate))


def letzter_bericht(df: pd.DataFrame):
    """Datum des letzten Jahres- oder Quartalsberichts (NaT ohne). Ob ein Fall nur eine Float-Lücke ist (meldet_weiter),
    entscheidet `labor_v2.grund_v2` je Fall: Es zählt der letzte Float im Horizont, nicht der letzte der Firma."""
    return df.filingDate[df.form.str.replace("/A", "", regex=False).isin(["10-K", "10-Q", "10-KT", "20-F", "40-F"])].max()


def klasse(df: pd.DataFrame) -> str:
    """Erste zutreffende Klasse; Formulare der letzten 24 Monate vor der letzten Einreichung, Zusätze (/A) zählen mit."""
    if df.empty:
        return "unbekannt"
    form = df.form.str.replace("/A", "", regex=False)
    neu = df.filingDate >= df.filingDate.max() - pd.DateOffset(months=24)
    if form[neu].isin(UEBERNAHME).any():
        return "uebernahme_form"
    if form[neu].isin(DELISTING).any() or df["items"][neu].str.contains("3.01", regex=False).any():
        return "delisting"
    return "unbekannt"


def main() -> None:
    a = pd.read_parquet(data_dir() / "abgang.parquet")
    ciks = [int(c) for c in a.cik]                 # alle Abgänge: letzter Bericht auch für Übernahme/Insolvenz (nur zur Kontrolle)
    with ThreadPoolExecutor(5) as ex:
        dfs = dict(zip(ciks, ex.map(einreichungen, ciks)))
    out = pd.DataFrame([{"cik": c, "klasse": klasse(x), "letzter_bericht": letzter_bericht(x)} for c, x in dfs.items()])
    out.to_parquet(data_dir() / "labor_abgang_v2.parquet")
    print(len(out), "Firmen;", out[out.cik.isin(a[a.grund == "unbekannt"].cik)].klasse.value_counts().to_dict())


if __name__ == "__main__":
    main()
