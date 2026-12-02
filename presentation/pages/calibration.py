"""
Treffsicherheit – wie gut kalibriert sind die Bewertungen?
==========================================================
Liest realisierungen.csv und das Annahmen-Register (beide neben den Bewertungen, außerhalb des Repos) und
vergleicht realisierte Werte mit den Jahr-1-Verteilungen der damaligen Bewertung (PIT).
"""
from __future__ import annotations

import os
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from application.calibration_service import convergence, evaluate, load_realisierungen, missing_actuals
from application.holdings_service import RESEARCH
from application.portfolio_service import load_depot
from domain.calibration import summarize, verdict
from infrastructure.market_data import fetch_closes
from presentation.charts.calibration import interval_chart, pit_histogram
from presentation.format import num, pct
from presentation.layout.base import page_header


@st.cache_data(show_spinner=False)
def _evaluate(csv_path: str, mtime: float, folder: str) -> pd.DataFrame:  # mtime nur als Cache-Schlüssel
    return evaluate(load_realisierungen(csv_path), folder)


@st.cache_data(ttl=3600, show_spinner=False)
def _prices(tickers: tuple[str, ...]) -> dict[str, float]:
    closes = fetch_closes(list(tickers))
    return {t: float(closes[t].dropna().iloc[-1]) for t in tickers}


def render_calibration(container) -> None:
    with container:
        page_header("Treffsicherheit", eyebrow="Kalibrierung · Prognose gegen Ist")
        st.caption("Jede Bewertung ist eine Wahrscheinlichkeitsaussage. Hier wird geprüft, ob „90 % sicher“ "
                   "auch 90 % bedeutet: Quantil-Rang (PIT) des später realisierten Werts in der damaligen Verteilung.")
        depot = load_depot(os.environ.get("SOTP_DEPOT", "depot.json"))
        folder = Path(depot.get("bewertungen_ordner", ""))
        real_csv = folder / "realisierungen.csv"
        termine_csv = RESEARCH / "termine.csv"
        if termine_csv.exists():
            fehlt = missing_actuals(pd.read_csv(termine_csv, sep=";", dtype=str, keep_default_na=False),
                                    load_realisierungen(real_csv), depot.get("positionen", []), date.today().isoformat())
            if len(fehlt):
                with st.expander(f"Ist-Werte fällig: {len(fehlt)} Meldung(en) ohne Eintrag", icon="🔔", expanded=True):
                    st.dataframe(fehlt, hide_index=True, width="stretch",
                                 column_config={"ticker": "Ticker", "datum": "Termin", "ereignis": "Meldung",
                                                "letzter_ist": "Letzter Ist-Eintrag",
                                                "aktion": st.column_config.TextColumn("Aktion", width="large")})
                    st.caption("Termin aus termine.csv ist erreicht, aber realisierungen.csv hat seither keinen Eintrag. "
                               "Wachstum erst ab 9M, Marge schon nach einem Quartal (Definition der Analyse). Termine "
                               "mit Status „geschätzt“ können sich verschieben.")
        if not real_csv.exists():
            st.info("Noch keine realisierten Werte (realisierungen.csv neben den Bewertungen).")
            return
        with st.spinner("Bewertungen neu simulieren …"):
            ev = _evaluate(str(real_csv), real_csv.stat().st_mtime, str(folder))
        ok = ev[ev["fehler"] == ""].copy()
        bad = ev[ev["fehler"] != ""]
        s = summarize(ok["pit"].tolist())

        k = st.columns(3)
        k[0].metric("Prüfpunkte", s.get("n", 0), border=True)
        k[1].metric("Im P5–P95-Band", pct(s.get("im_90_band", 0), 0), "ideal 90 %",
                    delta_color="off", delta_arrow="off", border=True)
        k[2].metric("Mittlerer Rang", num(s.get("mittel", 0), 2), "ideal 0,50",
                    delta_color="off", delta_arrow="off", border=True)
        lesart = f"**Lesart:** {verdict(s)}."
        if len(ok):
            half = (ok["p95"] - ok["p5"]) / 2
            err = (ok["ist_pct"].astype(float) - ok["p50"]).abs()
            factor = float(np.quantile(err / half.replace(0, np.nan), 0.9))
            lesart += (f" Typischer Fehler {num(err.mean(), 1)} pp bei einer Modell-Bandbreite (P5–P95) von "
                       f"{num((2 * half).mean(), 1)} pp. Für 90 % Abdeckung müssten die Bänder etwa "
                       f"**{num(factor, 1)}×** breiter sein (bei n = {len(ok)} nur Tendenz).")
        st.info(lesart, icon="📏")

        t1, t2, t3 = st.tabs(["Prognose gegen Ist", "Rang-Verteilung", "Konvergenz Kurs → Wert"])
        with t1:
            if len(ok):
                st.plotly_chart(interval_chart(ok), width="stretch", config={"displayModeBar": False})
            st.dataframe(ok[["firma", "feld", "zeitraum", "p5", "p50", "p95", "ist_pct", "pit", "quelle", "pruefstatus",
                             "notiz"]].round({"p5": 1, "p50": 1, "p95": 1}), hide_index=True, width="stretch",
                         column_config={"firma": "Firma", "feld": "Größe", "zeitraum": "Zeitraum",
                                        "p5": st.column_config.NumberColumn("P5 %", format="localized"),
                                        "p50": st.column_config.NumberColumn("P50 %", format="localized"),
                                        "p95": st.column_config.NumberColumn("P95 %", format="localized"),
                                        "ist_pct": st.column_config.NumberColumn("Ist %", format="localized"),
                                        "pit": st.column_config.ProgressColumn("Rang", min_value=0.0, max_value=1.0,
                                                                               format="%.2f"),
                                        "quelle": st.column_config.TextColumn("Quelle", width="large"),
                                        "pruefstatus": "Prüfstatus", "notiz": "Notiz"})
            if len(bad):
                st.caption("Nicht auswertbar: " + "; ".join(f"{a} ({b})" for a, b in zip(bad["firma"], bad["fehler"])))
        with t2:
            if len(ok):
                st.plotly_chart(pit_histogram(ok["pit"].tolist()), width="stretch", config={"displayModeBar": False})
            st.caption("Gleichverteilt = gut kalibriert. Häufung links ⇒ Ist liegt unter dem Modell (zu optimistisch), "
                       "rechts ⇒ zu pessimistisch, an beiden Rändern ⇒ Bänder zu eng, in der Mitte ⇒ zu breit.")
        with t3:
            tick = {p["firma"]: p["ticker"] for p in depot.get("positionen", [])}
            register = folder / "annahmen_register.csv"
            if not register.exists() or not tick:
                st.info("Register oder Depot-Ticker fehlen.")
                return
            try:
                px = _prices(tuple(sorted(set(tick.values()))))
            except Exception as e:  # offline
                st.warning(f"Kurse nicht abrufbar: {e}")
                return
            conv = convergence(register, {f: px[t] for f, t in tick.items() if t in px})
            st.dataframe(conv.rename(columns={"datum": "Stichtag", "kurs": "Kurs damals", "p50": "Wert P50",
                                              "kurs_heute": "Kurs heute", "luecke_damals": "Lücke damals",
                                              "luecke_heute": "Lücke heute", "geschlossen": "Geschlossen"}),
                         hide_index=True, width="stretch",
                         column_config={"Lücke damals": st.column_config.NumberColumn(format="localized"),
                                        "Lücke heute": st.column_config.NumberColumn(format="localized"),
                                        "Geschlossen": st.column_config.NumberColumn(format="percent")})
            st.caption("Lücke = ln(Wert P50 / Kurs). „Geschlossen“ = Anteil der damaligen Lücke, den der Kurs seither "
                       "aufgeholt hat (negativ = Lücke größer geworden). Kurse in Bewertungswährung; aussagekräftig erst "
                       "nach Monaten – daraus lassen sich später Horizont und „Markt hat recht“ (p) je Gruppe schätzen.")
