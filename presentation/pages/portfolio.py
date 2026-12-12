"""
Portfolio – Zielgewichte und Orders aus den SOTP-Bewertungen
=============================================================
Depot (Stück, Cash, Gruppe) liegt in einer JSON außerhalb des Repos; Pfad per Umgebungsvariable
``SOTP_DEPOT`` vorbelegt. Optimierung: Fractional Kelly (CRRA) auf der Szenario-Mischung
„Modell hat recht“ / „Markt hat recht“ (application.portfolio_service).
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import date, datetime
from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st

from application.portfolio_service import (
    Params, find_valuations, journal_append, journal_auswertung, journal_path, journal_titel, kurs_trigger, kurse_eur_tr,
    load_depot, load_journal,
    rebalance, save_depot, simulate_valuation,
)
from domain.base_rates import SEKTOREN
from domain.beta import MARKET_TICKER
from application.labor import labor_parameter
from infrastructure.market_data import (
    fetch_bund, fetch_closes, fetch_damodaran_erp, fetch_jgb, fetch_roh_bereinigt, fetch_treasury,
)
from application.holdings_service import (
    ALT_TAGE, QUARTAL_TAGE, beitrag_je_titel, closed_positions, depot_verlauf, geldgewichtet, gewichte_verlauf, holdings,
    kurse_je_stueck, werte_je_titel, work_queue,
)
from domain.ledger import TYPEN, apply_to_positions
from infrastructure import paths
from presentation.explanations import BEGRIFFE
from presentation.format import eur, num, pct, short_name
from presentation.layout.base import page_header
from presentation.charts.portfolio import (
    ZAHLEN_BIS, beitrag_chart, corr_heatmap, dumbbell_chart, gewichte_chart, group_treemaps, holdings_chart, ergebnis_chart, return_chart,
    risk_contribution_chart, treffer_chart, upside_chart, verlauf_chart, wealth_chart,
)

_NEWEST = "(neueste)"
_SEKTOREN = ["", *sorted({n for *_, n in SEKTOREN if n != "Finanz"} | {"Sonstige"})]
_CASH = "Cash (EUR)"


@st.cache_data(show_spinner=False)
def _simulate(path: str, mtime: float) -> dict:  # mtime nur als Cache-Schlüssel
    return simulate_valuation(path)


@st.cache_data(show_spinner=False)
def _simulate_universe(items: tuple, mtimes: tuple) -> list[dict]:  # mtimes nur als Cache-Schlüssel
    from application.universe_simulation import simulate_universe
    return simulate_universe(list(items))


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def _bund() -> tuple[float, str]:
    try:
        return fetch_bund()
    except Exception:  # offline / API geändert → letzter geprüfter Wert
        return 0.0331, "Fallback 04.12.2026"


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def _erp() -> tuple[float, str, bool]:
    return fetch_damodaran_erp()      # fällt selbst auf den letzten gespeicherten Wert zurück


@st.cache_data(ttl=3600, show_spinner=False)
def _treasury() -> tuple[float, str]:
    try:
        return fetch_treasury()
    except Exception:  # offline / API geändert → letzter geprüfter Wert
        return 0.0507, "Fallback 02.12.2026"


@st.cache_data(ttl=3600, show_spinner=False)
def _jgb() -> tuple[float, str]:
    try:
        return fetch_jgb()
    except Exception:  # offline / Datei geändert → letzter geprüfter Wert
        return 0.0281, "Fallback 03.12.2026"


@st.cache_data(ttl=900, show_spinner=False)   # 15 Min. = Verzögerung der deutschen Plätze bei Yahoo
def _closes(tickers: tuple[str, ...]) -> tuple[pd.DataFrame, datetime]:
    return fetch_closes(list(tickers)), datetime.now()   # Abrufzeit mit gecacht ⇒ zeigt das echte Alter der Kurse


@st.cache_data(ttl=3600, show_spinner=False)
def _roh_bereinigt(tickers: tuple[str, ...], start: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    return fetch_roh_bereinigt(list(tickers), start)


def _eur(x: float, dec: int = 0) -> str:
    return eur(x, dec)


def _pct(x: float, signed: bool = False) -> str:
    return pct(x, 1, signed)


_short = short_name


# ── Bereiche ──────────────────────────────────────────────────────────────────────────────

def _mtime(path: str) -> float | None:
    try:
        return os.path.getmtime(path)
    except OSError:
        return None


def _editor_changed(key: str) -> bool:
    s = st.session_state.get(key) or {}
    return any(s.get(k) for k in ("edited_rows", "added_rows", "deleted_rows"))


def _depot_tab(depot: dict, path: str, vals: dict, files: dict, extern: bool = False) -> tuple[list[dict], float, str, float, list[dict], float]:
    hint = st.empty()   # „ungespeichert“ steht oben, wird aber erst nach den Eingaben bekannt
    st.markdown("##### Positionen")
    st.caption("Stück 0 = Beobachtung. Titel derselben **Gruppe** wechseln in der Szenario-Mischung gemeinsam "
               "in die Welt „Markt hat recht“ (gemeinsamer Modellfehler, z. B. alle Autobauer).")
    cols = ["firma", "ticker", "stueck", "einstand_eur", "kaufdatum", "gruppe", "sektor", "kaufsteuer_pct", "datei"]
    df = pd.DataFrame(depot.get("positionen") or [], columns=cols)
    df["datei"] = df["datei"].fillna("").replace("", _NEWEST)
    df["gruppe"] = df["gruppe"].fillna("")
    ledger = bool(depot.get("transaktionen"))
    if ledger:
        st.caption("Stück, Einstand und Kaufdatum werden aus den **Transaktionen** unten berechnet (FIFO).")
    edited = st.data_editor(
        df, num_rows="dynamic", width="stretch", key="pf_editor", hide_index=True,
        disabled=["stueck", "einstand_eur", "kaufdatum"] if ledger else False,
        column_config={
            "firma": st.column_config.SelectboxColumn("Firma", options=sorted(vals), required=True, width="large"),
            "ticker": st.column_config.TextColumn("Ticker (Yahoo)", required=True),
            "stueck": st.column_config.NumberColumn("Stück", min_value=0.0, step=0.000001, format="%.6f", default=0.0),
            "einstand_eur": st.column_config.NumberColumn("Einstand €/Stück", min_value=0.0, format="%.2f"),
            "kaufdatum": st.column_config.TextColumn("Kaufdatum"),
            "gruppe": st.column_config.TextColumn("Gruppe", help="z. B. Auto; leer = Branche"),
            "sektor": st.column_config.SelectboxColumn(
                "Branche", options=_SEKTOREN,
                help="Für die Faktor-Szenarien: Basisrate und gemeinsamer Branchenschock. Leer = ohne Branchenfaktor."),
            "kaufsteuer_pct": st.column_config.NumberColumn(
                "Kaufsteuer %", min_value=0.0, max_value=5.0, step=0.1, format="%.1f",
                help="Einmalig beim Kauf, mindert die Halte-Rendite (z. B. Frankreich-FTT 0,4, Italien 0,1, Spanien 0,2)."),
            "datei": st.column_config.SelectboxColumn("Bewertung", options=[_NEWEST, *sorted(files)], default=_NEWEST),
        },
    )
    st.markdown("##### Transaktionen")
    st.caption("Jede Order und Dividende eine Zeile. Kauf: Kurs = Einstand je Stück inkl. Gebühr (wie bei Trade "
               "Republic angezeigt). Verkauf: Kurs = Erlös je Stück nach Gebühr. Dividende € und Steuer € sind "
               "Gesamtbeträge der Buchung: Dividende netto wie gutgeschrieben, Steuer = einbehaltene Quellen-/"
               "Kapitalertragsteuer. Kaufsteuer (FR/IT/ES) beim Kauf unter Steuer € ⇒ zählt zum Einstand. "
               "ADR-Ticker (SHEL, BP, BHP): Stück und Kurs der Aktie wie bei TR eintragen, die App rechnet das "
               "ADR-Verhältnis selbst um. "
               "Veräußerungsgewinne nach FIFO wie die Bank (§ 20 Abs. 4 EStG).")
    tx_cols = ["datum", "ticker", "typ", "stueck", "kurs_eur", "betrag_eur", "steuer_eur", "notiz"]
    tx = pd.DataFrame(depot.get("transaktionen") or [], columns=tx_cols)
    tx["datum"] = pd.to_datetime(tx["datum"], errors="coerce").dt.date
    tx = tx.sort_values("datum", ascending=False, na_position="first").reset_index(drop=True)
    tickers = sorted({str(r.ticker).strip() for r in edited.itertuples() if isinstance(r.ticker, str) and r.ticker.strip()})
    tx_edit = st.data_editor(
        tx, num_rows="dynamic", width="stretch", key="pf_tx_editor", hide_index=True,
        column_config={
            "datum": st.column_config.DateColumn("Datum", format="DD.MM.YYYY", required=True),
            "ticker": st.column_config.SelectboxColumn("Ticker", options=tickers, required=True),
            "typ": st.column_config.SelectboxColumn("Typ", options=["kauf", "verkauf", "dividende"], required=True,
                                                    default="kauf"),
            "stueck": st.column_config.NumberColumn("Stück", min_value=0.0, step=0.000001, format="%.6f"),
            "kurs_eur": st.column_config.NumberColumn("Kurs €/Stück (inkl. Gebühr)", min_value=0.0, format="%.4f"),
            "betrag_eur": st.column_config.NumberColumn("Dividende €", format="%.2f"),
            "steuer_eur": st.column_config.NumberColumn("Steuer €", min_value=0.0, format="%.2f"),
            "notiz": st.column_config.TextColumn("Notiz", width="large"),
        },
    )

    def _num(v):
        return None if v is None or pd.isna(v) else float(v)

    transaktionen = [
        {"datum": r.datum.isoformat() if hasattr(r.datum, "isoformat") else str(r.datum), "ticker": r.ticker,
         "typ": r.typ, "stueck": _num(r.stueck), "kurs_eur": _num(r.kurs_eur), "betrag_eur": _num(r.betrag_eur), "steuer_eur": _num(r.steuer_eur),
         "notiz": r.notiz if isinstance(r.notiz, str) else ""}
        for r in tx_edit.itertuples()
        if isinstance(r.ticker, str) and r.typ in TYPEN and r.datum is not None and not pd.isna(r.datum)
    ]
    c1, c2, c3 = st.columns([1, 1, 2])
    cash = c1.number_input("Cash (EUR)", min_value=0.0, value=float(depot.get("cash_eur", 0.0)), step=100.0)
    cash_zins = c1.number_input("Cash-Zins p. a. (Trade Republic)", 0.0, 0.1,
                                float(depot.get("cash_zins_pa", Params.cash_zins)), 0.0025, format="%.4f",
                                key="pf_cash_zins", help="Was dein Cash tatsächlich verdient (variabel, folgt dem "
                                "EZB-Einlagensatz). Bei Zinsänderung hier anpassen und speichern. Gilt für Cash in der "
                                "Optimierung; die Messlatte nutzt den Bund 10 J.")
    folder = c3.text_input("Bewertungen-Ordner", depot.get("bewertungen_ordner", ""), key="pf_folder")
    positions = [
        {"firma": r.firma, "ticker": str(r.ticker).strip(), "stueck": float(r.stueck or 0),
         "datei": "" if r.datei in (None, _NEWEST) else r.datei,
         "einstand_eur": None if pd.isna(r.einstand_eur) else float(r.einstand_eur),
         "kaufdatum": r.kaufdatum if isinstance(r.kaufdatum, str) else "",
         "gruppe": r.gruppe.strip() if isinstance(r.gruppe, str) else "",
         "sektor": r.sektor if isinstance(r.sektor, str) else "",
         **({"kaufsteuer_pct": float(r.kaufsteuer_pct)} if not pd.isna(r.kaufsteuer_pct) and r.kaufsteuer_pct else {})}
        for r in edited.itertuples() if r.firma and isinstance(r.ticker, str) and r.ticker.strip()
    ]
    if transaktionen:
        positions, _ = apply_to_positions(positions, transaktionen)
    topf = c2.number_input("Aktienverlusttopf (EUR)", min_value=0.0, value=float(depot.get("verlusttopf_eur", 0.0)),
                           step=100.0, help="Verrechnet Gewinne aus Aktienverkäufen, keine Dividenden (Stand Bank).")
    etf_stueck = c2.number_input("Weltmarkt-ETF (EUNL) Stück", min_value=0.0, value=float(depot.get("etf_stueck", 0.0)),
                                 step=1.0, format="%.4f", help="Bestand im iShares Core MSCI World. Der ETF ist Messlatte "
                                 "und Marktfaktor, standardmäßig aber kein Anlageziel (nur analysierte Aktien); ein "
                                 "Bestand wird dann zum Verkauf vorgeschlagen.")
    ungespeichert = (_editor_changed("pf_editor") or _editor_changed("pf_tx_editor")
                     or cash != float(depot.get("cash_eur", 0.0)) or topf != float(depot.get("verlusttopf_eur", 0.0))
                     or etf_stueck != float(depot.get("etf_stueck", 0.0))
                     or cash_zins != float(depot.get("cash_zins_pa", Params.cash_zins))
                     or folder != depot.get("bewertungen_ordner", ""))
    st.session_state.pf_ungespeichert = ungespeichert
    if ungespeichert:
        hint.warning("Ungespeicherte Änderungen – unten „Depot speichern“.", icon=":material/edit_note:")
    if c1.button("Depot speichern", width="stretch", type="primary" if ungespeichert else "secondary"):
        if extern:  # Klick traf auf einen frisch von außen geladenen Stand: nichts überschreiben
            st.warning("Nicht gespeichert: depot.json hatte sich geändert. Bitte Eingaben prüfen und erneut speichern.")
        else:
            save_depot(path, {"bewertungen_ordner": folder, "cash_eur": cash, "cash_zins_pa": cash_zins,
                              "verlusttopf_eur": topf,
                              "etf_stueck": etf_stueck, "positionen": positions, "transaktionen": transaktionen})
            st.session_state.pf_depot = load_depot(path)
            st.session_state.pf_loaded = (path, _mtime(path))  # eigenes Speichern ist keine Änderung von außen
            st.session_state.pf_gespeichert = path
            st.rerun()
    return positions, cash, folder, topf, transaktionen, etf_stueck


# Standardwerte der Regler an einer Stelle: Regler lesen daraus, die Kopfzeile meldet Abweichungen.
STANDARD = {"fraction": 0.5, "max_w": 0.35, "group_cap": 0.20, "kappa": 0.01, "min_order": 100.0,
            "gebuehr": Params.gebuehr_eur, "spar_m": 6, "min_cash": 0.0, "band": Params.band_abbau,
            "faktor": True, "p_market": 0.3, "rho": 0.4, "shrink": 0.0, "short": False}
_ANZEIGE = {"fraction": ("Kelly", lambda v: num(v, 2)), "max_w": ("max. je Titel", pct),
            "group_cap": ("max. je Gruppe", pct), "kappa": ("κ", lambda v: num(v, 4)),
            "min_order": ("Mindestorder", eur), "gebuehr": ("Gebühr", lambda v: eur(v, 2)),
            "spar_m": ("Sparplan", lambda v: f"{v} Mon."), "min_cash": ("Mindest-Cash", pct),
            "band": ("Toleranz", pct), "faktor": ("Faktor-Szenarien", lambda v: "an" if v else "aus"),
            "p_market": ("p", pct), "rho": ("ρ", lambda v: num(v, 2)), "shrink": ("s", lambda v: num(v, 2)),
            "short": ("Short", lambda v: "an" if v else "aus")}


def _abweichungen(markt: dict[str, tuple[float, float]]) -> list[str]:
    """Regler, deren Wert vom Standard (bzw. vom geladenen Marktwert) abweicht, als „Name Wert“."""
    out = []
    for k, (label, fmt) in _ANZEIGE.items():
        v = st.session_state.get(f"pf_set_{k}", STANDARD[k])
        if (k in ("p_market", "rho", "shrink") and st.session_state.get("pf_set_faktor", True)):
            continue                                   # Altmodus-Regler wirken im Faktor-Modus nicht
        if v != STANDARD[k]:
            out.append(f"{label} {fmt(v)}")
    for label, (v, live) in markt.items():
        if abs(v - live) > 1e-9:
            out.append(f"{label} {pct(v, 2)} (live {pct(live, 2)})")
    return out


def _settings() -> Params:
    rf_default, rf_day = _bund()
    usd_default, usd_day = _treasury()
    jpy_default, jpy_day = _jgb()
    erp_default, erp_day, erp_frisch = _erp()
    markt = {"Risikoprämie": (st.session_state.get("pf_set_erp", erp_default), erp_default),
             "Bund 10 J.": (st.session_state.get("pf_set_rf", rf_default), rf_default),
             "Treasury": (st.session_state.get("pf_set_rf_usd", usd_default), usd_default),
             "JGB": (st.session_state.get("pf_set_rf_jpy", jpy_default), jpy_default)}
    abw = _abweichungen(markt)
    st.caption(("Abweichend vom Standard: " + " · ".join(abw)) if abw else
               "Annahmen: Standard (Marktdaten live).")
    S = STANDARD
    with st.expander("Annahmen der Optimierung", expanded=False, icon=":material/tune:"):
        st.markdown("**Orders & Cash**")
        a, b, c, d, e = st.columns(5)
        min_order = a.number_input("Mindestorder (EUR)", 0.0, value=S["min_order"], step=50.0, key="pf_set_min_order")
        gebuehr = b.number_input("Ordergebühr je Order (EUR)", 0.0, 10.0, S["gebuehr"], 0.5, key="pf_set_gebuehr",
                                 help="Fremdkostenpauschale je Einzelorder (Trade Republic 1 €). Mindert die Rendite "
                                      "kleiner Käufe (1 € auf 100 € = 1 %) und steht im Cash. Sparpläne gebührenfrei.")
        spar_m = c.number_input("Sparplan über Monate", 0, 24, S["spar_m"], 1, key="pf_set_spar_m",
                                help="Käufe unter der Mindestorder als Sparplan (Trade Republic, ab 1 €) statt sie "
                                     "auszulassen. 0 = aus (alter Stand: einfrieren).")
        min_cash = d.slider("Mindest-Cash", 0.0, 0.5, S["min_cash"], 0.01, key="pf_set_min_cash",
                            help="0 = Cash-Quote bestimmt der Optimierer.")
        band = e.slider("Toleranz über fairem Wert", 0.0, 0.2, S["band"], 0.01, format="%.2f", key="pf_set_band",
                        help="Gehaltene Titel werden erst abgebaut, wenn der Kurs mehr als diesen Anteil über dem fairen "
                             "Wert liegt; dazwischen halten ohne Zukauf. Ohne Bestand: kein Kauf darüber. 0 = harte Kante.")

        st.markdown("**Risiko**")
        a, b, c, d = st.columns(4)
        fraction = a.slider("Risikoneigung (Kelly-Faktor)", 0.1, 1.0, S["fraction"], 0.05, key="pf_set_fraction",
                            help="Wie viel Gesamtrisiko du bei gegebener Erwartung trägst – Geschmack, nicht messbar. "
                                 "1 = volles Kelly (maximales Wachstum; Depot halbiert sich zwischendurch mit 50 %), "
                                 "½ = halbes Kelly (CRRA γ = 2; Halbierung mit 12,5 %).")
        max_w = b.slider("Max. Gewicht je Titel (Notbremse)", 0.05, 1.0, S["max_w"], 0.01, key="pf_set_max_w")
        group_cap = c.slider("Max. Gewicht je Gruppe", 0.05, 1.0, S["group_cap"], 0.01, key="pf_set_group_cap",
                             help="Summe aller Titel einer benannten Gruppe (Spalte „Gruppe“ im Depot), z. B. Auto.")
        kappa = d.slider("Ankertreue (κ)", 0.0, 0.05, S["kappa"], 0.0025, format="%.4f", key="pf_set_kappa",
                         help="Wie weit die Gewichte von der Faustregel „Gewicht nach Alpha“ abweichen dürfen. "
                              "Robustes Kelly (Hansen–Sargent): Strafe κ · KL(Gewichte ‖ Anker), Anker ∝ Alpha über "
                              "Zins + Risikoprämie. 0 = klassisches Kelly (Ecklösungen). > 0: jeder unterbewertete Titel "
                              "bekommt einen Anteil, je größer das Alpha desto mehr; ohne Alpha 0.")
        lp = {"k_vorsprung": Params.k_vorsprung, "sigma_idio_5j": Params.sigma_idio_5j, **labor_parameter()}
        st.caption(f"Aus dem monatlichen Labor, nicht einstellbar: Alpha-Glaube (k) {num(lp['k_vorsprung'], 3)} – vom "
                   f"Modell-Alpha wird nur dieser Anteil geglaubt · Titelstreuung (σ_x, 5 J.) {pct(lp['sigma_idio_5j'])}.")

        st.markdown("**Marktdaten** · live geladen, nur zum Durchspielen ändern")
        a, b, c, d = st.columns(4)
        if not erp_frisch:
            st.warning(f"Damodaran-ERP nicht erreichbar – letzter Wert vom {erp_day}.")
        erp = a.number_input("Risikoprämie p. a.", 0.0, 0.1, erp_default, 0.0025, format="%.4f", key="pf_set_erp",
                             help=f"Damodaran, implizite ERP vom {erp_day} (monatlich). Messlatte (ETF) = Zins 10 J. + diese "
                                  f"Prämie − TER des ETF ({pct(Params.etf_ter, 2)}). Kaufen nur, wenn die Rendite zum "
                                  "Kurs darüber liegt.")
        rf = b.number_input("Zins p. a. (Bund 10 J.)", 0.0, 0.1, rf_default, 0.0025, format="%.4f", key="pf_set_rf",
                            help=f"Bundesbank-Zinsstruktur 10 Jahre, Stand {rf_day}. Messlatte (ETF) = dieser Zins + "
                                 "Risikoprämie (Damodaran leitet die Prämie gegen die 10-jährige Anleihe ab), dazu "
                                 "Zinsparität und Fremdkapitalkosten. Was dein Cash verdient, steht im Reiter „Depot“.")
        rf_usd = c.number_input("US-Zins p. a. (Treasury 10 J.)", 0.0, 0.1, usd_default, 0.0025, format="%.4f",
                                key="pf_set_rf_usd", help=f"FRED DGS10, Stand {usd_day}. USD-Renditen per Zinsparität "
                                                          "in EUR, Fremdkapitalkosten je Währung.")
        rf_jpy = d.number_input("JPY-Zins p. a. (JGB 10 J.)", 0.0, 0.1, jpy_default, 0.0025, format="%.4f",
                                key="pf_set_rf_jpy", help=f"Finanzministerium Japan, Stand {jpy_day}.")
        st.caption(f"Stand: Risikoprämie {erp_day} · Bund {rf_day} · Treasury {usd_day} · JGB {jpy_day}")

        # Popover statt if: der Inhalt wird immer gerendert, die Werte bleiben beim Zuklappen erhalten.
        with st.popover("Expertenregler", icon=":material/science:"):
            faktor = st.toggle("Faktor-Szenarien (v3)", S["faktor"], key="pf_set_faktor",
                               help="Alle Bewertungen in denselben n Welten: Umsatz- und Margenschocks aus Makro, "
                                    "Branche und Firma, Breite aus den SEC-Basisraten. Ersetzt Kurs-Korrelation, „Markt "
                                    "hat recht“ (p, ρ) und s. Rendite = IRR zum Kurs über 10 J. statt Wert/Kurs.")
            allow_short = st.toggle("Short erlauben", S["short"], key="pf_set_short",
                                    help="Brutto Σ|Gewicht| ≤ 1 − Mindest-Cash (kein Hebel).")
            st.caption("Nur ohne Faktor-Szenarien wirksam (Altmodus):")
            p_market = st.slider("„Markt hat recht“ (p)", 0.0, 0.9, S["p_market"], 0.05, key="pf_set_p_market",
                                 disabled=faktor,
                                 help="In diesem Anteil der Szenarien ist der Kurs fair und die Aktie verdient nur ihre "
                                      "Marktrendite (Zins + Risikoprämie). 0 = Modell voll glauben.")
            rho_world = st.slider("Gemeinsamer Modellfehler (ρ)", 0.0, 1.0, S["rho"], 0.05, key="pf_set_rho",
                                  disabled=faktor,
                                  help="Wie stark „Markt hat recht“ alle Titel zugleich trifft. 0 = je Gruppe "
                                       "unabhängig, 1 = ein Schalter für alle.")
            factor_shrink = st.slider("Value-Stil herausnehmen (s)", 0.0, 1.0, S["shrink"], 0.05, key="pf_set_shrink",
                                      disabled=faktor,
                                      help="Anteil der Lücke Modell/Markt, der am Marktmultiple hängt, herausnehmen "
                                           "(Querschnitt 16.11.2026). 0 = Modell voll glauben.")
        if faktor:
            p_market, factor_shrink, rho_world = 0.0, 0.0, 0.4      # im Faktor-Modus ohne Wirkung (wie bisher)
    return Params(kappa=kappa, sparplan_monate=int(spar_m), fraction=fraction, max_w=max_w, min_cash=min_cash, min_order_eur=min_order,
                  gebuehr_eur=gebuehr, band_abbau=band,
                  allow_short=allow_short, rf=rf, cash_zins=st.session_state.get("pf_cash_zins", Params.cash_zins),
                  p_market=p_market, erp=erp, group_cap=group_cap,
                  rho_world=rho_world, factor_shrink=factor_shrink, faktor_szenarien=faktor,
                  horizon_years=10 if faktor else 3, rf_usd=rf_usd, rf_jpy=rf_jpy,   # v3: ewig halten ⇒ 10 J. auf IRR-Basis
                  **labor_parameter())                 # k, σ_x, Exponent aus dem monatlichen Labor-Lauf


def _kpis(res, n_buy: int, n_sell: int, turnover: float, horizon: int) -> None:
    ist, ziel = res.wealth_ist, res.wealth_ziel
    start = ziel["start"]
    cash_w = float(res.table.loc[res.table["Firma"] == _CASH, "Ist-Gewicht"].sum())
    k = st.columns(4)
    k[0].metric("Depotwert heute", _eur(start), f"davon Cash {_pct(cash_w)}", delta_color="off", delta_arrow="off",
                border=True, help=f"Cash {_eur(cash_w * start)}. Aktien zum aktuellen Kurs in EUR.")
    k[1].metric(f"Median in {horizon} J. (Ziel)", _eur(ziel["p50"]), _pct(ziel["p50"] / start - 1, True),
                border=True, help=f"Median des Ziel-Depots nach {horizon} Jahren. Ist-Depot: {_eur(ist['p50'])}.")
    k[2].metric("Schlechte 5 % (P5, Ziel)", _eur(ziel["p5"]), _pct(ziel["p5"] / start - 1, True),
                border=True,
                help="In 5 % der Szenarien liegt das Ziel-Depot am Horizont darunter.")
    k[3].metric("Orders (Verkauf · Kauf)", f"{n_sell} · {n_buy}", f"Umschlag {_eur(turnover)}",
                delta_color="off", delta_arrow="off", border=True,
                help=f"Summe aller Orderbeträge. Gebühren {_eur(res.gebuehren)}.")


def _order_card(row: pd.Series, buy: bool) -> None:
    """Order ticket: side chip (text, not colour alone), company, amount; detail line below."""
    side = '<span class="side buy">KAUF</span>' if buy else '<span class="side sell">VERKAUF</span>'
    st.markdown(
        f'<div class="sotp-ticket">{side}<span class="name">{escape(_short(row["Firma"]))}</span>'
        f'<span class="amt">{_eur(abs(row["Order €"]))}</span>'
        f'<span class="meta">{num(abs(row["Order Stück"]), 4)} Stück zu {_eur(row["Kurs €"], 2)} · Ist '
        f'{_pct(row["Ist-Gewicht"])} → Ziel <b>{_pct(row["Ziel-Gewicht"])}</b> · Rendite p. a. '
        f'{_pct(row["Rendite p. a."])} · Alpha p. a. {_pct(row["Vorsprung p. a."], True)} · Potenzial '
        f'{_pct(row["Upside P50"], True)}</span></div>',
        unsafe_allow_html=True)


def _orders_tab(t: pd.DataFrame, steuer: dict) -> None:
    o = t[(t["Firma"] != _CASH) & (t["Order €"].abs() > 0.5) & (t.get("Umsetzung", "Order") != "Sparplan")]
    if o.empty and not (t.get("Umsetzung", pd.Series(dtype=str)) == "Sparplan").any():
        st.success("Keine Orders nötig – das Depot liegt innerhalb der Mindestorder am Ziel.", icon="✅")
        return
    sells, buys = o[o["Order €"] < 0].sort_values("Order €"), o[o["Order €"] > 0].sort_values("Order €", ascending=False)
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown(f"##### Verkaufen · {_eur(-sells['Order €'].sum())}")
        for _, r in sells.iterrows():
            _order_card(r, buy=False)
        if sells.empty:
            st.caption("–")
    with right:
        st.markdown(f"##### Kaufen · {_eur(buys['Order €'].sum())}")
        for _, r in buys.iterrows():
            _order_card(r, buy=True)
        if buys.empty:
            st.caption("–")
    cash_row = t[t["Firma"] == _CASH].iloc[0]
    st.caption(f"Cash: {_pct(cash_row['Ist-Gewicht'])} → {_pct(cash_row['Ziel-Gewicht'])} "
               f"({_eur(cash_row['Order €'])} durch die Orders). Orders in Bruchstücken, Käufe überziehen das Konto nie.")
    sp = t[t.get("Umsetzung", pd.Series(dtype=str)) == "Sparplan"] if "Umsetzung" in t else t.iloc[0:0]
    if not sp.empty:
        st.markdown(f"##### Sparpläne · {_eur(sp['Sparplan €/Monat'].sum())} pro Monat")
        st.dataframe(sp[["Firma", "Sparplan €/Monat", "Ist-Gewicht", "Ziel-Gewicht"]]
                     .assign(Firma=sp["Firma"].map(_short)), hide_index=True, width="stretch",
                     column_config={"Sparplan €/Monat": st.column_config.NumberColumn(format="euro"),
                                    "Ist-Gewicht": _b("ist"), "Ziel-Gewicht": _b("ziel")})
    if steuer.get("gewinne"):
        st.caption(f"Aktienverlusttopf: {_eur(steuer['topf_vorher'])} − Verkaufsgewinne {_eur(steuer['gewinne'])} "
                   f"= {_eur(steuer['topf_nachher'])}.")


def _trigger_section(res_state: dict) -> None:
    """Kurs-Trigger: ab welchem Kurs kaufen bzw. verkaufen, inkl. Gebühr und Kaufsteuer – für Kursalarme beim Broker."""
    st.markdown("##### Kursalarme")
    pr = res_state["p"]
    if not pr.faktor_szenarien:
        st.caption("Kurs-Trigger gibt es nur im Faktor-Modus (IRR zum Kurs).")
        return
    c1, c2 = st.columns([1, 3])
    if c1.button("Kurs-Trigger berechnen", icon=":material/notifications:", width="stretch"):
        with st.spinner("Kauf- und Verkaufsgrenzen je Titel suchen …"):
            res_state["trigger"] = kurs_trigger(res_state["positions"], res_state["valuations"], res_state["res"].table, pr)
    c2.caption("Kauflimit: Kurs, unter dem der Titel ein positives Alpha hat und unter P50 liegt, abzüglich Gebühr "
               f"({_eur(pr.gebuehr_eur, 2)} auf die geplante Order, Sparplan frei) und Kaufsteuer. Verkaufslimit (Bestand): "
               f"P50 + {_pct(pr.band_abbau)} Toleranz oder Alpha 0, plus Gebühr. Etwa 1 s je Titel.")
    trig = res_state.get("trigger")
    if trig is None or trig.empty:
        return
    d = trig.assign(Firma=trig["Firma"].map(_short))
    d = d.sort_values(["Bestand", "Abstand Kauf"], ascending=[False, False])
    st.dataframe(
        d[["Firma", "Ticker", "Währung", "Kurs", "Kauflimit", "Abstand Kauf", "Verkaufslimit", "Abstand Verkauf",
           "Gebühr im Limit"]],
        hide_index=True, width="stretch",
        column_config={
            "Kurs": st.column_config.NumberColumn("Kurs lokal", format="localized"),
            "Kauflimit": st.column_config.NumberColumn("Kauflimit lokal", format="%.2f",
                                                       help="0 = selbst zu einem Viertel des Kurses kein Kauf."),
            "Abstand Kauf": st.column_config.NumberColumn("Kurs muss … (Kauf)", format="percent",
                                                          help="Negativ = Kurs muss so weit fallen; positiv = heute kaufbar."),
            "Verkaufslimit": st.column_config.NumberColumn("Verkaufslimit lokal", format="%.2f"),
            "Abstand Verkauf": st.column_config.NumberColumn("Kurs muss … (Verkauf)", format="percent"),
            "Gebühr im Limit": st.column_config.NumberColumn("Gebühr im Kauflimit", format="percent"),
        })


def _journal_hinweis(path: str) -> None:
    st.caption(f"Entscheidungsjournal `{journal_path(path).name}`: Jede Berechnung hält ihren Lauf automatisch fest "
               "(pro Tag der letzte), ebenso nach_analyse.py. Der Reiter „Bestand“ wertet die Läufe gegen den ETF aus.")


def _journal_section(res_state: dict, path: str) -> None:
    j = load_journal(journal_path(path))
    if j.empty:
        return
    waehrung = {pos["ticker"]: v["waehrung"] for pos, v in zip(res_state["positions"], res_state["valuations"])}
    start = (pd.Timestamp(str(j["datum"].min())) - pd.Timedelta(days=7)).date().isoformat()   # Puffer für Feiertage
    try:
        roh, ber = _roh_bereinigt(tuple(sorted(waehrung)), start)
    except Exception as e:  # offline / Yahoo geändert
        st.warning(f"Journal: Kurse ab {start} nicht abrufbar ({e}).")
        return
    kurse = kurse_eur_tr(roh, ber, waehrung)
    a = journal_auswertung(j, kurse)
    if a.empty:
        return
    st.markdown(f"##### Entscheidungsjournal · {len(a)} festgehaltene Läufe")
    erst = a.sort_values("Datum").iloc[0]
    k = st.columns(3)
    k[0].metric(f"Ziel-Depot seit {erst['Datum']}", _pct(erst["Ziel-Depot"], True), f"{int(erst['Tage'])} Tage",
                delta_color="off", delta_arrow="off", border=True)
    k[1].metric("Weltmarkt-ETF im selben Zeitraum", _pct(erst["ETF"], True), delta_color="off", delta_arrow="off",
                border=True)
    k[2].metric("Auswahl vs. ETF", _pct(erst["Auswahl vs. ETF"], True), "Aktienteil gegen gleichen ETF-Anteil",
                delta_color="off", delta_arrow="off", border=True)
    laeufe = sorted(a["Datum"].astype(str))
    head, wahl = st.columns([3, 1], vertical_alignment="bottom")
    head.markdown("##### Treffsicherheit je Titel: erwartet gegen tatsächlich")
    datum = wahl.selectbox("Lauf vom", laeufe, index=0, key="pf_treffer_lauf",
                           format_func=lambda d: f"{d[8:10]}.{d[5:7]}.{d[:4]}")
    jt = journal_titel(j, kurse, datum)
    if not jt.empty:
        st.plotly_chart(treffer_chart(jt), width="stretch", config={"displayModeBar": False})
        st.caption("Jeder Punkt ein Titel des gewählten Laufs: rechts = Modell erwartete Vorsprung, oben = lief seitdem "
                   "besser als der ETF. Beide Achsen gelten für denselben Zeitraum: unter einem Jahr seit dem Lauf "
                   "(Erwartung anteilig), ab einem Jahr p. a. Auf der gestrichelten Linie lief ein Titel wie erwartet. Blau: Richtung getroffen, orange: verfehlt; groß = "
                   "hohes Ist- oder Zielgewicht. Nach wenigen Wochen ist das vor allem Rauschen, die Punktwolke sollte "
                   "sich über Monate nach rechts oben/links unten neigen.")
    st.dataframe(a.sort_values("Datum", ascending=False), hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="percent")
                                for c in ["Ziel-Depot", "Ist-Depot", "ETF", "Auswahl vs. ETF"]}
                 | {"Rangkorr. Vorsprung/Überrendite": st.column_config.NumberColumn(format="%.2f")})
    st.caption("Rendite seit dem Schlusskurs des Lauftags in EUR, inklusive Dividenden nach ausländischer "
               "Quellensteuer (ganz abgezogen, da unter dem Sparerpauschbetrag nichts anrechenbar ist: US 15 %, FR 12,8 %, "
               "IT 26 % …; der ETF thesauriert und trägt seine Quellensteuer selbst), vor deutscher Steuer, Cash mit 0 %. "
               "Mehrere Läufe an einem Tag: der letzte zählt. Rangkorrelation > 0: Titel mit größerem Alpha liefen tatsächlich besser als der ETF. "
               "Aussagekräftig erst nach Monaten und vielen Läufen.")


def _risk_section(res) -> None:
    if res.stress is None:
        st.caption("Stresstest und Risikobeitrag gibt es nur im Faktor-Modus (gemeinsame Zins-, Branchen- und Marktschocks).")
        return
    st.markdown("##### Stresstest: Median-Depotwert, wenn …")
    st.dataframe(res.stress, hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="euro")
                                for c in ["Ist €", "Ist Δ €", "Ziel €", "Ziel Δ €"]})
    st.caption("Szenarien aus der Simulation selbst: die 5 % der Welten mit dem stärksten Zinsanstieg, Marktrückgang "
               "oder Branchenfehler des Modells. Δ = Abstand zum Median aller Welten.")
    st.markdown("##### Wer trägt den Verlust im schlechtesten 5-%-Fall?")
    st.plotly_chart(risk_contribution_chart(res.table), width="stretch", config={"displayModeBar": False})
    st.caption("Beitrag je Gruppe zum mittleren Verlust in den schlechtesten 5 % der Welten, relativ zu Cash "
               "(Euler-Zerlegung des Expected Shortfall, Summe = Verlust des Depots). Je Titel in der Tabelle „Bewertungen“.")


def _b(key: str, fmt: str = "percent", progress_max: float | None = None):
    """Spaltenformat aus dem Glossar: gleicher Name und Hilfetext auf der ganzen Seite."""
    name, hilfe = BEGRIFFE[key]
    if progress_max is not None:
        return st.column_config.ProgressColumn(name, min_value=0.0, max_value=progress_max, format=fmt, help=hilfe)
    return st.column_config.NumberColumn(name, format=fmt, help=hilfe)


def _kopf_mit_schalter(titel: str, key: str) -> bool:
    """Überschrift links, Schalter „Alle Spalten“ rechts in derselben Zeile."""
    head, tog = st.columns([4, 1], vertical_alignment="bottom")
    head.markdown(f"##### {titel}")
    return tog.toggle("Alle Spalten", key=key, help="Zeigt auch Prüfkennzahlen (IRR, β, Risiko, Multiples, Ergebnis-Details).")


_KERN_BEWERTUNG = ["Firma", "Kurs €", "Wert P50 €", "Upside P50", "Rendite p. a.", "Vorsprung p. a.", "P(Wert>Kurs)",
                   "Ist-Gewicht", "Ziel-Gewicht", "Alter (Tage)"]


def _valuations_table(t: pd.DataFrame, ages: dict) -> None:
    v = t[t["Firma"] != _CASH].copy()
    v["Alter (Tage)"] = v["Firma"].map(ages)
    v = v[["Firma", "Stand", "Alter (Tage)", "Kurs €", "Wert P50 €", "Upside P50", "EV/EBITDA", "Faktor ×", "P(Wert>Kurs)",
           "IRR P50", "IRR EK", "D/E", "Rendite p. a.", "Beta", "Hürde p. a.", "Vorsprung p. a.", "Restrisiko p. a.",
           "E[R] Horizont", "Vola p. a.", "Gruppe",
           "Ist-Gewicht", "Ziel-Gewicht", "P5-Beitrag Ziel €"]]
    v = v.sort_values(["Ziel-Gewicht", "Vorsprung p. a."], ascending=False)
    alle = _kopf_mit_schalter(f"Alle Bewertungen · {len(v)} Titel", "pf_bew_alle")
    st.dataframe(
        v, hide_index=True, width="stretch", column_order=None if alle else _KERN_BEWERTUNG,
        column_config={
            "Firma": st.column_config.TextColumn(width="medium"),
            "Kurs €": st.column_config.NumberColumn(format="euro"),
            "Wert P50 €": _b("fair", "euro"),
            "Upside P50": _b("potenzial"),
            "Alter (Tage)": st.column_config.NumberColumn("Datenstand vor (Tagen)", format="%d",
                                                          help="Tage seit dem Bilanzstichtag der Bewertung (nicht seit "
                                                               "dem Rechendatum; Massen-Neubewertungen setzen das neu)."),
            "EV/EBITDA": st.column_config.NumberColumn("EV/EBITDA (Markt)", format="localized"),
            "Faktor ×": st.column_config.NumberColumn("Value-Korrektur", format="localized",
                                                      help="Multiplikator auf den Modellwert (Regler s)."),
            "P(Wert>Kurs)": _b("p_wert", progress_max=1.0),
            "IRR P50": st.column_config.NumberColumn("IRR (Unternehmen)", format="percent",
                                                     help="Implizite Rendite der Cashflows zum Kurs, Median (Faktor-Modus)."),
            "IRR EK": st.column_config.NumberColumn("IRR Eigenkapital", format="percent",
                                                    help="Mit Hebel D/E zum Markt: r + D/E · (r − Fremdkapitalkosten)."),
            "D/E": st.column_config.NumberColumn("Hebel D/E", format="localized"),
            "Rendite p. a.": _b("rendite"),
            "Beta": st.column_config.NumberColumn("β", format="localized",
                                                  help="Regression auf MSCI World (EUR, Wochen, 3 J.), Vasicek-geschrumpft."),
            "Hürde p. a.": _b("messlatte"),
            "Vorsprung p. a.": _b("alpha"),
            "Restrisiko p. a.": st.column_config.NumberColumn("Restrisiko p. a.", format="percent",
                                                              help="Titelspezifische Vola (Residuen der Regression)."),
            "E[R] Horizont": st.column_config.NumberColumn("Erwartet gesamt (Horizont, Mittel)", format="percent"),
            "Vola p. a.": st.column_config.NumberColumn(format="percent"),
            "Ist-Gewicht": _b("ist"),
            "Ziel-Gewicht": _b("ziel", progress_max=0.35),
            "P5-Beitrag Ziel €": st.column_config.NumberColumn("Risikobeitrag P5 (Ziel)", format="euro",
                                                               help="Beitrag zum Verlust in den schlechtesten 5 % der "
                                                                    "Welten (negativ = Verlust), relativ zu Cash."),
        })


# ── Seite ─────────────────────────────────────────────────────────────────────────────────

def _work_queue_section(t: pd.DataFrame, positions: list[dict], datenstand: dict, total: float) -> None:
    q = work_queue(t, positions, datenstand, total)
    if q.empty:
        st.success("Alle Bewertungen mit Gewicht sind aktuell.", icon=":material/task_alt:")
        return
    st.markdown(f"##### Bewertung nachziehen · {len(q)} Titel")
    st.dataframe(q, hide_index=True, width="stretch", column_config={
        "Firma": st.column_config.TextColumn(width="medium"),
        "Datenstand": st.column_config.TextColumn("Datenstand (Bilanzstichtag)"),
        "Gewicht": st.column_config.NumberColumn("Gewicht (Ist/Ziel, max.)", format="percent"),
        "Betrag €": st.column_config.NumberColumn("Betroffen €", format="euro"),
        "Aktion": st.column_config.TextColumn(width="large"),
    })
    st.caption(f"Titel mit Ist- oder Zielgewicht > 0: zuerst offene Quartals-/Jahresmeldungen (termine.csv) über eine "
               f"spätere Periode als den Datenstand der Bewertung (mehr als {QUARTAL_TAGE} Tage nach dem "
               f"Bilanzstichtag), dann Datenstand älter als {ALT_TAGE} Tage; je Gruppe nach Betrag sortiert. "
               "Nach dem Update den Termin in termine.csv auf „erledigt“ setzen.")


def _bestand_tab(t: pd.DataFrame, positions: list[dict], cash: float, topf: float, transaktionen: list[dict],
                 datenstand: dict) -> None:
    held, new, tot = holdings(t, positions, cash, transaktionen=transaktionen)
    k = st.columns(3)   # Depotwert und Cash stehen schon in der Kopfzeile
    if transaktionen and "ergebnis" in tot:
        k[0].metric("Ergebnis gesamt", _eur(tot["ergebnis"]), f"offen {_eur(tot['gewinn'])}",
                    delta_color="off", delta_arrow="off", border=True,
                    help=f"Offen {_eur(tot['gewinn'])} + realisiert {_eur(tot['realisiert'])} + Dividenden "
                         f"{_eur(tot['dividenden'])}. Vor Steuern; Gebühren stecken in Einstand und Erlös "
                         "(Trade Republic weist sie so aus).")
    elif tot.get("einstand"):
        k[0].metric("Gewinn/Verlust seit Kauf", _eur(tot["gewinn"]), _pct(tot["gewinn_pct"], True), border=True)
    else:
        k[0].metric("Gewinn/Verlust seit Kauf", "–", "Einstand fehlt", delta_color="off", delta_arrow="off", border=True)
    k[1].metric("Alpha des Bestands", _pct(tot.get("alpha_gewichtet", float("nan")), True),
                "p. a., wertgewichtet", delta_color="off", delta_arrow="off", border=True,
                help=BEGRIFFE["alpha"][1] + " Gewichtet mit dem heutigen Wert der Positionen.")
    k[2].metric("Aktienverlusttopf", _eur(topf), f"{tot.get('n', 0)} Positionen", delta_color="off", delta_arrow="off",
                border=True, help="Verrechnet Gewinne aus Aktienverkäufen (Stand Bank).")
    _work_queue_section(t, positions, datenstand, tot["gesamt"])
    if held.empty:
        st.info("Noch keine Positionen mit Stückzahl > 0 – im Reiter „Depot“ eintragen.", icon="ℹ️")
    else:
        st.markdown(f"##### Gewinn und Verlust je Position · {_eur(held['Gewinn €'].sum())}")
        bewegt = held[(held["Gewinn €"].abs() >= 1) | held["Gewinn €"].isna()]
        if not bewegt.empty:
            st.plotly_chart(holdings_chart(bewegt), width="stretch", config={"displayModeBar": False})
        rest = len(held) - len(bewegt)
        st.caption("Seit Kauf, in € (Text: in % vom Einstand). Blau Gewinn, orange Verlust, grau ohne Einstand."
                   + (f" {rest} Positionen mit weniger als 1 € Bewegung nur in der Tabelle." if rest else ""))
        cfg = {
            "Firma": st.column_config.TextColumn(width="medium"),
            "Stück": st.column_config.NumberColumn(format="localized"),
            "Kurs €": st.column_config.NumberColumn(format="euro"),
            "Wert €": st.column_config.NumberColumn(format="euro"),
            "Gewicht": st.column_config.NumberColumn(format="percent"),
            "Einstand €": st.column_config.NumberColumn(format="euro"),
            "Gewinn €": st.column_config.NumberColumn(format="euro"),
            "Gewinn %": st.column_config.NumberColumn(format="percent"),
            "Haltedauer (Tage)": st.column_config.NumberColumn("Gehalten (Tage)", format="%d"),
            "Realisiert €": st.column_config.NumberColumn(format="euro"),
            "Dividenden €": st.column_config.NumberColumn(format="euro"),
            "Ergebnis gesamt €": st.column_config.NumberColumn("Ergebnis gesamt", format="euro"),
            "Fairer Wert €": _b("fair", "euro"),
            "Potenzial": _b("potenzial"),
            "Rendite p. a.": _b("rendite"),
            "Beta": st.column_config.NumberColumn("β", format="localized"),
            "Alpha p. a.": _b("alpha"),
            "Ziel-Gewicht": _b("ziel", progress_max=0.35),
            "These": st.column_config.TextColumn(width="large"),
        }
        alle = _kopf_mit_schalter(f"Positionen · {len(held)}", "pf_bestand_alle")
        kern = ["Firma", "Wert €", "Gewicht", "Gewinn €", "Gewinn %", "Fairer Wert €", "Potenzial", "Alpha p. a.",
                "Ziel-Gewicht", "Aktion", "Nächster Termin"]
        st.dataframe(held.drop(columns=["Ticker"]), hide_index=True, width="stretch", column_config=cfg,
                     column_order=None if alle else kern)
        if tot.get("ohne_einstand"):
            st.caption("Einstand fehlt für: " + ", ".join(tot["ohne_einstand"]) + " (Reiter „Depot“).")
    if not new.empty:
        st.markdown(f"##### Neu ins Depot · {len(new)} Titel")
        st.dataframe(new[["Firma", "Kurs €", "Fairer Wert €", "Potenzial", "Alpha p. a.", "Ziel-Gewicht",
                          "Aktion", "Nächster Termin", "These"]],
                     hide_index=True, width="stretch", column_config=cfg)
    closed = closed_positions(positions, transaktionen)
    if not closed.empty:
        st.markdown(f"##### Abgeschlossene Positionen · {_eur(closed['Ergebnis €'].sum(), 2)}")
        money = {c: st.column_config.NumberColumn(format="euro" if c in ("Realisiert €", "Ergebnis €") else "euro")
                 for c in ["Investiert €", "Erlös €", "Realisiert €", "Dividenden €", "Ergebnis €"]}
        st.dataframe(closed.drop(columns=["Ticker"]), hide_index=True, width="stretch",
                     column_config={**money, "Ergebnis %": st.column_config.NumberColumn(format="percent")})
    for w in tot.get("warnungen", []):
        st.warning(w, icon="⚠️")
    st.caption("Gewinn offen = (Kurs − Einstand inkl. Gebühr) × Stück. Ergebnis gesamt = offen + realisiert (FIFO) "
               "+ Dividenden, vor Steuern. Aktion aus der Optimierung (Reiter "
               "„Orders“). Termine und These aus der Research-Ablage (SOTP-Research: termine.csv, Firmen/<Ticker>.md).")


def _entwicklung_tab(transaktionen: list[dict], positions: list[dict]) -> None:
    """Depotverlauf aus dem Transaktionsbuch gegen dieselben Käufe im Weltmarkt-ETF; braucht keinen Optimierungslauf."""
    tx = [t for t in transaktionen if t.get("datum") and t.get("ticker")]
    if not tx:
        st.info("Noch keine Transaktionen – der Verlauf entsteht aus dem Transaktionsbuch im Reiter „Depot“.",
                icon=":material/info:")
        return
    tickers = tuple(sorted({str(t["ticker"]) for t in tx}))
    try:
        roh, ber = _roh_bereinigt(tickers, min(str(t["datum"]) for t in tx))
        kurse = kurse_je_stueck(roh, list(tickers))
        v = depot_verlauf(tx, kurse, ber[MARKET_TICKER])
        werte, fluss = werte_je_titel(tx, kurse)
    except Exception as e:   # yfinance offline/geändert: Rest der Seite soll laufen
        st.info(f"Kursverlauf gerade nicht abrufbar ({type(e).__name__}). Später erneut versuchen.", icon=":material/cloud_off:")
        return
    if v.empty:
        st.info("Für die Transaktionen liegen noch keine Kurse vor.", icon=":material/info:")
        return
    fehlt = [t for t in tickers if t not in kurse or kurse[t].dropna().empty]
    if fehlt:
        st.warning("Ohne Kursverlauf (zählt als 0 € im Depot): " + ", ".join(fehlt), icon="⚠️")
    z, gg = v.iloc[-1], geldgewichtet(v)
    k = st.columns(5)
    k[0].metric("Ergebnis seit Start", _eur(z["Depot €"] - z["Netto investiert €"]),
                f"auf {_eur(z['Netto investiert €'])} netto investiert", delta_color="off", delta_arrow="off", border=True,
                help="Depotwert heute − (Käufe inkl. Gebühren − Verkaufserlöse − gebuchte Dividenden). Ohne Cash.")
    k[1].metric("Gegen ETF bei gleichen Käufen", _eur(z["Depot €"] - z["ETF gleiche Käufe €"]),
                f"ETF wäre {_eur(z['ETF gleiche Käufe €'])}", delta_color="off", delta_arrow="off", border=True,
                help="Jeder Kauf und Verkauf zum selben Betrag am selben Tag im Weltmarkt-ETF (EUNL, thesaurierend). "
                     "Positiv = die Auswahl hat in € mehr gebracht als die Messlatte.")
    k[2].metric("Rendite geldgewichtet", _pct(gg["Depot"], True), f"im ETF {_pct(gg['ETF'], True)}",
                delta_color="off", delta_arrow="off", border=True,
                help="Ergebnis € / im Schnitt gebundenes Kapital (Modified Dietz über den ganzen Zeitraum): Was dein "
                     "Geld gebracht hat. Jede Phase wiegt so viel, wie Geld drinsteckte. Bewusst nicht p. a.")
    k[3].metric("Rendite zeitgewichtet (TWR)", _pct(z["Depot %"], True), f"im ETF {_pct(z['ETF %'], True)}",
                delta_color="off", delta_arrow="off", border=True,
                help="Kumuliert seit dem ersten Kauf, jeder Tag gleich gewichtet, egal wie viel Geld drin war "
                     "(Modified Dietz je Tag, verkettet): misst die Auswahl unabhängig von Zeitpunkt und Höhe der "
                     "Einzahlungen. Der kleine Anfangsbestand wiegt so viel wie der heutige. Bewusst nicht p. a. "
                     "„im ETF“: dieselbe Rechnung auf dasselbe Geld an denselben Tagen im ETF.")
    tief = v["Rückgang vom Hoch €"].idxmin()   # nach € ranken: in % dominierte sonst wieder die 30-€-Phase
    k[4].metric("Größter Rückgang", _eur(v.loc[tief, "Rückgang vom Hoch €"]),
                f"{_pct(v.loc[tief, 'Rückgang vom Hoch'])} am {tief:%d.%m.}", delta_color="off", delta_arrow="off",
                border=True, help="Geldgewichtet: größter Abstand des Ergebnisses in € zu seinem bisherigen Hoch; "
                                  "% bezogen auf das bis dahin höchste netto eingesetzte Geld.")
    st.markdown(f"##### Depotwert gegen dieselben Käufe im ETF · seit {v.index[0]:%d.%m.%Y}")
    st.plotly_chart(verlauf_chart(v), width="stretch", config={"displayModeBar": False})
    st.caption("Nur der Aktienteil: Cash hat keine Historie im Depot. Grau gestrichelt: Was dasselbe Geld zu denselben "
               "Tagen im Weltmarkt-ETF wert wäre. Hellgraue Stufen: Netto investiert (Käufe − Verkäufe). Unten: Rückgang "
               "des Ergebnisses vom bisherigen Hoch in € (geldgewichtet), % beim Darüberfahren.")
    st.markdown("##### Ergebnis in €: Depot gegen dasselbe Geld im ETF")
    st.plotly_chart(ergebnis_chart(v), width="stretch", config={"displayModeBar": False})
    st.caption("Was jeder Kauf und Verkauf gebracht hätte, wenn dasselbe Geld am selben Tag in den Weltmarkt-ETF "
               "(EUNL) gegangen wäre; Abstand der Linien = Gewinn oder Kosten deiner Auswahl. Kurse: Yahoo-Schlusskurse in EUR (US-Titel US-Schluss ÷ EURUSD), ohne "
               "Dividenden; gebuchte Dividenden zählen als Rückfluss. Heute kann um den Abstand zum Trade-Republic-Kurs "
               "vom Reiter „Bestand“ abweichen.")
    namen = {p["ticker"]: p["firma"] for p in positions}
    b = beitrag_je_titel(werte, fluss)
    st.markdown(f"##### Wer hat das Ergebnis gemacht? · {_eur(float(b.sum()))}")
    st.plotly_chart(beitrag_chart(b, namen), width="stretch", config={"displayModeBar": False})
    st.caption("Ergebnis je Titel seit dem ersten Kauf in €: Wert heute − Käufe + Verkaufserlöse (+ gebuchte "
               "Dividenden), auch für verkaufte Titel. Blau Gewinn, orange Verlust, grau die Summe = Ergebnis oben.")
    w = gewichte_verlauf(werte, {p["ticker"]: p.get("gruppe") or "" for p in positions})
    if not w.empty:
        st.markdown("##### Gewicht je Gruppe im Zeitverlauf")
        st.plotly_chart(gewichte_chart(w), width="stretch", config={"displayModeBar": False})
        st.caption("Anteil jeder Gruppe am Aktiendepot (ohne Cash) an jedem Handelstag, Farben wie die Gruppen-Rechtecke. "
                   "Sprünge = Käufe/Verkäufe, schleichende Verschiebung = Kursbewegung.")


def render_portfolio(container) -> None:
    with container:
        title, file_col = st.columns([4, 1], vertical_alignment="bottom")
        title_slot = title.empty()      # eyebrow gets the hurdle once the settings are known (_controls_and_kpis)
        page_header("Portfolio-Balancing", eyebrow="Depot", target=title_slot)
        path = str(paths.depot())
        with file_col.popover("Depot-Datei", icon=":material/folder_open:", width="stretch"):
            path = st.text_input("Pfad", path, key="pf_path")
        # Schlüssel (Pfad, mtime): nach_analyse/aufnahme() schreiben depot.json von außen; ohne mtime überschrieb
        # „Depot speichern“ diese Positionen mit dem alten Stand im Session-State.
        mtime = _mtime(path)
        loaded = st.session_state.get("pf_loaded")
        extern = False
        if loaded != (path, mtime):
            try:
                st.session_state.pf_depot = load_depot(path)
            except (OSError, ValueError) as e:  # JSONDecodeError ist ein ValueError
                st.error(f"Depot-Datei nicht lesbar: {e}")
                return
            extern = isinstance(loaded, tuple) and loaded[0] == path
            if extern:  # Editoren halten Änderungen als Zeilen-Delta zum alten Stand ⇒ verwerfen, sonst falsche Zeilen
                for k in ("pf_editor", "pf_tx_editor", "pf_folder"):
                    st.session_state.pop(k, None)
                st.warning("depot.json wurde von außen geändert und neu geladen. Ungespeicherte Eingaben im Reiter "
                           "Depot sind verworfen.", icon="🔄")
            st.session_state.pf_loaded = (path, mtime)
        gespeichert = st.session_state.pop("pf_gespeichert", None)
        if gespeichert:  # Editor-Deltas gehören zum alten Stand; nach dem Speichern verwerfen (vor den Widgets)
            for k in ("pf_editor", "pf_tx_editor"):
                st.session_state.pop(k, None)
            st.toast(f"Gespeichert: {gespeichert}", icon="✅")
        depot = st.session_state.pf_depot
        folder0 = st.session_state.get("pf_folder") or depot.get("bewertungen_ordner", "")
        vals = find_valuations(folder0) if folder0 and Path(folder0).is_dir() else {}
        files = {f.name: f for fs in vals.values() for f in fs}

        # Controls and KPIs belong ABOVE the tabs, but the positions come from the "Depot" tab –
        # so reserve the slot first and fill it after the tabs exist.
        head = st.container()
        tabs = st.tabs([":material/inventory_2: Bestand", ":material/show_chart: Entwicklung", ":material/swap_horiz: Orders", ":material/grid_view: Allokation",
                        ":material/query_stats: Bewertungen", ":material/ssid_chart: Risiko", ":material/edit_note: Depot"])
        with tabs[6]:
            positions, cash, folder, topf, transaktionen, etf_stueck = _depot_tab(depot, path, vals, files, extern)
        if not vals:
            head.warning("Keine Bewertungen im Ordner gefunden – Ordner im Reiter „Depot“ prüfen.")
        else:
            with head:
                _controls_and_kpis(tabs, positions, cash, folder, topf, transaktionen, etf_stueck, vals, files,
                                   title_slot, path)
        with tabs[1]:   # zuletzt: der Kursabruf (bis ~1 Min. bei wackligem Netz) soll Kopf und Depot nicht aufhalten
            _entwicklung_tab(transaktionen, positions)


def _controls_and_kpis(tabs, positions, cash, folder, topf, transaktionen, etf_stueck, vals, files, title_slot,
                       path: str) -> None:
    p = _settings()
    page_header("Portfolio-Balancing", target=title_slot,
                eyebrow=f"Depot · {len(positions)} Titel · Messlatte ETF {pct(p.etf)} · "
                        f"Ankertreue κ {f'{p.kappa:g}'.replace('.', ',')} · Alpha-Glaube k {num(p.k_vorsprung, 3)}")
    sig = hashlib.sha1(json.dumps([positions, cash, folder, topf, transaktionen, etf_stueck, p.__dict__],
                                  sort_keys=True, default=str)
                       .encode()).hexdigest()
    res_state = st.session_state.get("pf_result")
    stale = res_state is not None and res_state["sig"] != sig
    c1, c2 = st.columns([1, 3])
    run = c1.button("Zielgewichte berechnen", type="primary", icon=":material/balance:", width="stretch",
                    disabled=not positions)
    if run:
        with st.status("Zielgewichte berechnen …", expanded=True) as status:
            try:
                valuations, ages = [], {}
                paths = [files[pos["datei"]] if pos["datei"] else vals[pos["firma"]][-1] for pos in positions]
                st.write(f"1 · {len(paths)} Bewertungen simulieren (beim ersten Lauf ~1 Min.) …")
                if p.faktor_szenarien:
                    valuations = _simulate_universe(
                        tuple((q["firma"], str(f), q.get("sektor") or None) for q, f in zip(positions, paths)),
                        tuple(f.stat().st_mtime for f in paths))
                else:
                    valuations = [_simulate(str(f), f.stat().st_mtime) for f in paths]
                for pos, val in zip(positions, valuations):
                    try:
                        ages[pos["firma"]] = (date.today() - date.fromisoformat(val.get("bilanzstichtag") or val["stichtag"])).days
                    except ValueError:
                        ages[pos["firma"]] = None
                st.write("2 · Kurse laden (Yahoo) …")
                closes, kurse_zeit = _closes(tuple(sorted({q["ticker"] for q in positions})))
                st.write("3 · Optimieren …")
                res = rebalance(positions, valuations, closes, cash, p, verlusttopf_eur=topf, etf_stueck=etf_stueck)
            except (ValueError, KeyError) as e:
                status.update(label="Berechnung fehlgeschlagen", state="error")
                st.error(str(e))
                return
            status.update(label=f"Berechnet · Kurse von {kurse_zeit:%H:%M}", state="complete", expanded=False)
        st.session_state.pf_result = res_state = {"sig": sig, "res": res, "ages": ages, "p": p, "kurse_zeit": kurse_zeit,
                                                  "positions": positions, "valuations": valuations}
        try:   # Journal automatisch (Nutzerentscheid 04.12.2026); ein Lauf vom selben Tag wird ersetzt
            journal_append(journal_path(path), positions, res, p)
        except OSError as e:
            st.warning(f"Journal nicht geschrieben: {e}", icon="⚠️")
        stale = False

    # Statuszeile erst nach dem Rechnen füllen: Reiter/Aufklappen lösen keinen neuen Lauf aus, sonst fehlte sie
    # bis zur nächsten Eingabe. c2 steht trotzdem neben dem Knopf.
    if st.session_state.get("pf_ungespeichert"):
        c2.warning("Ungespeicherte Änderungen im Reiter „Depot“ – sie zählen schon in der Berechnung, gehen beim "
                   "Schließen aber verloren.", icon=":material/edit_note:")
    if stale:
        c2.warning("Eingaben geändert – das Ergebnis in den Reitern ist veraltet.", icon=":material/history:")
    elif res_state:
        zeit = res_state.get("kurse_zeit")
        alter = int((datetime.now() - zeit).total_seconds() // 60) if zeit else None
        welt = ("Faktor-Szenarien" if p.faktor_szenarien else
                f"p {_pct(p.p_market)}, ρ {num(p.rho_world, 2)}, s {num(p.factor_shrink, 2)}")
        c2.caption((f"Kurse von {zeit:%H:%M} Uhr (vor {alter} Min., Yahoo, deutsche Plätze ≈ 15 Min. verzögert) · "
                    if zeit else "") +
                   f"{welt} · Kelly {num(p.fraction, 2)} · max. {_pct(p.max_w)} je Titel, {_pct(p.group_cap)} je Gruppe")

    if not res_state:
        with tabs[0]:
            st.info("Annahmen prüfen und **Zielgewichte berechnen** klicken. Positionen pflegst du im Reiter „Depot“.",
                    icon=":material/arrow_upward:")
        return

    res, ages, pr = res_state["res"], res_state["ages"], res_state["p"]
    t = res.table
    o = t[(t["Firma"] != _CASH) & (t["Order €"].abs() > 0.5)]
    _kpis(res, int((o["Order €"] > 0).sum()), int((o["Order €"] < 0).sum()),
          float(o["Order €"].abs().sum()), pr.horizon_years)
    if res.warnings:
        with st.expander(f"Hinweise ({len(res.warnings)})", icon=":material/info:"):
            for w in res.warnings:
                st.markdown(f"- {w}")

    with tabs[2]:
        _orders_tab(t, res.steuer)
        st.divider()
        _journal_hinweis(path)
        _trigger_section(res_state)
    with tabs[0]:
        datenstand = {q["firma"]: v.get("bilanzstichtag") or v.get("stichtag", "")
                      for q, v in zip(res_state["positions"], res_state["valuations"])}
        _bestand_tab(t, positions, cash, topf, transaktionen, datenstand)
        _journal_section(res_state, path)
    with tabs[3]:
        st.markdown("##### Nach Gruppe")
        st.plotly_chart(group_treemaps(t), width="stretch", config={"displayModeBar": False})
        st.caption(f"Fläche = Anteil am Depotwert, links heute, rechts nach der Optimierung; Klick auf eine Gruppe vergrößert sie. Jede Gruppe ist auf "
                   f"{_pct(pr.group_cap)} begrenzt (gemeinsamer Branchenfehler), Cash grau.")
        st.markdown("##### Je Titel: von Ist zu Ziel")
        st.plotly_chart(dumbbell_chart(t), width="stretch", config={"displayModeBar": False})
        st.caption("Grauer Punkt = Ist, farbiger Punkt = Ziel (blau aufstocken, orange abbauen). Ziel aus dem robusten "
                   "Kelly (Treynor–Black-Anker) unter Notbremse je Titel und Gruppengrenze; kleine Käufe als Sparplan.")
    with tabs[4]:
        head, tog = st.columns([4, 1], vertical_alignment="bottom")
        alle = tog.toggle("Alle Titel", key="pf_chart_alle",
                          help="Ohne: nur gehaltene oder zum Kauf vorgesehene Titel (Ist oder Ziel > 0).")
        head.markdown("##### Alpha je Titel: Rendite zum Kurs über der Messlatte" if pr.faktor_szenarien
                      else "##### Potenzial je Titel")
        if pr.faktor_szenarien:
            st.plotly_chart(return_chart(t, alle), width="stretch", config={"displayModeBar": False})
            st.caption(f"Alpha = Rendite p. a. zum Kurs (Median über {pr.horizon_years} J., EUR, IRR mit Hebel und "
                       f"Cashflow-Szenarien) minus Messlatte (ETF nach TER, {pct(pr.etf)} für alle). Blau schlägt den ETF, "
                       "orange nicht. Rendite und Messlatte je Titel beim Darüberfahren. Gewicht: Treynor–Black-Anker "
                       "(Alpha / Restrisiko²) im robusten Kelly, dazu Korrelation und Gruppengrenze.")
        else:
            st.plotly_chart(upside_chart(t, alle), width="stretch", config={"displayModeBar": False})
            st.caption(f"Balken: Potenzial (fairer Wert / Kurs − 1). Raute: erwartete Rendite in "
                       f"{pr.horizon_years} Jahren nach Mischung mit p = {_pct(pr.p_market)} „Markt hat recht“ "
                       f"(Marktrendite {_pct(pr.rf + pr.erp)} p. a.).")
        _valuations_table(t, ages)
    with tabs[5]:
        st.markdown(f"##### Depotwert in {pr.horizon_years} Jahren: Ist gegen Ziel")
        st.plotly_chart(wealth_chart(res.wealth_samples, res.wealth_ist, res.wealth_ziel, pr.horizon_years),
                        width="stretch", config={"displayModeBar": False})
        ist, ziel = res.wealth_ist, res.wealth_ziel
        st.dataframe(pd.DataFrame({
            "": ["Ist-Depot", "Ziel-Depot"],
            "P5": [_eur(ist["p5"]), _eur(ziel["p5"])], "Median": [_eur(ist["p50"]), _eur(ziel["p50"])],
            "P95": [_eur(ist["p95"]), _eur(ziel["p95"])], "Mittel": [_eur(ist["mean"]), _eur(ziel["mean"])],
        }), hide_index=True, width="stretch")
        _risk_section(res)
        head, tog = st.columns([4, 1], vertical_alignment="bottom")
        head.markdown("##### Korrelation der Wochenrenditen (EUR, 3 Jahre)")
        alle_k = tog.toggle("Alle Titel", key="pf_corr_alle",
                            help="Ohne: nur Titel mit Ist oder Ziel > 0. Mit allen Titeln wird die Matrix sehr groß.")
        st.plotly_chart(corr_heatmap(res.corr, t, alle_k), width="stretch", config={"displayModeBar": False})
        st.caption("Blau = laufen gemeinsam, orange = gegenläufig. Nach Gruppe sortiert: Blöcke zeigen gemeinsame "
                   f"Branchenrisiken. Zahlen in den Zellen bis {ZAHLEN_BIS} Titel, sonst beim Darüberfahren.")
