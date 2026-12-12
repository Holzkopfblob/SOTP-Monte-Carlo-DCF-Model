"""application/lauf.py: Orders-Rechnung ohne Streamlit (gleiche Regler wie die Portfolio-Seite)."""
from __future__ import annotations

import json
from datetime import datetime

import pandas as pd
import pytest

import application.lauf as lauf
from application.lauf import STANDARD, rechne, standard_params
from application.portfolio_service import Result

MARKT = {"rf": (0.03, ""), "rf_usd": (0.05, ""), "rf_jpy": (0.02, ""), "erp": (0.045, "")}


def test_standard_params_entspricht_reglern():
    p = standard_params(MARKT, 0.025)
    assert (p.kappa, p.fraction, p.max_w, p.group_cap, p.horizon_years) == (0.01, 0.5, 0.35, 0.20, 10)
    assert p.faktor_szenarien and p.rf == 0.03 and p.erp == 0.045 and p.cash_zins == 0.025
    assert (p.p_market, p.factor_shrink, p.rho_world) == (0.0, 0.0, 0.4)   # Faktor-Modus: Altregler ohne Wirkung
    assert p.min_order_eur == STANDARD["min_order"] and p.sparplan_monate == STANDARD["spar_m"]


def _depot(tmp_path, firma: str, mit_bewertung: bool = True):
    bew = tmp_path / "bewertungen"
    bew.mkdir()
    if mit_bewertung:
        (bew / "A_2026-11-01.json").write_text(json.dumps(
            {"metadata": {"company": "A AG", "stichtag": "2026-11-01"}, "ergebnis": {"preis_je_aktie": {"p50": 12.0}}}))
    depot = tmp_path / "depot.json"
    depot.write_text(json.dumps({
        "bewertungen_ordner": str(bew), "cash_eur": 1000.0, "verlusttopf_eur": 50.0, "etf_stueck": 2.0,
        "cash_zins_pa": 0.021,
        "positionen": [{"firma": firma, "ticker": "A", "stueck": 1.0, "datei": "", "sektor": ""}], "transaktionen": []}))
    return depot


def _stubs(monkeypatch, gesehen: dict):
    monkeypatch.setattr(lauf, "marktdaten", lambda: MARKT)
    monkeypatch.setattr(lauf, "simulate_universe", lambda items: [{"stichtag": "2026-11-01"} for _ in items])
    monkeypatch.setattr(lauf, "fetch_closes", lambda tickers: pd.DataFrame())

    def stub_rebalance(positions, valuations, closes, cash, p, **kw):
        gesehen.update(cash=cash, p=p, **kw)
        t = pd.DataFrame({"Firma": ["A AG"], "Kurs €": [10.0], "Wert P50 €": [12.0], "Rendite p. a.": [0.1],
                          "Vorsprung p. a.": [0.02], "Ist-Gewicht": [0.01], "Ziel-Gewicht": [0.05], "Order €": [40.0]})
        return Result(table=t, wealth_ist={}, wealth_ziel={}, corr=pd.DataFrame(), etf_kurs=100.0)
    monkeypatch.setattr(lauf, "rebalance", stub_rebalance)


def test_rechne_schreibt_journal(tmp_path, monkeypatch):
    gesehen: dict = {}
    _stubs(monkeypatch, gesehen)
    schritte: list[str] = []
    out = rechne(_depot(tmp_path, "A AG"), schritt=schritte.append)
    assert (tmp_path / "depot_journal.csv").exists() and out["positions"][0]["firma"] == "A AG"
    assert isinstance(out["kurse_zeit"], datetime) and len(schritte) == 3
    assert (gesehen["cash"], gesehen["verlusttopf_eur"], gesehen["etf_stueck"]) == (1000.0, 50.0, 2.0)
    assert gesehen["p"].cash_zins == 0.021


def test_rechne_ohne_bewertung_meldet_firma(tmp_path, monkeypatch):
    _stubs(monkeypatch, {})
    with pytest.raises(ValueError, match="B AG"):
        rechne(_depot(tmp_path, "B AG", mit_bewertung=False))


def test_gesperrtes_journal_behaelt_ergebnis(tmp_path, monkeypatch):
    _stubs(monkeypatch, {})

    def gesperrt(*a, **k):
        raise PermissionError("depot_journal.csv ist in Excel geöffnet")
    monkeypatch.setattr(lauf, "journal_append", gesperrt)
    out = rechne(_depot(tmp_path, "A AG"))
    assert out["res"] is not None and "Excel" in out["journal_fehler"]
