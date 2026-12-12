"""Pult: Seite Entwicklung (Depot gegen dieselben Käufe im ETF)."""
from __future__ import annotations

import json

import pandas as pd
from fastapi.testclient import TestClient

from domain.beta import MARKET_TICKER
from web.app import app


def _mit_tx(vault):
    p = vault / "depot.json"
    d = json.loads(p.read_text("utf-8"))
    d["transaktionen"] = [{"datum": "2026-12-01", "ticker": "A", "typ": "kauf", "stueck": 2.0, "kurs_eur": 10.0}]
    p.write_text(json.dumps(d), "utf-8")


def test_seite_steht_sofort(vault):
    html = TestClient(app).get("/entwicklung").text
    assert 'hx-get="/entwicklung/teil"' in html and 'aria-current="page"' in html


def test_ohne_transaktionen(vault):
    assert "Noch keine Transaktionen" in TestClient(app).get("/entwicklung/teil").text


def test_offline_hinweis(vault, monkeypatch):
    _mit_tx(vault)

    def kaputt(*a, **k):
        raise OSError("offline")
    monkeypatch.setattr("web.app.fetch_roh_bereinigt", kaputt)
    r = TestClient(app).get("/entwicklung/teil")
    assert r.status_code == 200 and "nicht abrufbar" in r.text


def test_mit_kursen(vault, monkeypatch):
    _mit_tx(vault)
    tage = pd.to_datetime(["2026-12-01", "2026-12-02", "2026-12-03"])
    roh = pd.DataFrame({"A": [10.0, 11.0, 12.0], MARKET_TICKER: [100.0, 101.0, 102.0]}, index=tage)
    monkeypatch.setattr("web.app.fetch_roh_bereinigt", lambda t, s: (roh, roh))
    monkeypatch.setattr("web.app.kurse_je_stueck", lambda r, t: r[[x for x in t if x in r]])
    html = TestClient(app).get("/entwicklung/teil").text
    assert "Ergebnis seit Start" in html and html.count("data-fig") >= 3 and "Gegen ETF" in html


def test_echtes_offline_leere_frames_nicht_gecacht(vault, monkeypatch):
    """yfinance wirft offline nicht, sondern liefert leere Frames; das darf weder als „keine Kurse“ erscheinen
    noch bis zum nächsten Tag im Cache bleiben."""
    from web import app as app_modul
    app_modul._roh_bereinigt.cache_clear()   # Cache ist modulweit; frühere Tests dürfen nicht hineinspielen
    _mit_tx(vault)
    leer = pd.DataFrame(columns=["A", MARKET_TICKER], dtype=float)
    monkeypatch.setattr("web.app.fetch_roh_bereinigt", lambda t, s: (leer, leer))
    r = TestClient(app).get("/entwicklung/teil")
    assert "nicht abrufbar" in r.text
    tage = pd.to_datetime(["2026-12-01", "2026-12-02"])
    roh = pd.DataFrame({"A": [10.0, 11.0], MARKET_TICKER: [100.0, 101.0]}, index=tage)
    monkeypatch.setattr("web.app.fetch_roh_bereinigt", lambda t, s: (roh, roh))
    monkeypatch.setattr("web.app.kurse_je_stueck", lambda r, t: r[[x for x in t if x in r]])
    assert "Ergebnis seit Start" in TestClient(app).get("/entwicklung/teil").text
