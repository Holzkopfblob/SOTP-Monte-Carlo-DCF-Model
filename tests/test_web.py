"""Pult (web/): Routen gegen ein Test-Vault (Fixtures in conftest.py)."""
from __future__ import annotations

from fastapi.testclient import TestClient

from web.app import app


def test_static_und_plotly_ausgeliefert():
    c = TestClient(app)
    assert c.get("/static/pult.css").status_code == 200
    assert c.get("/plotly/plotly.min.js").status_code == 200


def test_startseite_zeigt_streifen_und_links(vault):
    html = TestClient(app).get("/").text
    assert "Heute zu tun" in html and 'href="/firma/A"' in html and "Stand 11.12." in html


def test_startseite_ohne_lauf(vault_ohne_journal):
    html = TestClient(app).get("/").text
    assert "Noch kein Lauf" in html and 'href="/orders"' in html and "Heute zu tun" in html


def test_sparks_ohne_netz(vault, monkeypatch):
    def kaputt(*a, **k):
        raise OSError("offline")
    monkeypatch.setattr("web.app.fetch_closes", kaputt)
    assert TestClient(app).get("/teil/sparks").status_code == 200


def test_firmenseite_klein_und_mit_punkt(vault):            # Depot-Ticker "RHM.DE"
    r = TestClient(app).get("/firma/rhm.de")
    assert r.status_code == 200 and "Rheinmetall" in r.text


def test_unbekannter_ticker_404(vault):
    assert TestClient(app).get("/firma/ZZZ").status_code == 404


def test_firma_ohne_bewertung_zeigt_hinweis(vault):          # Position "C AG", keine JSON
    r = TestClient(app).get("/firma/C")
    assert r.status_code == 200 and "Keine Bewertung gefunden" in r.text


def test_firmenseite_zeigt_alle_teile(vault):
    html = TestClient(app).get("/firma/A").text
    for teil in ("Pumpen", "Q3 geprüft", "WACC +1 pp", "Wachstum", "HV", "/firma/A/simulation"):
        assert teil in html, teil


import numpy as np
import pytest
from types import SimpleNamespace


@pytest.fixture
def stub_sim(monkeypatch):
    res = SimpleNamespace(
        price_per_share=np.linspace(5, 15, 1000), base_segment_evs={"Pumpen": 1500.0}, base_corporate_costs_pv=100.0,
        base_net_debt=200.0, base_equity_value=1200.0, base_minority_interests=0.0, base_pension_liabilities=0.0,
        base_non_operating_assets=0.0, base_associate_investments=0.0, base_subsidiary_minorities=0.0,
        segment_ownership={"Pumpen": 1.0})
    monkeypatch.setattr("web.daten.simuliere", lambda pfad, mtime: res)

    def kaputt(*a, **k):
        raise OSError("offline")
    monkeypatch.setattr("web.app.fetch_closes", kaputt)
    return res


def test_simulation_fragment_ohne_netz(vault, stub_sim):
    r = TestClient(app).get("/firma/A/simulation")
    assert r.status_code == 200 and r.text.count("data-fig") == 2 and "Kurse nicht erreichbar" in r.text


def test_simulation_fragment_ohne_bewertung(vault, stub_sim):
    r = TestClient(app).get("/firma/C/simulation")
    assert r.status_code == 200 and "data-fig" not in r.text


def test_bruecke_fragment(vault, monkeypatch):
    gesehen = {}

    def stub_walk(a, b, schritte, **k):
        gesehen.update(a=a["metadata"]["stichtag"], b=b["metadata"]["stichtag"])
        return {"zeilen": [{"schritt": "A auf heutigem Modell", "p50": 11.0, "delta": None},
                           {"schritt": "WACC", "p50": 12.0, "delta": 1.0}], "p50_b": 12.0, "schliesst": True}
    monkeypatch.setattr("web.app.walk", stub_walk)
    r = TestClient(app).get("/firma/A/bruecke", params={"a": "A_2026-08-01.json", "b": "A_2026-11-01.json"})
    assert r.status_code == 200 and "WACC" in r.text
    assert gesehen == {"a": "2026-08-01", "b": "2026-11-01"}


def test_bruecke_fremde_datei_abgewiesen(vault):
    r = TestClient(app).get("/firma/A/bruecke", params={"a": "../depot.json", "b": "A_2026-11-01.json"})
    assert r.status_code == 404
