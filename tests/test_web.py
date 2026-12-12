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
