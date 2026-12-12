"""Pult: Seite Depot (Formulare mit Konfliktschutz)."""
from __future__ import annotations

from fastapi.testclient import TestClient

from web import pflege
from web.app import app

TX_FORM = {"datum": "2026-12-12", "ticker": "A", "typ": "kauf", "stueck": "1", "kurs_eur": "10,5",
           "betrag_eur": "", "steuer_eur": "", "notiz": "Test"}


def _p(vault):
    return vault / "depot.json"


def _tx(c, vault, **extra):
    return c.post("/depot/transaktion", data={**TX_FORM, **extra, "stand": pflege.stand(_p(vault))},
                  follow_redirects=False)


def test_depot_seite_zeigt_formulare(vault):
    html = TestClient(app).get("/depot").text
    assert "Transaktion erfassen" in html and 'name="stand"' in html and '<option value="A"' in html


def test_transaktion_erfassen_und_loeschen(vault):
    c = TestClient(app)
    r = _tx(c, vault)
    assert r.status_code == 303 and r.headers["location"].startswith("/depot")
    assert pflege.roh(_p(vault))["transaktionen"][0]["kurs_eur"] == 10.5
    r = c.post("/depot/transaktion/0/loeschen", data={"stand": pflege.stand(_p(vault))}, follow_redirects=False)
    assert r.status_code == 303 and pflege.roh(_p(vault))["transaktionen"] == []


def test_doppeltes_absenden_bucht_einmal(vault):
    c = TestClient(app)
    st = pflege.stand(_p(vault))
    assert c.post("/depot/transaktion", data={**TX_FORM, "stand": st}, follow_redirects=False).status_code == 303
    r = c.post("/depot/transaktion", data={**TX_FORM, "stand": st}, follow_redirects=False)
    assert r.status_code == 409 and "inzwischen geändert" in r.text
    assert len(pflege.roh(_p(vault))["transaktionen"]) == 1


def test_ungueltig_422_ohne_schreiben(vault):
    vorher = _p(vault).read_bytes()
    r = _tx(TestClient(app), vault, stueck="-1")
    assert r.status_code == 422 and "nicht negativ" in r.text and 'value="Test"' in r.text
    assert _p(vault).read_bytes() == vorher


def test_bearbeiten_zeile_per_query(vault):
    c = TestClient(app)
    _tx(c, vault)
    html = c.get("/depot?tx=0").text
    assert 'action="/depot/transaktion/0"' in html and 'value="10.5"' in html
    st = pflege.stand(_p(vault))
    r = c.post("/depot/transaktion/0", data={**TX_FORM, "stueck": "3", "stand": st}, follow_redirects=False)
    assert r.status_code == 303 and pflege.roh(_p(vault))["transaktionen"][0]["stueck"] == 3.0


def test_loeschen_fragt_nach(vault):
    c = TestClient(app)
    _tx(c, vault)
    html = c.get("/depot?weg_tx=0").text
    assert "Wirklich löschen?" in html and 'action="/depot/transaktion/0/loeschen"' in html
    assert 'action="/depot/transaktion/0/loeschen"' not in c.get("/depot").text


def test_position_und_konto(vault):
    c = TestClient(app)
    r = c.post("/depot/position", data={"firma": "A AG", "ticker": "D", "stand": pflege.stand(_p(vault))},
               follow_redirects=False)
    assert r.status_code == 303 and pflege.roh(_p(vault))["positionen"][-1]["ticker"] == "D"
    r = c.post("/depot/position/3", data={"firma": "A AG", "ticker": "D", "gruppe": "Auto",
                                          "stand": pflege.stand(_p(vault))}, follow_redirects=False)
    assert r.status_code == 303 and pflege.roh(_p(vault))["positionen"][3]["gruppe"] == "Auto"
    assert "Wirklich löschen?" in c.get("/depot?weg_pos=3").text
    r = c.post("/depot/position/3/loeschen", data={"stand": pflege.stand(_p(vault))}, follow_redirects=False)
    assert r.status_code == 303 and len(pflege.roh(_p(vault))["positionen"]) == 3
    r = c.post("/depot/konto", data={"cash_eur": "2000", "cash_zins_pa": "0.02", "verlusttopf_eur": "0",
                                     "etf_stueck": "0", "bewertungen_ordner": str(vault / "bewertungen"),
                                     "stand": pflege.stand(_p(vault))}, follow_redirects=False)
    assert r.status_code == 303 and pflege.roh(_p(vault))["cash_eur"] == 2000.0


def test_doppelter_ticker_422(vault):
    r = TestClient(app).post("/depot/position", data={"firma": "A AG", "ticker": "A",
                                                       "stand": pflege.stand(_p(vault))})
    assert r.status_code == 422 and "gibt es schon" in r.text


def test_nav_ohne_streamlit(vault):
    html = TestClient(app).get("/").text
    assert 'href="/depot"' in html and 'href="/entwicklung"' in html and 'href="/treffsicherheit"' in html
    assert "Streamlit" not in html
