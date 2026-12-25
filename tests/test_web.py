"""Pult (web/): Routen gegen ein Test-Vault (Fixtures in conftest.py)."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from web.app import app


@pytest.fixture(autouse=True)
def _ohne_netz(monkeypatch):
    monkeypatch.setattr("web.app._sprungkurse", lambda: None)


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


import threading
import time

import pandas as pd

from web import lauf_job


def _warte_bis_fertig(sek: float = 5.0) -> None:
    ende = time.time() + sek
    while lauf_job.zustand()["laeuft"] and time.time() < ende:
        time.sleep(0.02)
    assert not lauf_job.zustand()["laeuft"]


def _ergebnis():
    from application.portfolio_service import Params, Result
    t = pd.DataFrame({"Firma": ["A AG", "C AG", "Cash (EUR)"], "Kurs €": [10.0, 20.0, 1.0],
                      "Order €": [300.0, -150.0, -150.0], "Ist-Gewicht": [0.02, 0.02, 0.96],
                      "Ziel-Gewicht": [0.05, 0.01, 0.94]})
    return {"res": Result(table=t, wealth_ist={}, wealth_ziel={}, corr=pd.DataFrame(), warnings=["Testhinweis"]),
            "p": Params(), "positions": [], "valuations": [], "kurse_zeit": __import__("datetime").datetime(2026, 12, 12, 9, 30)}


@pytest.fixture
def gate_stub(monkeypatch):
    tor = threading.Event()

    def stub(depot_path, schritt=lambda s: None):
        schritt("1 · test")
        tor.wait(5)
        return _ergebnis()
    monkeypatch.setattr("web.lauf_job.rechne", stub)
    monkeypatch.setattr("web.lauf_job.kurs_trigger", lambda *a: pd.DataFrame())
    yield tor
    tor.set()
    _warte_bis_fertig()


def test_zweiter_start_abgewiesen(vault, gate_stub):
    c = TestClient(app)
    assert c.post("/orders/lauf").status_code == 200
    assert lauf_job.zustand()["schritt"] == "1 · test" or lauf_job.zustand()["laeuft"]
    assert c.post("/orders/lauf").status_code == 409
    gate_stub.set()
    _warte_bis_fertig()
    html = c.get("/orders").text
    assert "Kaufen" in html and "Verkaufen" in html and "Testhinweis" in html


def test_fehler_gibt_sperre_frei(monkeypatch):
    def kaputt(*a, **k):
        raise ValueError("Keine Bewertung für B AG")
    monkeypatch.setattr("web.lauf_job.rechne", kaputt)
    assert lauf_job.starte("x")
    _warte_bis_fertig()
    assert "B AG" in lauf_job.zustand()["fehler"]
    assert lauf_job.starte("x")
    _warte_bis_fertig()


def test_orders_ohne_lauf(vault, monkeypatch):
    monkeypatch.setitem(lauf_job._z, "ergebnis", None)
    monkeypatch.setitem(lauf_job._z, "fehler", None)
    html = TestClient(app).get("/orders").text
    assert "Neu rechnen" in html and "Noch nicht gerechnet" in html


def test_fehlschlag_verwirft_alte_orders(monkeypatch):
    monkeypatch.setitem(lauf_job._z, "ergebnis", _ergebnis())

    def kaputt(*a, **k):
        raise ValueError("Netz weg")
    monkeypatch.setattr("web.lauf_job.rechne", kaputt)
    assert lauf_job.starte("x")
    _warte_bis_fertig()
    assert lauf_job.zustand()["ergebnis"] is None


def test_bruecke_fehlertext_escaped(vault, monkeypatch):
    def kaputt(*a, **k):
        raise ValueError("<b>feld</b>")
    monkeypatch.setattr("web.app.walk", kaputt)
    r = TestClient(app).get("/firma/A/bruecke", params={"a": "A_2026-08-01.json", "b": "A_2026-11-01.json"})
    assert "&lt;b&gt;" in r.text and "<b>feld" not in r.text


def test_orders_zeigt_journal_fehler(vault, monkeypatch):
    erg = _ergebnis() | {"journal_fehler": "PermissionError: gesperrt"}
    monkeypatch.setitem(lauf_job._z, "ergebnis", erg)
    monkeypatch.setattr("web.lauf_job.kurs_trigger", lambda *a: pd.DataFrame())
    html = TestClient(app).get("/orders").text
    assert "Journal nicht geschrieben" in html and "Kaufen" in html


def test_kein_streamlit_mehr():
    """Das Pult ist die einzige App: kein Python-Modul, Startskript oder Paket nennt Streamlit noch."""
    from pathlib import Path
    dateien = [p for muster in ("*.py", "*.ps1", "*.toml") for p in Path(".").rglob(muster)
               if not {".venv", ".claude", ".superpowers", ".git", "tests"} & set(p.parts)]
    treffer = [str(p) for p in dateien if "streamlit" in p.read_text("utf-8", errors="ignore").lower()]
    assert treffer == []


def test_kursalarme_einmal_im_lauf_nicht_im_seitenaufruf(vault, monkeypatch):
    """kurs_trigger dauert bei ~140 Titeln Minuten: einmal im Hintergrund-Lauf, nie beim Laden von /orders."""
    aufrufe = []
    tor = threading.Event()

    def alarme(*a):
        aufrufe.append(1)
        tor.wait(5)
        return pd.DataFrame([{"Firma": "A AG", "Währung": "EUR", "Kurs": 10.0, "Kauflimit": 9.0, "Abstand Kauf": -0.1,
                              "Verkaufslimit": 14.0, "Abstand Verkauf": 0.4}])
    monkeypatch.setattr("web.lauf_job.rechne", lambda depot_path, schritt=lambda s: None: _ergebnis())
    monkeypatch.setattr("web.lauf_job.kurs_trigger", alarme)
    c = TestClient(app)
    assert c.post("/orders/lauf").status_code == 200
    ende = time.time() + 5
    while not aufrufe and time.time() < ende:
        time.sleep(0.02)
    html = c.get("/orders").text            # Orders stehen schon, Alarme rechnen noch
    assert "Kaufen" in html and "Kursalarme werden berechnet" in html
    tor.set()
    _warte_bis_fertig()
    html = c.get("/orders").text + c.get("/orders").text
    assert "Kauflimit" in html and len(aufrufe) == 1


def test_simulation_weist_alten_rechenkern_aus(vault, stub_sim):
    alt = TestClient(app).get("/firma/A/simulation").text
    p50 = __import__("web.daten", fromlist=["firma"]).firma("A")["jetzt"]["p50"]
    stub_sim.price_per_share = np.full(1000, p50)
    gleich = TestClient(app).get("/firma/A/simulation").text
    stub_sim.price_per_share = np.full(1000, p50 * 1.1)
    neu = TestClient(app).get("/firma/A/simulation").text
    assert "heutigen Rechenkern" not in gleich and "heutigen Rechenkern" in neu and "+10,0" in neu and alt
