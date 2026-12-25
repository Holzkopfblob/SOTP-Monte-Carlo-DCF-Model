"""Pult: Seite Treffsicherheit (Kalibrierung + Entscheidungsjournal)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from domain.beta import MARKET_TICKER
from web import daten
from web.app import app


def test_seite_steht_sofort(vault):
    html = TestClient(app).get("/treffsicherheit").text
    assert 'hx-get="/treffsicherheit/kalibrierung"' in html and 'hx-get="/treffsicherheit/kurse"' in html


def test_sammelstand_zaehlt_firmen_einmal_und_ohne_altes_modell(tmp_path):
    import json
    from application.calibration_service import sammelstand
    from presentation.charts.calibration import sammel_chart
    assert sammelstand(tmp_path, "2027-01-10") is None
    (tmp_path / "prognosen").mkdir()
    kopf = "eingefroren;ticker;firma;naechster_termin\n"
    (tmp_path / "prognosen" / "2026-12-25.csv").write_text(kopf + "2026-12-25;A;A AG;2027-01-05\n2026-12-25;B;B AG;2027-02-01\n"
                                                           "2026-12-25;C;C AG;2027-01-08\n", encoding="utf-8")
    (tmp_path / "prognosen" / "2026-12-25_02.csv").write_text(kopf + "2026-12-25;A;A AG;2027-04-05\n", encoding="utf-8")
    for n, f, d in (("a", "A AG", "2026-12-01"), ("b", "B AG", "2026-02-21")):
        (tmp_path / f"{n}.json").write_text(json.dumps({"metadata": {"company": f, "stichtag": d}}), encoding="utf-8")
    (tmp_path / "realisierungen.csv").write_text("firma;datei;ebene;feld;ist_pct\nA;a.json;konzern;marge;1\nA;a.json;konzern;marge;2\n"
                                                 "B;b.json;konzern;marge;3\n", encoding="utf-8")
    s = sammelstand(tmp_path, "2027-01-10")
    assert (s["firmen"], s["belegt"], s["faellig"], s["kommend"], s["urteil_ab"]) == (3, 1, ["C"], {"2027-02-01": ["B"]}, "")
    assert list(sammel_chart(1, s["kommend"], "2027-01-10", 20).data[0].y) == [1, 2]


def test_ohne_realisierungen(vault):
    assert "Noch keine realisierten Werte" in TestClient(app).get("/treffsicherheit/kalibrierung").text


def test_kurse_offline(vault, monkeypatch):
    def kaputt(*a, **k):
        raise OSError("offline")
    monkeypatch.setattr("web.app.fetch_roh_bereinigt", kaputt)
    monkeypatch.setattr("web.app.fetch_closes", kaputt)
    r = TestClient(app).get("/treffsicherheit/kurse")
    assert r.status_code == 200 and "nicht abrufbar" in r.text


def test_journal_mit_kursen(vault, monkeypatch):
    tage = pd.date_range("2026-11-24", "2026-12-12", freq="D")
    kurse = pd.DataFrame({t: np.linspace(1.0, 1.1, len(tage)) for t in ["A", "C", "X", "ETF", MARKET_TICKER]}, index=tage)
    monkeypatch.setattr("web.app.fetch_roh_bereinigt", lambda t, s: (kurse, kurse))
    monkeypatch.setattr("web.app.kurse_eur_tr", lambda roh, ber, w: kurse)
    monkeypatch.setattr("web.app.fetch_closes", lambda t, **k: kurse)
    html = TestClient(app).get("/treffsicherheit/kurse").text
    assert "Entscheidungsjournal" in html and '<option value="2026-12-01"' in html
    html = TestClient(app).get("/treffsicherheit/kurse?lauf=2026-12-11").text
    assert 'value="2026-12-11" selected' in html


def test_waehrungen(vault):
    assert daten.waehrungen({"A": "A AG", "X": "X AG"}) == {"A": "EUR", "X": "EUR"}


def test_lesart():
    ok = pd.DataFrame({"p5": [0.0, 0.0], "p50": [5.0, 5.0], "p95": [10.0, 10.0], "ist_pct": [20.0, -10.0]})
    text = daten.lesart(ok, {"n": 2})
    assert "breiter" in text and "zu wenige Prüfpunkte" in text and "**" not in text


def test_treffsicherheit_zeigt_live_k(vault, tmp_path, monkeypatch):
    import json
    d = tmp_path / "daten"
    d.mkdir()
    monkeypatch.setenv("SOTP_DATA", str(d))
    html = TestClient(app).get("/treffsicherheit").text
    assert "noch kein Live-k-Lauf" in html
    (d / "live_k.json").write_text(json.dumps({
        "k_post": 0.151, "se": 0.08, "lo": 0.02, "hi": 0.28, "k_angewandt": 0.143, "k_labor": 0.143, "tau": 0.1,
        "rho": 0.5, "anwenden": True, "datum": "2027-01-03", "commit": "abc1234",
        "rendite": {"k": 0.9, "var": 1.21, "n": 131, "beitrag": 0.004, "h_mittel": 0.1},
        "prognose": {"delta": 0.012, "var": 0.01, "q": -0.04, "n": 13, "aktiv": True, "beitrag": 0.004}}))
    html = TestClient(app).get("/treffsicherheit").text
    assert "Modellvertrauen k" in html and "0,151" in html and "[0,020; 0,280]" in html
    assert "angewandt 0,143" in html and "131 Intervalle" in html and "13 Firmen" in html and "abc1234" in html
