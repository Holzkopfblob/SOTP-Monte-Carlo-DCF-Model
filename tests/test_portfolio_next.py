"""Portfolio nächstes Level (30.11.2026): Gebühr, Toleranzband, Kurs-Trigger, Risikobeitrag/Stress, Journal."""
from datetime import date

import numpy as np
import pytest

from application.portfolio_service import (
    Params, journal_append, journal_auswertung, kurs_trigger, load_journal, rebalance,
)
from domain.portfolio import es_beitrag, orders, wealth
from tests.test_portfolio_service import _fake_irr, _setup

TODAY = date(2026, 11, 14)


def test_gebuehr_ueberzieht_das_konto_nie():
    d, _ = orders(np.zeros(2), np.array([10.0, 20.0]), 100.0, np.array([0.5, 0.5]), gebuehr_eur=1.0)
    assert float(d @ np.array([10.0, 20.0])) + 1.0 * (d != 0).sum() <= 100.0 + 1e-9
    d0, _ = orders(np.zeros(2), np.array([10.0, 20.0]), 100.0, np.array([0.5, 0.5]))
    assert float(d0 @ np.array([10.0, 20.0])) == pytest.approx(100.0)       # ohne Gebühr alles investiert


def test_gebuehr_steht_im_cash_und_mindert_das_ziel_vermoegen():
    positions, valuations, closes = _setup()
    ohne = rebalance(positions, valuations, closes, 1100.0, Params(max_w=0.6, gebuehr_eur=0.0), today=TODAY)
    mit = rebalance(positions, valuations, closes, 1100.0, Params(max_w=0.6, gebuehr_eur=1.0), today=TODAY)
    n = int((mit.table["Umsetzung"] == "Order").sum())
    assert mit.gebuehren == pytest.approx(n * 1.0) and n > 0
    cash = mit.table.set_index("Firma").loc["Cash (EUR)", "Order €"]
    orders_eur = mit.table.loc[mit.table["Firma"] != "Cash (EUR)", "Order €"].fillna(0).sum()
    assert cash == pytest.approx(-orders_eur - mit.gebuehren, abs=0.01)
    assert 1100.0 + cash >= -1e-6                                             # Konto nie überzogen
    assert ohne.gebuehren == 0.0


def test_toleranzband_haelt_bestand_knapp_ueber_p50():
    positions, valuations, closes = _setup()
    valuations[0]["p50_neu"] = 97.0                     # A: Kurs 100, 3 % über P50, 9 Stück im Bestand
    p = dict(max_w=0.6, kappa=0.0, min_order_eur=0.0)
    mit = rebalance(positions, valuations, closes, 1100.0, Params(band_abbau=0.05, **p), today=TODAY)
    ohne = rebalance(positions, valuations, closes, 1100.0, Params(band_abbau=0.0, **p), today=TODAY)
    hinweis = lambda res, s: next((w for w in res.warnings if w.startswith(s)), "")
    assert "A" in hinweis(mit, "Im Toleranzband") and "A" not in hinweis(mit, "Kurs über dem fairen Wert")
    assert "A" in hinweis(ohne, "Kurs über dem fairen Wert")
    t = mit.table.set_index("Firma")
    assert t.loc["A", "Ziel-Gewicht"] <= t.loc["A", "Ist-Gewicht"] + 1e-9     # halten oder abbauen, kein Zukauf
    positions[0]["stueck"] = 0.0                                              # ohne Bestand: harte Kante
    leer = rebalance(positions, valuations, closes, 1100.0, Params(band_abbau=0.05, **p), today=TODAY)
    assert leer.table.set_index("Firma").loc["A", "Ziel-Gewicht"] == 0.0


def test_kauflimit_ist_der_kurs_mit_vorsprung_null(monkeypatch):
    """Fake-IRR: Halte-Rendite = Wert/Kurs − 1 ⇒ Median p. a. (P50/x)^(1/h) − 1. Mit k = 1, ohne Kosten liegt die
    Kaufgrenze bei P50 / (1 + ETF)^h; Verkaufsgrenze des Bestands A dort plus Gebühr / Positionswert."""
    positions, valuations, closes = _setup()
    for v in valuations:
        v.update(schock={}, results=v["samples"])
    _fake_irr(monkeypatch, {})
    p = Params(horizon_years=10, k_vorsprung=1.0, gebuehr_eur=0.0, sigma_idio_5j=0.0, tau_branche=0.0, sigma_zins=0.0)
    res = rebalance(positions, valuations, closes, 1100.0, p, today=TODAY)
    trig = kurs_trigger(positions, valuations, res.table, p).set_index("Firma")
    etf = p.etf
    for name, v in zip("ABC", valuations):
        p50 = float(np.median(v["samples"]))
        assert trig.loc[name, "Kauflimit"] == pytest.approx(min(v["p50_neu"], p50 / (1 + etf) ** 10), rel=2e-3)
    assert trig.loc["A", "Bestand"] and np.isnan(trig.loc["B", "Verkaufslimit"])
    p50_a = float(np.median(valuations[0]["samples"]))
    assert trig.loc["A", "Verkaufslimit"] == pytest.approx(min(valuations[0]["p50_neu"] * 1.05, p50_a / (1 + etf) ** 10),
                                                           rel=2e-3)
    # Gebühr 1 € auf eine Mindestorder 100 € senkt das Kauflimit
    p_f = Params(**{**p.__dict__, "gebuehr_eur": 1.0})
    assert (kurs_trigger(positions, valuations, res.table, p_f)["Kauflimit"]
            <= trig["Kauflimit"].to_numpy() + 1e-9).all()


def test_kurs_bei_rueckt_vom_unbrauchbaren_unteren_rand_ab():
    """Unter 30 % des Kurses IRR am Rand (NaN, Nettokasse > Börsenwert) ⇒ Suche startet näher am Kurs (MBG 30.11.)."""
    from application.portfolio_service import _kurs_bei
    m = lambda x: float("nan") if x < 30 else 0.10 - 0.05 * np.log(x / 100)   # m(100) = 10 %, fällt mit dem Kurs
    x = _kurs_bei(0.12, m, px0=100.0)
    assert x == pytest.approx(100 * np.exp(-0.4), rel=1e-3)


def test_es_beitrag_summiert_zum_shortfall():
    R = np.random.default_rng(1).lognormal(0.0, 0.4, (20_000, 3)) - 1
    w = np.array([0.3, 0.5, 0.1])
    W = wealth(R, w, 0.02)
    es = W[W <= np.quantile(W, 0.05)].mean() - 1.02
    assert es_beitrag(R, w, 0.02).sum() == pytest.approx(es)


def test_stress_nur_im_faktor_modus(monkeypatch):
    positions, valuations, closes = _setup()
    assert rebalance(positions, valuations, closes, 1100.0, Params(), today=TODAY).stress is None
    for v in valuations:
        v.update(schock={"sektor": "Telko"}, results=v["samples"])
    _fake_irr(monkeypatch, {})
    positions[1]["sektor"] = "Telko"
    s = rebalance(positions, valuations, closes, 1100.0, Params(horizon_years=10), today=TODAY).stress
    assert s["Szenario"].str.startswith("Zinsen").any() and s["Szenario"].str.contains("Telko").any()


def _seite():
    import streamlit as st

    import presentation.pages.portfolio as pf
    from domain.beta import MARKET_TICKER
    from tests.test_portfolio_service import _setup

    def universe(items, mtimes):
        _, valuations, _ = _setup()
        for v in valuations:
            v.update(schock={"sektor": "Telko"}, results=v["samples"])
        return valuations

    def closes(tickers):
        _, _, c = _setup()
        c[MARKET_TICKER] = c["B"]
        return c
    pf._bund = lambda: (0.03, "test")
    pf._treasury = lambda: (0.045, "test")
    pf._jgb = lambda: (0.018, "test")
    pf._erp = lambda: (0.0441, "2026-11-01", True)
    pf._simulate_universe = universe
    pf._closes = lambda tickers: (closes(tickers), __import__("datetime").datetime(2026, 12, 2, 14, 30))
    pf._roh_bereinigt = lambda tickers, start: (closes(tickers), closes(tickers))
    pf.labor_parameter = lambda: {}
    pf.render_portfolio(st.container())


def test_seite_trigger_journal_stress_ende_zu_ende(tmp_path, monkeypatch):
    import json

    from streamlit.testing.v1 import AppTest
    bew = tmp_path / "bewertungen"
    bew.mkdir()
    for f in "ABC":
        (bew / f"{f}_2026-11-10.json").write_text(json.dumps(
            {"metadata": {"company": f, "stichtag": "2026-11-10"}, "ergebnis": {"preis_je_aktie": {"p50": 1.0}}}))
    depot = tmp_path / "depot.json"
    depot.write_text(json.dumps({"bewertungen_ordner": str(bew), "cash_eur": 1100.0, "positionen": [
        {"firma": f, "ticker": f, "stueck": s, "datei": "", "einstand_eur": None, "kaufdatum": "", "gruppe": "",
         "sektor": "Telko"}
        for f, s in (("A", 9.0), ("B", 0.0), ("C", 0.0))],
        "transaktionen": [{"datum": "2026-11-03", "ticker": "A", "typ": "kauf", "stueck": 9.0, "kurs_eur": 100.0,
                           "betrag_eur": None, "steuer_eur": None, "notiz": ""}]}))
    monkeypatch.setenv("SOTP_DEPOT", str(depot))
    _fake_irr(monkeypatch, {})
    at = AppTest.from_function(_seite, default_timeout=120)
    at.run()
    assert not at.exception, at.exception
    assert any(m.label == "Gegen ETF bei gleichen Käufen" for m in at.metric)       # Reiter Entwicklung ohne Lauf
    assert any("Wer hat das Ergebnis gemacht" in m.value for m in at.markdown)
    assert any("Gewicht je Gruppe im Zeitverlauf" in m.value for m in at.markdown)
    next(b for b in at.button if "Zielgewichte" in b.label).click()
    at.run()
    assert not at.exception, at.exception
    assert any("Zinsen steigen" in str(df.value) for df in at.dataframe)           # Stresstest im Reiter Risiko
    assert (any("aktuell" in s.value for s in at.success)                           # Arbeitsliste im Reiter Bestand
            or any("Bewertung nachziehen" in m.value for m in at.markdown))
    assert (tmp_path / "depot_journal.csv").exists()                              # Journal automatisch beim Berechnen
    at.run()                                                                        # Folgelauf liest das Journal
    assert any("Treffsicherheit je Titel" in m.value for m in at.markdown), [m.value for m in at.markdown]
    next(b for b in at.button if "Kurs-Trigger" in b.label).click()
    at.run()
    assert not at.exception, at.exception
    assert any("Kauflimit" in df.value.columns for df in at.dataframe)
    assert any("Entscheidungsjournal" in m.value for m in at.markdown)


def test_journal_schreibt_und_wertet_aus(tmp_path):
    positions, valuations, closes = _setup()
    res = rebalance(positions, valuations, closes, 1100.0, Params(max_w=0.6), today=TODAY)
    res.etf_kurs = 100.0
    path = tmp_path / "depot_journal.csv"
    assert journal_append(path, positions, res, Params(), today=TODAY) == 3
    journal_append(path, positions, res, Params(), today=date(2026, 11, 13))   # Vortag bleibt stehen
    journal_append(path, positions, res, Params(), today=TODAY)                 # selber Tag: ersetzt, keine Dublette
    j = load_journal(path)
    assert len(j) == 6 and sorted(j["datum"].unique()) == ["2026-11-13", TODAY.isoformat()]
    j = j[j["datum"] == TODAY.isoformat()]
    assert list(j["ticker"]) == ["A", "B", "C"]
    # Bereinigte Reihen: Kurs +6 % plus Dividende 4 % ⇒ Total Return +10 %; der rohe Kurs allein gäbe nur +6 %
    import pandas as pd
    idx = pd.to_datetime(["2026-11-13", "2026-11-14", "2026-12-14"])
    kurse = pd.DataFrame({"A": [99.0, 100.0, 110.0], "B": [49.0, 50.0, 55.0], "C": [79.0, 80.0, 88.0],
                          "ETF": [99.0, 100.0, 105.0]}, index=idx)
    a = journal_auswertung(j, kurse, today=date(2026, 12, 14))
    assert len(a) == 1
    row = a.iloc[0]
    assert row["Tage"] == 30 and row["ETF"] == pytest.approx(0.05)
    zw = j["ziel_w"][:3].sum()                                                  # einfach, nicht doppelt gezählt
    assert row["Ziel-Depot"] == pytest.approx(0.10 * zw) and row["Auswahl vs. ETF"] == pytest.approx(0.05 * zw)
    from application.portfolio_service import journal_titel
    jt = journal_titel(j, kurse, TODAY.isoformat())
    assert list(jt["Firma"]) == ["A", "B", "C"] and jt["Überrendite"].to_numpy() == pytest.approx([0.05] * 3)
    assert not jt.attrs["pa"]  # unter einem Jahr: kumuliert, Erwartung anteilig
    assert (jt["Erwartet"].abs() <= j.drop_duplicates("firma", keep="last")["vorsprung_pa"].abs().max()).all()
    # ab einem Jahr: beide Seiten p. a., Aktie und ETF je für sich annualisiert
    lang = pd.DataFrame({"A": [100.0, 121.0], "B": [100.0, 121.0], "C": [100.0, 121.0], "ETF": [100.0, 110.25]},
                        index=pd.to_datetime(["2026-01-01", "2028-01-01"]))  # 2 Jahre: 10 % gegen 5 % p. a.
    alt = journal_titel(j.assign(datum="2026-01-01"), lang, "2026-01-01")
    assert alt.attrs["pa"] and alt["Überrendite"].to_numpy() == pytest.approx([0.05] * 3, abs=1e-3)
    assert alt["Erwartet"].to_numpy() == pytest.approx(j["vorsprung_pa"][:3].to_numpy())


def test_kurse_eur_tr_zieht_quellensteuer_ab_und_rechnet_usd_um():
    """US-Titel, Kurs unverändert, Dividende 4 % am zweiten Tag (bereinigt: Vortag um 4 % tiefer) ⇒ netto 4 % · 0,85."""
    import pandas as pd

    from application.portfolio_service import kurse_eur_tr
    from domain.beta import MARKET_TICKER
    idx = pd.to_datetime(["2026-11-13", "2026-11-14"])
    roh = pd.DataFrame({"X": [110.0, 110.0], "DTE.DE": [20.0, 20.0], "EURUSD=X": [1.1, 1.1],
                        MARKET_TICKER: [100.0, 101.0]}, index=idx)
    ber = roh.copy()
    ber.loc[idx[0], ["X", "DTE.DE"]] = [110.0 / 1.04, 20.0 / 1.04]
    k = kurse_eur_tr(roh, ber, {"X": "USD", "DTE.DE": "EUR", "FEHLT": "EUR"})
    assert list(k.columns) == ["X", "DTE.DE", "ETF"] and k["X"].iloc[-1] == pytest.approx(100.0)
    assert k["X"].iloc[-1] / k["X"].iloc[0] - 1 == pytest.approx(0.04 * 0.85, rel=0.02)    # US 15 % verloren
    assert k["DTE.DE"].iloc[-1] / k["DTE.DE"].iloc[0] - 1 == pytest.approx(0.04)          # DE: Freistellungsauftrag
    assert k["ETF"].iloc[-1] / k["ETF"].iloc[0] - 1 == pytest.approx(0.01)


def test_quellensteuer_nach_sitz_nicht_boersenplatz():
    from application.portfolio_service import quellensteuer
    assert quellensteuer("VZ") == 0.15 and quellensteuer("SAN.PA") == 0.128 and quellensteuer("ENEL.MI") == 0.26
    assert quellensteuer("AIR.PA") == 0.15 and quellensteuer("SHEL") == 0.0 and quellensteuer("RHM.DE") == 0.0
