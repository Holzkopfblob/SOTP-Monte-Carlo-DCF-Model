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
    etf = p.rf + p.erp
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


def test_journal_schreibt_und_wertet_aus(tmp_path):
    positions, valuations, closes = _setup()
    res = rebalance(positions, valuations, closes, 1100.0, Params(max_w=0.6), today=TODAY)
    res.etf_kurs = 100.0
    path = tmp_path / "depot_journal.csv"
    assert journal_append(path, positions, res, Params(), today=TODAY) == 3
    journal_append(path, positions, res, Params(), today=TODAY)                 # zweites Mal: keine zweite Kopfzeile
    j = load_journal(path)
    assert len(j) == 6 and list(j["ticker"][:3]) == ["A", "B", "C"]
    later = res.table.copy()
    later.loc[later["Firma"].isin(["A", "B", "C"]), "Kurs €"] *= 1.10            # alle Titel +10 %
    a = journal_auswertung(j.iloc[:3], later, etf_kurs=105.0, today=date(2026, 12, 14))
    row = a.iloc[0]
    assert row["Tage"] == 30 and row["ETF"] == pytest.approx(0.05)
    zw = j["ziel_w"][:3].sum()
    assert row["Ziel-Depot"] == pytest.approx(0.10 * zw) and row["Auswahl vs. ETF"] == pytest.approx(0.05 * zw)
