"""Live-k (Spec docs/superpowers/specs/2026-12-14-live-k-design.md)."""
from datetime import date

import numpy as np
import pandas as pd
import pytest

from application.live_k import intervalle, rendite_kanal, sigma_x

TAGE = pd.bdate_range("2026-12-04", "2027-01-29")


@pytest.fixture
def journal():
    return pd.DataFrame({"datum": [d.date().isoformat() for d in TAGE], "firma": "A", "ticker": "A",
                         "vorsprung_pa": 0.05})


@pytest.fixture
def kurse():
    i = np.arange(len(TAGE))
    return pd.DataFrame({"A": np.exp(0.002 * i), "ETF": np.exp(0.001 * i)}, index=TAGE)


def test_intervalle_folgen_aufeinander_und_letzte_des_tages_zaehlt(journal, kurse):
    b = pd.DataFrame({"firma": ["A"] * 3, "ticker": ["A"] * 3, "stichtag": ["2026-12-05", "2026-12-14", "2026-12-14"]})
    iv = intervalle(b, journal, kurse, date(2027, 1, 29))
    assert list(iv.start.astype(str)) == ["2026-12-07", "2026-12-14"]      # 05.12. Sa ⇒ erster Journaltag
    assert list(iv.ende.astype(str)) == ["2026-12-14", "2027-01-29"]
    r0 = iv.iloc[0]                                                         # 5 Handelstage, Log-Überrendite 0,001/Tag
    assert r0.v == 0.05 and r0.y == pytest.approx(0.005 / r0.h) and r0.h == pytest.approx(7 / 365.25)
    assert list(iv.startmonat) == ["2026-12", "2026-12"]


def test_intervall_unter_5_handelstagen_faellt_raus(journal, kurse):
    b = pd.DataFrame({"firma": ["A"], "ticker": ["A"], "stichtag": ["2027-01-27"]})
    assert intervalle(b, journal, kurse, date(2027, 1, 29)).empty


def test_titel_ohne_kurs_wird_uebersprungen_und_gezaehlt(journal, kurse):
    j = pd.concat([journal, journal.assign(firma="X", ticker="XX")])
    b = pd.DataFrame({"firma": ["X"], "ticker": ["XX"], "stichtag": ["2026-12-07"]})
    iv = intervalle(b, j, kurse, date(2027, 1, 29))
    assert iv.empty and iv.attrs["uebersprungen"] == 1


def test_sigma_x_skaliert_wie_labor():
    assert sigma_x(np.array([5.0]), 0.188, 0.5)[0] == pytest.approx(0.188)
    assert sigma_x(np.array([1.0]), 0.188, 0.5)[0] == pytest.approx(0.188 * 5 ** 0.5)


def _iv(rng, n, k, v_sd=0.05):
    v = rng.normal(0, v_sd, n)
    monat = np.where(np.arange(n) < n // 2, "2026-12", "2027-01")
    a = np.where(monat == "2026-12", 0.02, -0.03)
    y = a + k * v + rng.normal(0, sigma_x(np.ones(n), 0.188, 0.5))
    return pd.DataFrame({"v": v, "y": y, "h": 1.0, "startmonat": monat})


def test_rendite_kanal_trifft_bekanntes_k():
    iv = _iv(np.random.default_rng(3), 400, 0.3)
    k, var, n = rendite_kanal(iv, 0.188, 0.5)
    erwartet = sigma_x(np.ones(1), 0.188, 0.5)[0] ** 2 / np.sum((iv.v - iv.groupby("startmonat").v.transform("mean")) ** 2)
    assert n == 400 and abs(k - 0.3) < 3 * var ** .5 and var == pytest.approx(erwartet, rel=.05)


def test_rendite_kanal_nicht_schaetzbar_gibt_inf():
    iv = _iv(np.random.default_rng(4), 50, 0.3).assign(v=0.05)
    k, var, _ = rendite_kanal(iv, 0.188, 0.5)
    assert np.isnan(k) and var == np.inf


def test_rendite_kanal_legt_kleine_monate_zusammen():
    iv = _iv(np.random.default_rng(5), 40, 0.3)
    iv.loc[:2, "startmonat"] = "2026-11"                 # 3 Intervalle ⇒ mit dem Nachbarmonat zusammen
    k, var, n = rendite_kanal(iv, 0.188, 0.5)
    assert np.isfinite(k) and n == 40
