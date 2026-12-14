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
                         "vorsprung_pa": 0.05, "k": 0.143})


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
    assert r0.v == pytest.approx(0.05 / 0.143) and r0.y == pytest.approx(0.005 / r0.h) and r0.h == pytest.approx(7 / 365.25)
    assert list(iv.startmonat) == ["2026-12", "2026-12"]


def test_intervall_mit_journal_am_wochenende_nimmt_letzten_kurs(journal, kurse):
    j = pd.concat([pd.DataFrame({"datum": ["2026-12-06"], "firma": "A", "ticker": "A", "vorsprung_pa": 0.07, "k": 0.2}), journal])
    b = pd.DataFrame({"firma": ["A"], "ticker": ["A"], "stichtag": ["2026-12-05"]})
    iv = intervalle(b, j, kurse, date(2026, 12, 18))
    assert len(iv) == 1 and str(iv.start.iloc[0]) == "2026-12-06" and iv.v.iloc[0] == pytest.approx(0.35)
    r = iv.iloc[0]                                     # Kurs vom Fr 04.12. bis Fr 18.12.: 10 Handelstage
    assert r.y == pytest.approx(0.010 / r.h)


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


# ── Task 4: Prognose-Kanal, Posterior, Anwenden ──
from application.live_k import anwenden, posterior, prognose_kanal  # noqa: E402


def test_posterior_handrechnung():
    p = posterior(0.14, 0.03, k_r=0.5, var_r=0.25, delta_p=0.05, var_p=0.01, rho=0.5)
    pr = 1 / (0.1 ** 2 + 0.03 ** 2) + 1 / (0.25 * 1.5) + 1 / (0.01 * 1.5)
    d = ((0.5 - 0.14) / (0.25 * 1.5) + 0.05 / (0.01 * 1.5)) / pr
    assert p["k"] == pytest.approx(0.14 + d) and p["se"] == pytest.approx(pr ** -.5)
    assert p["lo"] == pytest.approx(0.14 + d - 1.645 * pr ** -.5) and p["hi"] == pytest.approx(0.14 + d + 1.645 * pr ** -.5)
    assert p["beitrag_rendite"] + p["beitrag_prognose"] == pytest.approx(d)


def test_posterior_ohne_daten_ist_prior():
    p = posterior(0.14, 0.03, float("nan"), float("inf"), 0.0, float("inf"))
    assert p["k"] == pytest.approx(0.14) and p["se"] == pytest.approx((0.1 ** 2 + 0.03 ** 2) ** .5)
    assert p["beitrag_rendite"] == 0.0 and p["beitrag_prognose"] == 0.0


def test_posterior_kappt_auf_0_1():
    assert posterior(0.14, 0.0, k_r=5.0, var_r=1e-6, delta_p=0.0, var_p=float("inf"))["k"] == 1.0
    assert posterior(0.14, 0.0, k_r=-5.0, var_r=1e-6, delta_p=0.0, var_p=float("inf"))["k"] == 0.0


def test_prognose_kanal_je_firma_gebuendelt_und_varianz_untergrenze():
    pits = pd.DataFrame({"firma": ["A", "A", "A", "B"], "feld": ["wachstum", "wachstum", "marge", "marge"],
                         "pit": [0.1, 0.1, 0.1, 0.3], "fehler": ""})
    r = prognose_kanal(pits, gamma=0.4, se_gamma=0.1, q_labor=0.02)
    assert r["q"] == pytest.approx(-0.3) and r["n"] == 2
    assert r["delta"] == pytest.approx(0.4 * (-0.3 - 0.02))
    assert r["var"] >= 0.4 ** 2 / (12 * 2) + (-0.32) ** 2 * 0.1 ** 2 - 1e-12


def test_prognose_kanal_ohne_realisierungen_inf():
    r = prognose_kanal(pd.DataFrame({"firma": ["A"], "feld": ["marge"], "pit": [np.nan], "fehler": ["Ist-Wert fehlt"]}),
                       0.4, 0.1, 0.0)
    assert r["delta"] == 0.0 and r["var"] == float("inf") and r["n"] == 0


def test_prognose_kanal_aus_wenn_gamma_abgeschaltet():
    pits = pd.DataFrame({"firma": ["A"], "feld": ["wachstum"], "pit": [0.1], "fehler": ""})
    r = prognose_kanal(pits, 0.0, 0.0, 0.0)
    assert r["delta"] == 0.0 and r["var"] == float("inf") and r["n"] == 1


def test_anwenden_hysterese():
    assert anwenden(0.155, 0.143) == 0.143 and anwenden(0.170, 0.143) == 0.170 and anwenden(0.15, None) == 0.15


# ── Task 6: Depot-Anbindung über labor_parameter() ──
import json  # noqa: E402

from application.labor import PARAMETER_DATEI, labor_parameter  # noqa: E402
from application.live_k import LIVE_K_DATEI  # noqa: E402

LAB = {"k_vorsprung": 0.143, "sigma_idio_5j": 0.188, "idio_exponent": 0.5}


def _daten(tmp_path, monkeypatch, live=None, roh=None):
    monkeypatch.setenv("SOTP_DATA", str(tmp_path))
    (tmp_path / PARAMETER_DATEI).write_text(json.dumps(LAB))
    if live is not None:
        (tmp_path / LIVE_K_DATEI).write_text(json.dumps(live))
    if roh is not None:
        (tmp_path / LIVE_K_DATEI).write_text(roh)


def test_labor_parameter_nimmt_live_k(tmp_path, monkeypatch):
    _daten(tmp_path, monkeypatch, {"k_angewandt": 0.19, "anwenden": True, "k_labor": 0.143})
    assert labor_parameter() == {**LAB, "k_vorsprung": 0.19}


def test_labor_parameter_ohne_oder_kaputte_datei_wie_bisher(tmp_path, monkeypatch):
    _daten(tmp_path, monkeypatch)
    assert labor_parameter() == LAB
    _daten(tmp_path, monkeypatch, roh="{kaputt")
    assert labor_parameter() == LAB
    _daten(tmp_path, monkeypatch, {"k_angewandt": 7.0, "anwenden": True})      # außerhalb GRENZEN
    assert labor_parameter() == LAB


def test_labor_parameter_schalter_aus(tmp_path, monkeypatch):
    _daten(tmp_path, monkeypatch, {"k_angewandt": 0.19, "anwenden": False})
    assert labor_parameter() == LAB


from application.live_k import live_k_berechnen  # noqa: E402

GAMMA = {"gamma": 0.4, "se_gamma": 0.1, "q_labor": 0.0, "prognose_kanal_aktiv": True, "se_k": 0.03}


def _pits():
    return pd.DataFrame({"firma": ["A", "B"], "feld": ["wachstum", "marge"], "pit": [0.2, 0.4], "fehler": ""})


def test_live_k_berechnen_setzt_kanaele_zusammen_und_hysterese(monkeypatch):
    import application.live_k as lk
    monkeypatch.setattr(lk, "PROGNOSE_KANAL_FREIGEGEBEN", True)
    iv = _iv(np.random.default_rng(6), 200, 0.3).assign(firma=[f"F{i % 50}" for i in range(200)])
    r = live_k_berechnen(iv, _pits(), 0.143, GAMMA, letzter=0.143, sigma5=0.188, e=0.5)
    kr, vr, _ = rendite_kanal(iv, 0.188, 0.5)
    pk = prognose_kanal(_pits(), 0.4, 0.1, 0.0)
    p = posterior(0.143, 0.03, kr, vr, pk["delta"], pk["var"], rho=0.5)
    assert r["k_post"] == pytest.approx(p["k"]) and r["k_angewandt"] == anwenden(p["k"], 0.143)
    assert r["rendite"]["n"] == 200 and r["prognose"]["n"] == 2 and r["rho"] == 0.5 and r["tau"] == 0.10


def test_sensitivitaet_wirkt_nicht():
    iv = _iv(np.random.default_rng(7), 200, 0.3).assign(firma="F")
    r = live_k_berechnen(iv, _pits(), 0.143, GAMMA, letzter=None, sigma5=0.188, e=0.5)
    s = r["sensitivitaet"]
    assert set(s) == {"rendite_median", "q_nur_wachstum", "rho_0", "rho_1"}
    p = posterior(0.143, 0.03, r["rendite"]["k"], r["rendite"]["var"], r["prognose"]["delta"], r["prognose"]["var"],
                  rho=r["rho"])
    assert r["k_angewandt"] == pytest.approx(p["k"])                    # ohne Sensitivitäten gerechnet


def test_live_k_berechnen_ohne_daten_ist_prior():
    leer = pd.DataFrame(columns=["firma", "v", "y", "h", "startmonat"])
    r = live_k_berechnen(leer, _pits().iloc[0:0], 0.143, GAMMA, letzter=None, sigma5=0.188, e=0.5)
    assert r["k_post"] == pytest.approx(0.143) and r["k_angewandt"] == pytest.approx(0.143)


def test_erster_lauf_vergleicht_hysterese_gegen_labor_k(tmp_path, monkeypatch):
    import application.live_k as lk
    _daten(tmp_path, monkeypatch)
    iv = _iv(np.random.default_rng(8), 50, 0.3).assign(firma="F", y=0.0)   # Rendite-Kanal k̂ ≈ 0 ⇒ k_post knapp unter Prior
    monkeypatch.setattr(lk, "live_daten", lambda heute: (iv, _pits().iloc[0:0]))
    r = lk.live_k_lauf(date(2027, 1, 3), {**GAMMA, "prognose_kanal_aktiv": False}, 0.188, 0.5)
    assert abs(r["k_post"] - 0.143) < 0.02 and r["k_angewandt"] == 0.143
    assert json.loads((tmp_path / LIVE_K_DATEI).read_text())["anwenden"] is True


def test_live_k_berechnen_mit_leeren_realisierungen_ohne_spalten():
    iv = _iv(np.random.default_rng(9), 50, 0.3).assign(firma="F")
    r = live_k_berechnen(iv, pd.DataFrame(), 0.143, GAMMA, letzter=0.143, sigma5=0.188, e=0.5)
    assert r["prognose"]["n"] == 0 and np.isfinite(r["k_post"])


def test_intervall_mit_k_null_im_journal_faellt_raus(journal, kurse):
    b = pd.DataFrame({"firma": ["A"], "ticker": ["A"], "stichtag": ["2026-12-07"]})
    iv = intervalle(b, journal.assign(k=0.0), kurse, date(2027, 1, 29))
    assert iv.empty



# ── Review 14.12.: Fixes ──
def test_bewertungen_vor_journalbeginn_ergeben_ein_intervall(journal, kurse):
    b = pd.DataFrame({"firma": ["A"] * 3, "ticker": ["A"] * 3, "stichtag": ["2026-02-21", "2026-06-30", "2026-11-20"]})
    iv = intervalle(b, journal, kurse, date(2027, 1, 29))
    assert len(iv) == 1 and str(iv.start.iloc[0]) == "2026-12-04"


def test_veraltete_kurse_werden_uebersprungen_und_h_folgt_den_kursdaten(journal, kurse):
    b = pd.DataFrame({"firma": ["A"], "ticker": ["A"], "stichtag": ["2026-12-07"]})
    iv = intervalle(b, journal, kurse.loc[:"2026-12-31"], date(2027, 6, 30))
    assert iv.empty and iv.attrs["uebersprungen"] == 1
    iv = intervalle(b, journal, kurse.loc[:"2027-01-28"], date(2027, 1, 29))    # 1 Tag alt ⇒ zählt, h nach Kursdaten
    assert len(iv) == 1 and iv.h.iloc[0] == pytest.approx(52 / 365.25)


def test_prognose_kanal_ohne_freigabe_aus_und_rho_null():
    iv = _iv(np.random.default_rng(10), 100, 0.3).assign(firma="F")
    r = live_k_berechnen(iv, _pits(), 0.143, GAMMA, letzter=0.143, sigma5=0.188, e=0.5)
    assert not r["prognose"]["aktiv"] and r["prognose"]["delta"] == 0.0 and r["rho"] == 0.0


def test_labor_parameter_ignoriert_live_k_zu_altem_prior(tmp_path, monkeypatch):
    _daten(tmp_path, monkeypatch, {"k_angewandt": 0.19, "anwenden": True, "k_labor": 0.150})
    assert labor_parameter() == LAB
    _daten(tmp_path, monkeypatch, {"k_angewandt": 0.19, "anwenden": True})          # ohne k_labor ⇒ nicht zuordenbar
    assert labor_parameter() == LAB
