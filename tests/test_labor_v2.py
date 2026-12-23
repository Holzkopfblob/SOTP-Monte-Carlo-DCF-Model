"""Labor v2: Bausteine, Kapitalbedarf und Abgangsrendite auf Spielzeugdaten (ohne SEC-Abruf)."""
import numpy as np
import pandas as pd
import pytest

from application.labor import basisraten, bewerte, faelle
from application.labor_v2 import FAKTOREN, bewerte_v2, ergaenze, kapitalbedarf, rendite_mit_anlage, spread


@pytest.fixture(scope="module")
def daten():
    rng, rows, lab, zus = np.random.default_rng(1), [], [], []
    for cik in range(1, 61):
        u = 1e9 * rng.uniform(.8, 3)
        for y in range(2009, 2021):
            u *= 1 + rng.normal(.05, .04) if cik > 2 else (1.05 if cik == 1 else .97)   # 1 wächst stetig, 2 schrumpft
            rows.append({"cik": cik, "jahr": y, "name": f"F{cik}", "sic": "3571", "umsatz": u, "ebit": .1 * u, "da": .05 * u, "capex": .06 * u})
            lab.append({"cik": cik, "jahr": y, "nettoschulden": 2e8, "public_float": 2e9, "capex_alt": np.nan})
            zus.append({"cik": cik, "jahr": y, "zukauf": .01 * u if cik == 1 else np.nan, "minderheiten": 1e8 if cik == 1 else np.nan,
                        "pension": 1e8 if cik == 1 else np.nan, "zins": 1e7})
    panel, lab, zus = map(pd.DataFrame, (rows, lab, zus))
    betas = pd.DataFrame([{"t": 2015, "sektor": "Halbleiter/Elektronik", "beta_u": 1.1}])
    return panel, lab, zus, ergaenze(faelle(panel, lab, 2015), panel, lab, zus, betas, 2015), basisraten(panel, 2015)


def test_kapitalbedarf_handrechnung(daten):
    panel, lab, zus, f, _ = daten
    c = kapitalbedarf(panel, lab, zus, 2015)
    # Firma 1: netto = (6 + 1 − 5) % = 2 % vom Umsatz, 3 Jahre bei +5 % ⇒ Σ1,05^k·0,02 / (1,05³ − 1)
    assert c[1] == pytest.approx(.02 * (1.05 + 1.05 ** 2 + 1.05 ** 3) / (1.05 ** 3 - 1))
    assert np.isnan(c[2])                                            # schrumpft ⇒ nicht messbar
    x = f.set_index("cik")
    assert x.loc[2, "flag_c"] and x.loc[2, "c"] == pytest.approx(x[~x.flag_c].c.median())


def test_ohne_bausteine_exakt_v1(daten):
    *_, f, ob = daten
    alt, neu = bewerte(f.iloc[0], ob, 2015, .02, 500), bewerte_v2(f.iloc[0], ob, 2015, .02, "v1", 500)
    assert all(neu[k] == alt[k] for k in alt)


def test_bruecke_senkt_rendite_und_ronic_wirkt(daten):
    *_, f, ob = daten
    fall = f[f.cik == 1].iloc[0]
    r = {v: bewerte_v2(fall, ob, 2015, .02, v, 500)["irr_p50"] for v in ("v1", "nur_bruecke", "voll", "voll_ronic16")}
    assert r["nur_bruecke"] < r["v1"] and r["voll"] != r["voll_ronic16"]


def test_spread_stufen():
    assert [spread(e, 1.0) for e in (10, 5, 3, 2, 1, -1)] == [.8, 1.2, 2.0, 4.0, 7.0, 7.0]
    assert spread(5, np.nan) == spread(5, 0) == 1.5


def test_rendite_mit_anlage():
    idx = pd.Series({2015: 100., 2016: 110., 2020: 200.})
    x = pd.DataFrame({"t": 2015, "ende_jahr": [2020, 2015, 2016, 2016, 2016], "float_t": 100., "float_ende": [150., 100., 120., 120., 120.],
                      "ausschuettung": [10., 0., 5., 5., 5.], "abgang": [False, True, True, True, True],
                      "grund": ["", "uebernahme", "insolvenz", "delisting", "meldet_weiter"]})
    w = (1 + rendite_mit_anlage(x, FAKTOREN["vorsichtig"], idx, 5)) ** 5
    assert w.tolist() == pytest.approx([1.6, 2.0, .05 * 200 / 110, (.84 + .05) * 200 / 110, 1.25 * 200 / 110])


def test_abgangsklasse_reihenfolge():
    from scripts.labor_abgang import klasse, letzter_bericht

    def f(*z):
        return pd.DataFrame(z, columns=["form", "filingDate", "items"]).assign(filingDate=lambda x: pd.to_datetime(x.filingDate))
    a = f(("10-K", "2017-03-01", ""), ("DEFM14A", "2017-05-01", ""), ("25-NSE", "2017-08-01", ""))
    assert klasse(a) == "uebernahme_form" and letzter_bericht(a) == pd.Timestamp("2017-03-01")
    assert klasse(f(("8-K", "2017-05-01", "3.01,9.01"), ("DEFM14A", "2014-05-01", ""))) == "delisting"   # Fusion > 24 Monate her
    assert klasse(f(("8-K", "2017-05-01", "7.01"))) == klasse(f()) == "unbekannt"


def test_meldet_weiter_haengt_am_float_des_falls():
    from application.labor_v2 import grund_v2
    neu = pd.DataFrame({"cik": [1, 2], "klasse": ["delisting", "delisting"], "letzter_bericht": pd.to_datetime(["2018-03-01", None])})
    x = pd.DataFrame({"cik": [1, 1, 2, 1, 9], "ende_jahr": [2016, 2017, 2016, 2016, 2016],
                      "grund": ["unbekannt", "unbekannt", "unbekannt", "insolvenz", "unbekannt"]})
    assert grund_v2(x, neu).tolist() == ["meldet_weiter", "delisting", "delisting", "insolvenz", "unbekannt"]
