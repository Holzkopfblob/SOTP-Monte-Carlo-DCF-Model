"""Rückblick-Labor: Fallauswahl und Aktionärsrendite auf Spielzeugdaten (ohne SEC-Abruf)."""
import numpy as np
import pandas as pd
import pytest

from application.labor import ergebnisse, faelle


def _daten():
    rows, lab = [], []
    for cik, sic in ((1, "3571"), (2, "6020"), (3, "3571")):          # 2 = Bank ⇒ raus
        for y in range(2010, 2021):
            rows.append({"cik": cik, "jahr": y, "name": f"F{cik}", "sic": sic, "umsatz": 1e9 * 1.05 ** (y - 2010),
                         "ebit": 1e8, "da": 5e7, "capex": 6e7})
            lab.append({"cik": cik, "jahr": y, "schulden": 3e8, "kasse": 1e8, "nettoschulden": 2e8, "dividenden": 1e7, "rueckkauf": 0.0,
                        "emission": 0.0, "public_float": (2e9 if cik != 3 or y <= 2016 else np.nan)})
    return pd.DataFrame(rows), pd.DataFrame(lab)


def test_faelle_ohne_finanzwerte_mit_float():
    panel, lab = _daten()
    f = faelle(panel, lab, 2015)
    assert sorted(f.cik) == [1, 3] and f.marge.iloc[0] == pytest.approx(1.5e8 / (1e9 * 1.05 ** 4))
    assert f.g_vj.iloc[0] == pytest.approx(0.05)


def test_ergebnisse_ausschuettung_und_abgang():
    panel, lab = _daten()
    o = ergebnisse(panel, lab, 2015, h=5).set_index("cik")
    # Firma 1: Float konstant 2 Mrd., 5 × 10 Mio. Dividende ⇒ TSR = 50 Mio. / 2 Mrd. = 2,5 %
    assert o.loc[1, "tsr_roh"] == pytest.approx(0.025) and not o.loc[1, "abgang"]
    assert o.loc[1, "umsatz_cagr5"] == pytest.approx(0.05)
    # Firma 3: letzter Float 2016 ⇒ Abgang, nur Ausschüttung 2015 zählt
    assert o.loc[3, "abgang"] and o.loc[3, "ende_jahr"] == 2016 and o.loc[3, "tsr_roh"] == pytest.approx(0.005)


def test_parameterdatei_und_plausibilitaet(tmp_path, monkeypatch):
    import json

    from application.labor import PARAMETER_DATEI, labor_parameter, plausibel
    monkeypatch.setenv("SOTP_DATA", str(tmp_path))
    assert labor_parameter() == {}                                   # ohne Datei ⇒ Params-Standard
    ok = {"k_vorsprung": 0.14, "sigma_idio_5j": 0.20, "idio_exponent": 0.43}
    assert plausibel(ok) == []
    assert plausibel({**ok, "k_vorsprung": 1.4}) and plausibel({**ok, "sigma_idio_5j": 0.01})
    (tmp_path / PARAMETER_DATEI).write_text(json.dumps({**ok, "stand": "2026-11-18", "n_faelle_5j": 6708}))
    assert labor_parameter() == ok                                   # nur die Params-Felder


def test_letzter_abgeschlossener_jahrgang():
    from datetime import date

    from scripts.labor_monat import letzter_jahrgang
    assert letzter_jahrgang(date(2026, 11, 18)) == 2020             # 2021 braucht den Float 30.06.2026 (10-K ~2027)
    assert letzter_jahrgang(date(2027, 3, 31)) == 2020 and letzter_jahrgang(date(2027, 4, 1)) == 2021


def test_auf_zins_umrechnen_exakt_und_nettokasse():
    """r_E-Perzentile aus IRR-Perzentilen mit neuem Zins; D/E < −1 kehrt die Reihenfolge um; umgerechnete Fälle
    werden nicht zweimal umgerechnet."""
    import numpy as np
    import pandas as pd

    from application.labor import ERP_JAHRESENDE, ETF_TER, KD_SPREAD, KD_TAX, auf_zins_umrechnen
    irr = {f"irr_p{q}": v for q, v in zip((5, 25, 50, 75, 95), (0.0, 0.05, 0.08, 0.11, 0.2))}
    df = pd.DataFrame([{"cik": 1, "t": 2015, "public_float": 100.0, "nettoschulden": 50.0, "rf": 0.01, **irr},
                       {"cik": 2, "t": 2015, "public_float": 100.0, "nettoschulden": -150.0, "rf": 0.01, **irr}])
    x = auf_zins_umrechnen(df, {2015: 0.03})
    kd = (0.03 + KD_SPREAD / 100) * (1 - KD_TAX)
    assert x.loc[0, "re_p5"] == pytest.approx(0.0 + 0.5 * (0.0 - kd))
    assert x.loc[1, "re_p5"] == pytest.approx(0.2 - 1.5 * (0.2 - kd))       # D/E −1,5: oberes IRR-Perzentil ⇒ unten
    assert x.loc[1, "re_p5"] <= x.loc[1, "re_p95"]
    assert x.loc[0, "vorsprung"] == pytest.approx(x.loc[0, "re_p50"] - (0.03 + ERP_JAHRESENDE[2014] / 100 - ETF_TER))
    assert np.isnan(x.loc[0, "wert_kurs_p50"]) and (x["rf_laufzeit"] == 10).all()
    assert auf_zins_umrechnen(x, {2015: 0.05}).equals(x)                    # schon 10 J. ⇒ unverändert


# ── Live-k: Jahr-1-Rang und γ (Plan 2026-12-14-live-k, Task 2) ──
from application.labor import kalibriere_gamma, pit_aus_quantilen  # noqa: E402


def test_pit_aus_quantilen_interpoliert_und_kappt():
    q = [x / 100 for x in range(5, 100, 5)]          # Quantile = Stufen ⇒ PIT = Wert
    assert pit_aus_quantilen(0.50, q) == pytest.approx(0.50)
    assert pit_aus_quantilen(0.125, q) == pytest.approx(0.125)
    assert pit_aus_quantilen(-1.0, q) == 0.025 and pit_aus_quantilen(9.0, q) == 0.975


def _gamma_daten(seed: int, gamma: float, n: int = 4000) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    v = rng.normal(0, .05, n)
    pit1 = rng.uniform(0, 1, n)
    y = 0.14 * v + gamma * v * (pit1 - .5) + rng.normal(0, .02, n)
    return pd.DataFrame({"vorsprung": v, "ueber_vorsichtig": y, "pit1": pit1, "t": rng.integers(2014, 2021, n),
                         "cik": np.arange(n), "am_rand": 0.0})


def test_kalibriere_gamma_findet_bekanntes_gamma():
    g = kalibriere_gamma(_gamma_daten(1, 0.40), n_boot=100)
    assert g["k"] == pytest.approx(0.14, abs=.02) and g["gamma"] == pytest.approx(0.40, abs=.1)
    assert g["prognose_kanal_aktiv"] and g["se_gamma"] > 0 and g["se_k"] > 0
    assert g["q_labor"] == pytest.approx(0.0, abs=.02)


def test_kalibriere_gamma_schaltet_ab_ohne_effekt_in_pruefung():
    g = kalibriere_gamma(_gamma_daten(2, 0.0), n_boot=100)
    assert not g["prognose_kanal_aktiv"] and g["gamma"] == 0.0 and g["se_gamma"] == 0.0


def test_ergebnisse_jahr1_wachstum():
    panel, lab = _daten()
    o = ergebnisse(panel, lab, 2015, h=5).set_index("cik")
    assert o.loc[1, "umsatz_g1"] == pytest.approx(0.05)              # FY 2014 → FY 2015


def test_kalibriere_gamma_waehlt_spalte_und_niveau():
    d = _gamma_daten(1, 0.40).rename(columns={"pit1": "pit5"})
    g = kalibriere_gamma(d, n_boot=100, pit_spalte="pit5", niveau=0.95)
    assert g["prognose_kanal_aktiv"] and g["niveau"] == 0.95 and g["pit_spalte"] == "pit5"
    g90 = kalibriere_gamma(d, n_boot=100, pit_spalte="pit5", niveau=0.90)
    assert g["gamma_pruef_hi"] - g["gamma_pruef_lo"] > g90["gamma_pruef_hi"] - g90["gamma_pruef_lo"]


# ── σ je Sektor (Spec 2026-12-19-sigma-je-sektor) ──────────────────────────────────────────────────────────────────
import math  # noqa: E402

from application import labor as L  # noqa: E402


def test_schrumpfe_handwerte():
    s, w, tau2 = L.schrumpfe({"A": 0.1, "B": 0.4}, {"A": 50, "B": 50}, 0.2)
    var = (math.log(4) / 2) ** 2                     # ddof 0 über log 0,1 und log 0,4
    t2 = var - 0.01                                  # v_s = 1/(2·50)
    wa = t2 / (t2 + 0.01)
    assert tau2 == pytest.approx(t2)
    assert w["A"] == pytest.approx(wa) and w["B"] == pytest.approx(wa)
    assert s["A"] == pytest.approx(math.exp(math.log(0.2) + wa * (math.log(0.1) - math.log(0.2))))
    assert s["B"] == pytest.approx(math.exp(math.log(0.2) + wa * (math.log(0.4) - math.log(0.2))))


def test_schrumpfe_tau_null():
    s, w, tau2 = L.schrumpfe({"A": 0.2, "B": 0.2}, {"A": 50, "B": 50}, 0.25)
    assert tau2 == 0.0 and s == {"A": pytest.approx(0.25), "B": pytest.approx(0.25)}


def test_schrumpfe_kleiner_sektor():
    s, w, tau2 = L.schrumpfe({"A": 0.1, "B": 0.4, "C": 0.9}, {"A": 50, "B": 50, "C": 10}, 0.2)
    assert tau2 == pytest.approx((math.log(4) / 2) ** 2 - 0.01)
    assert s["C"] == 0.2 and w["C"] == 0.0


def test_crps_normal_geschlossen():
    from scipy.stats import norm
    for y in (-1.0, 0.0, 2.0):
        exakt = y * (2 * norm.cdf(y) - 1) + 2 * norm.pdf(y) - 1 / math.sqrt(math.pi)
        naeh = float(L.crps_zweiseitig(np.array([y]), 0.0, 1.0, 1.0)[0])
        assert naeh == pytest.approx(exakt, rel=0.01)


def test_plausibel_sektor():
    assert L.plausibel_sektor({"sigma_idio_sektor": {"Energie": 1.2}})
    assert L.plausibel_sektor({"sigma_idio_sektor": {"Energie": 0.3}}) == []
    assert L.plausibel_sektor({}) == []


def test_sigma_je_sektor_untergrenze():
    rng = np.random.default_rng(0)
    rows = []
    for sek, breite in (("A", 5.0), ("B", 0.01)):    # A: Modellband riesig ⇒ σ_roh 0
        for i in range(40):
            p50 = 0.05
            rows.append({"cik": i + (0 if sek == "A" else 1000), "sektor": sek, "re_p50": p50, "re_p5": p50 - breite,
                         "re_p95": p50 + breite, "tsr_pa_vorsichtig": p50 + 0.1 * rng.standard_normal()})
    r = L.sigma_je_sektor(pd.DataFrame(rows), 0.0, 0.1)
    assert r["sigma_roh_sektor"]["A"] == pytest.approx(L.SIGMA_UNTERGRENZE)
    assert r["n_firmen_sektor"] == {"A": 40, "B": 40}
    assert set(r["sigma_idio_sektor"]) == {"A", "B"}


def _param_datei(tmp_path, monkeypatch):
    import json
    monkeypatch.setenv("SOTP_DATA", str(tmp_path))
    (tmp_path / L.PARAMETER_DATEI).write_text(json.dumps(
        {"k_vorsprung": 0.14, "sigma_idio_5j": 0.19, "idio_exponent": 0.5, "sigma_idio_sektor": {"Telko": 0.4}}),
        encoding="utf-8")


def test_labor_parameter_ohne_freigabe(tmp_path, monkeypatch):
    _param_datei(tmp_path, monkeypatch)
    assert "sigma_idio_sektor" not in L.labor_parameter()


def test_labor_parameter_mit_freigabe(tmp_path, monkeypatch):
    _param_datei(tmp_path, monkeypatch)
    monkeypatch.setattr(L, "SIGMA_SEKTOR_FREIGEGEBEN", True)
    assert L.labor_parameter()["sigma_idio_sektor"] == {"Telko": 0.4}


def test_sektor_zeilen():
    p = {"sigma_idio_sektor": {"A": 0.15}, "n_firmen_sektor": {"A": 40}, "w_sektor": {"A": 0.5},
         "sigma_roh_sektor": {"A": 0.12}}
    z = L.sektor_zeilen(p, "2027-01-03", True)
    assert z.to_dict("records") == [{"stand": "2027-01-03", "sektor": "A", "n_firmen": 40, "sigma_roh": 0.12,
                                     "w": 0.5, "sigma": 0.15, "uebernommen": True}]


def _synth(sig: dict, seed=0, n_firmen=200):
    rng = np.random.default_rng(seed)
    rows = []
    for j, (sek, s) in enumerate(sig.items()):
        for i in range(n_firmen):
            for t in range(2014, 2021):
                rows.append({"cik": j * 10_000 + i, "t": t, "sektor": sek, "am_rand": 0.0, "re_p50": 0.06,
                             "re_p5": 0.05, "re_p95": 0.07, "tsr_pa_vorsichtig": 0.06 + s * rng.standard_normal()})
    return pd.DataFrame(rows)


def test_pruefe_besteht_bei_echten_unterschieden():
    r = L.pruefe(_synth({"A": 0.1, "B": 0.5}), n_boot=300)
    assert r["bestanden"] and r["delta"] < 0 and r["hi"] < 0


def test_pruefe_faellt_durch_ohne_unterschied():
    r = L.pruefe(_synth({"A": 0.3, "B": 0.3}), n_boot=300)
    assert not r["bestanden"]
    assert set(r["je_sektor"]) == {"A", "B"}


def test_pruefe_zweiter_versuch_filter_und_niveau():
    d = _synth({"A": 0.1, "B": 0.5})
    kaputt = d.index[(d.t == 2019)][:5]
    d.loc[kaputt, ["re_p50", "re_p95"]] = [5e4, 1e5]          # absurde Quantile wie MSG Networks
    r90 = L.pruefe(d, n_boot=300)
    r = L.pruefe(d, n_boot=300, filter_p95=1.0, niveau=0.95, robust=True)
    assert r["n_gefiltert"] == 5 and r["n_pruef_faelle"] == r90["n_pruef_faelle"] - 5
    assert r["niveau"] == 0.95 and "median_delta" in r
    assert r["bestanden"] == (r["delta"] < 0 and r["hi"] < 0 and r["median_delta"] < 0)
    r_ohne = L.pruefe(d.drop(kaputt), n_boot=300, niveau=0.95)
    assert r["hi"] - r["lo"] == pytest.approx(r_ohne["hi"] - r_ohne["lo"])   # Filter = Fälle entfernen
    assert r_ohne["hi"] - r_ohne["lo"] > L.pruefe(d.drop(kaputt), n_boot=300)["hi"] - \
        L.pruefe(d.drop(kaputt), n_boot=300)["lo"]                             # 95 % breiter als 90 %


def test_kalibriere_sektor_sigma_ohne_absurde_faelle(monkeypatch):
    d = _synth({"A": 0.1, "B": 0.5}, n_firmen=40).assign(vorsprung=0.01, ueber_vorsichtig=0.0)
    d.loc[d.index[:3], "re_p95"] = 1e5
    gesehen = {}
    echt = L.sigma_je_sektor
    monkeypatch.setattr(L, "sigma_je_sektor", lambda dd, b, s: (gesehen.setdefault("n", len(dd)), echt(dd, b, s))[1])
    L.kalibriere(d, d)
    assert gesehen["n"] == len(d) - 3
