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
