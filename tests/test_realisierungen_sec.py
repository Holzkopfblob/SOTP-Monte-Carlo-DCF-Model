"""Quartalswerte aus SEC-companyfacts: Auflauf-Differenzen, 53-Wochen-Jahre, Lücken (ohne Netz)."""
import numpy as np
import pandas as pd
import pytest

from scripts.realisierungen_sec import kennzahlen, marge, quartal, summe, wachstum


def _facts(luecke=False):
    def e(s, t, v, filed="2026-01-01"):
        return {"start": s, "end": t, "val": v, "filed": filed}
    u, cf, oi = [], [], []
    for j, basis in ((2025, 100.0), (2026, 110.0)):
        q = [f"{j}-03-31", f"{j}-06-30", f"{j}-09-30", f"{j}-12-31"]
        s = [f"{j}-01-01", f"{j}-04-01", f"{j}-07-01", f"{j}-10-01"]
        for i in range(3):                                   # Q1–Q3 einzeln, Q4 nur im Jahreswert; Cashflow nur aufgelaufen
            if not (luecke and j == 2025 and i == 1):
                u.append(e(s[i], q[i], basis))
            oi.append(e(s[i], q[i], basis * .2))
            cf.append(e(s[0], q[i], basis * .1 * (i + 1)))
        u += [e(s[0], q[2], basis * 3), e(s[0], q[3], basis * 4)]
        oi += [e(s[0], q[2], basis * .6), e(s[0], q[3], basis * .8)]
        cf.append(e(s[0], q[3], basis * .4))
    u.append(e("2026-01-01", "2026-03-31", 111.0, "2026-09-01"))   # spätere Korrektur gewinnt
    t = {"Revenues": u, "OperatingIncomeLoss": oi, "DepreciationDepletionAndAmortization": cf}
    return {"facts": {"us-gaap": {k: {"units": {"USD": v}} for k, v in t.items()}}}


def test_quartal_aus_auflauf_und_korrektur():
    k = kennzahlen(_facts())
    assert quartal(k["da"], pd.Timestamp("2026-06-30")) == pytest.approx(11) and quartal(k["umsatz"], pd.Timestamp("2025-12-31")) == pytest.approx(100)
    assert quartal(k["umsatz"], pd.Timestamp("2026-03-31")) == 111


def test_marge_und_wachstum():
    k, e = kennzahlen(_facts()), pd.Timestamp("2026-12-31")
    assert marge(k, e, 1) == pytest.approx(30) and marge(k, pd.Timestamp("2025-12-31"), 4) == pytest.approx(30)
    assert wachstum(k, e, 3) == pytest.approx(10)


def test_luecke_gibt_nan_statt_falscher_summe():
    k = kennzahlen(_facts(luecke=True))
    k["enden"] = [e for e in k["enden"] if e != pd.Timestamp("2025-06-30")]
    assert np.isnan(summe(k["umsatz"], pd.Timestamp("2025-12-31"), k["enden"]))


def test_ersatz_summiert_nur_wo_haupttag_fehlt():
    f = _facts()
    g = f["facts"]["us-gaap"]
    da = g.pop("DepreciationDepletionAndAmortization")["units"]["USD"]
    g["Depreciation"] = {"units": {"USD": da}}
    g["AmortizationOfIntangibleAssets"] = {"units": {"USD": [{**e, "val": e["val"] / 2} for e in da]}}
    assert quartal(kennzahlen(f)["da"], pd.Timestamp("2026-06-30")) == pytest.approx(16.5)
    g["DepreciationDepletionAndAmortization"] = {"units": {"USD": da}}
    assert quartal(kennzahlen(f)["da"], pd.Timestamp("2026-06-30")) == pytest.approx(11)
