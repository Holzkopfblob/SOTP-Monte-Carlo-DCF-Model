"""ERP-Abruf: Parser für Damodarans Startseite (ohne Netz)."""
import pandas as pd
import pytest

from infrastructure.market_data import FX_TICKER, overlay_de
from infrastructure.market_data import parse_damodaran_erp


def test_parse_damodaran_erp():
    html = ("<p><b>Implied ERP on November 1, 2026</b> = 4.41% (Trailing 12 month, with adjusted payout); "
            "3.79% (Trailing 12 month cash yield)</p><p>Implied ERP in previous month = 4.20% …</p>")
    assert parse_damodaran_erp(html) == (pytest.approx(0.0441), "2026-11-01")
    with pytest.raises(ValueError):
        parse_damodaran_erp("<p>keine Zahl</p>")



def test_deutscher_kurs_ersetzt_alten_us_schluss():
    idx = pd.to_datetime(["2026-11-20", "2026-11-23"])
    df = pd.DataFrame({"NVDA": [130.0, None], "VZ": [48.0, 47.0], FX_TICKER: [1.10, 1.20]}, index=idx)
    de = pd.DataFrame({"NVD.DE": [118.0, 125.0], "BAC.DE": [43.0, 40.0]}, index=idx)
    out = overlay_de(df, {"NVDA": ["NVD.DE"], "VZ": ["BAC.DE"]}, de)
    assert out.loc["2026-11-23", "NVDA"] == 125.0 * 1.20      # US zu ⇒ deutsch × EURUSD
    assert out.loc["2026-11-23", "VZ"] == 47.0                # US hat heute schon gehandelt ⇒ bleibt
    assert out.loc["2026-11-20", "NVDA"] == 130.0             # Historie unverändert


def test_juengster_platz_gewinnt():
    """Arrow 02.12.2026: Frankfurt nur 08:10 (166), Stuttgart 09:15 (170) ⇒ Stuttgart, nicht der eingetragene Platz."""
    from infrastructure.market_data import plaetze
    assert plaetze("ARW.F") == ["ARW.F", "ARW.DE", "ARW.SG", "ARW.MU", "ARW.DU"]
    df = pd.DataFrame({"ARW": [186.0], FX_TICKER: [1.09]}, index=pd.to_datetime(["2026-12-01"]))
    ts = pd.to_datetime(["2026-12-01 17:30", "2026-12-02 08:10", "2026-12-02 09:15"]).tz_localize("Europe/Berlin")
    q = pd.DataFrame({"ARW.F": [169.0, 166.0, None], "ARW.SG": [168.0, None, 170.0]}, index=ts.tz_convert("UTC"))
    out = overlay_de(df, {"ARW": plaetze("ARW.F")}, q)
    assert out.loc["2026-12-02", "ARW"] == pytest.approx(170.0 * 1.09)
    nur_gestern = q.iloc[:1]                                  # deutscher Kurs nicht jünger als US-Schluss ⇒ bleibt
    assert overlay_de(df, {"ARW": ["ARW.F", "ARW.SG"]}, nur_gestern).loc["2026-12-01", "ARW"] == 186.0


def test_jpy_in_eur_und_jgb_parser():
    from infrastructure.market_data import FX, parse_jgb_3y, to_eur
    df = pd.DataFrame({"7203.T": [3000.0, 3100.0], FX["JPY"]: [160.0, None], "SAP.DE": [200.0, 201.0]})
    assert to_eur(df, "7203.T", "JPY").tolist() == [3000 / 160, 3100 / 160]   # Lücke im FX ⇒ ffill
    assert to_eur(df, "SAP.DE", "EUR").tolist() == [200.0, 201.0]
    csv = ("Interest Rate,,,\nDate,1Y,2Y,3Y,4Y\n2026/11/25,1.6,1.7,1.80,1.9\n2026/11/26,1.606,1.747,1.826,1.968\n"
           ",,,,\n\"  If you cannot download ...\",,,,\n")
    assert parse_jgb_3y(csv) == (pytest.approx(0.01826), "2026/11/26")
