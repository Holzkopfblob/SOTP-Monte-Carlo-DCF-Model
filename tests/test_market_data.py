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
    out = overlay_de(df, {"NVDA": "NVD.DE", "VZ": "BAC.DE"}, de)
    assert out.loc["2026-11-23", "NVDA"] == 125.0 * 1.20      # US zu ⇒ deutsch × EURUSD
    assert out.loc["2026-11-23", "VZ"] == 47.0                # US hat heute schon gehandelt ⇒ bleibt
    assert out.loc["2026-11-20", "NVDA"] == 130.0             # Historie unverändert
