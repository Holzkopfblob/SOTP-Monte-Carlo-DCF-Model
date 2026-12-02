"""ADR mit Verhältnis (SHEL = 2 Aktien, 02.12.2026): Depot rechnet je Aktie, Renditen bleiben gleich."""
import numpy as np
import pandas as pd
import pytest

from application.portfolio_service import je_aktie
from domain.irr import hold_returns
from infrastructure.market_data import FX_TICKER, overlay_de
from tests.test_irr import _results


def test_je_aktie_paarweise_und_renditegleich():
    res = _results()
    adr_kurs = float(np.median(res.price_per_share)) * 0.8
    v = {"samples": res.price_per_share.copy(), "p50_neu": 120.0, "p50_gespeichert": 122.0, "kurs_recherche": 95.0,
         "aktien": 1000.0, "results": res}
    andere = {"samples": np.array([1.0]), "p50_neu": 1.0, "kurs_recherche": 1.0}
    closes = pd.DataFrame({"SHEL": [97.0], "SAP.DE": [200.0]})
    pos = [{"ticker": "SHEL"}, {"ticker": "SAP.DE"}]
    vals, c = je_aktie(pos, [v, andere], closes)
    s = vals[0]
    assert (s["p50_neu"], s["p50_gespeichert"], s["kurs_recherche"], s["aktien"]) == (60.0, 61.0, 47.5, 2000.0)
    assert c["SHEL"].iloc[0] == 48.5 and c["SAP.DE"].iloc[0] == 200.0
    assert vals[1] is andere                                             # ohne Verhältnis unberührt
    assert v["p50_neu"] == 120.0 and closes["SHEL"].iloc[0] == 97.0      # Eingaben (Cache) unverändert
    assert res.bridge_samples["aktien"] is not s["results"].bridge_samples["aktien"]
    alt, neu = hold_returns(res, adr_kurs, 0.04, 10), hold_returns(s["results"], adr_kurs / 2, 0.04, 10)
    assert neu["irr"] == pytest.approx(alt["irr"]) and neu["d_e"] == pytest.approx(alt["d_e"])
    np.testing.assert_allclose(neu["R"], alt["R"])


def test_overlay_rechnet_deutsche_aktie_in_adr():
    df = pd.DataFrame({"SHEL": [97.0], FX_TICKER: [1.10]}, index=pd.to_datetime(["2026-12-01"]))
    q = pd.DataFrame({"R6C0.DE": [45.5]}, index=pd.to_datetime(["2026-12-02 10:00"]).tz_localize("Europe/Berlin"))
    out = overlay_de(df, {"SHEL": ["R6C0.DE"]}, q)
    assert out.loc["2026-12-02", "SHEL"] == pytest.approx(45.5 * 1.10 * 2)
