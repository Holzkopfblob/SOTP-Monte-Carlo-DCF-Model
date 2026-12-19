import numpy as np
import pandas as pd

from application.reinvest_benchmark import sector_capital_per_revenue
from domain.base_rates import sektor
from domain.checks import INFO, WARN, branch_check
from domain.models import DistributionConfig, SegmentConfig


def _panel(years, umsatz):
    return pd.DataFrame({"cik": 1, "jahr": years, "umsatz": umsatz, "capex": 12e6, "da": 2e6, "ebit": 1e6, "sic": 3570})


def test_fenster_kapital_je_mehrumsatz():
    p = _panel(range(2010, 2016), [100e6, 110e6, 120e6, 130e6, 140e6, 150e6])
    out = sector_capital_per_revenue(p)
    np.testing.assert_allclose(out[sektor(3570)], [5 * 10e6 / 50e6])


def test_fenster_mit_luecke_oder_schrumpfen_faellt_raus():
    luecke = _panel([2010, 2011, 2012, 2014, 2015, 2016], [100e6, 110e6, 120e6, 130e6, 140e6, 150e6])
    schrumpf = _panel(range(2010, 2016), [150e6, 140e6, 130e6, 120e6, 110e6, 100e6])
    assert not sector_capital_per_revenue(luecke).get(sektor(3570), [])
    assert not sector_capital_per_revenue(schrumpf).get(sektor(3570), [])


def test_branch_check_warnt_unter_p25():
    bench = {"Tech": np.linspace(0.2, 1.0, 40)}
    seg = SegmentConfig(name="S", capital_per_revenue=DistributionConfig(fixed_value=0.1))
    (c,) = branch_check([seg], "Tech", bench)
    assert c.id == "13" and c.status == WARN and "Untergrenze" in c.detail


def test_branch_check_info_bei_kleinem_n_oder_ohne_sektor():
    assert branch_check([SegmentConfig(name="S")], None, {})[0].status == INFO
    assert branch_check([SegmentConfig(name="S")], "Tech", {"Tech": np.ones(10)})[0].status == INFO


def test_fenster_mit_5_prozent_faellt_raus_10_prozent_bleibt():
    s5 = _panel(range(2010, 2016), [100e6] * 5 + [105e6])
    s10 = _panel(range(2010, 2016), [100e6] * 5 + [110e6])
    assert not sector_capital_per_revenue(s5).get(sektor(3570), [])
    assert len(sector_capital_per_revenue(s10)[sektor(3570)]) == 1


def test_branch_check_info_bei_p25_nicht_positiv():
    bench = {"Tech": np.linspace(-0.5, 1.0, 40)}
    (c,) = branch_check([SegmentConfig(name="S")], "Tech", bench)
    assert c.status == INFO and "nicht aussagekräftig" in c.detail and "Tech" in c.detail


def test_evaluate_ladefehler_gibt_info_zeile(capsys, monkeypatch):
    import application.reinvest_benchmark as rb
    from application.research_kit import evaluate
    from tests.test_research_kit import _cfg

    def kaputt():
        raise OSError("kein Panel")
    monkeypatch.setattr(rb, "benchmark", kaputt)
    evaluate(_cfg(), 10.0, rdcf=[("WACC", None, -2.0, 2.0)])
    z = [x for x in capsys.readouterr().out.splitlines() if " C13 " in x]
    assert z and "Panel nicht verfügbar" in z[0]
