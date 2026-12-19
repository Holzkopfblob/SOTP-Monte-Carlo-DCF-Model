import math

import pytest

from domain.models import DistributionConfig, DistributionType
from domain.reinvestment import C_MAX, terminal_capital_per_revenue, translate_legacy


def F(x):
    return DistributionConfig(fixed_value=x)


B = dict(cx=F(0.08), cx_term=F(0.06), nwc=F(0.10), nwc_term=F(0.10),
         em=F(0.20), em_term=F(0.22), da=F(0.04), da_term=F(0.04),
         tx=F(0.25), tx_term=F(0.25), revenue_growth=F(0.10), terminal_growth=F(0.025),
         wacc=0.08, fade_speed=0.5, growth_fade=True, gordon=True)


def test_endwert_reinvestition_bleibt_gleich():
    r = translate_legacy(**B)
    g, n_t = 0.025, (0.22 - 0.04) * 0.75
    alt = 0.06 - 0.04 + 0.10 * g / (1 + g)
    c_t = terminal_capital_per_revenue(r.ronic_terminal.fixed_value, g, 0.22, 0.04, 0.25)
    neu = c_t * g / (1 + g) + r.maintenance_capex_pct.fixed_value
    assert neu == pytest.approx(alt)
    assert r.ronic_terminal.fixed_value == pytest.approx(g * n_t / alt)
    assert r.maintenance_capex_pct.fixed_value == 0.0


def test_jahr1_reinvestition_bleibt_gleich():
    r = translate_legacy(**B)
    k = math.exp(-0.5)
    g1 = 0.025 + (0.10 - 0.025) * k
    cx1, nwc1 = 0.06 + (0.08 - 0.06) * k, 0.10
    c_t = terminal_capital_per_revenue(r.ronic_terminal.fixed_value, 0.025, 0.22, 0.04, 0.25)
    c1 = c_t + (r.capital_per_revenue.representative_value() - c_t) * k
    assert c1 * g1 / (1 + g1) == pytest.approx((cx1 - 0.04) + nwc1 * g1 / (1 + g1))


def test_ronic_unter_wacc_wird_dauer_capex():
    r = translate_legacy(**(B | {"cx_term": F(0.12)}))
    assert r.ronic_terminal.fixed_value == pytest.approx(0.08)
    assert r.maintenance_capex_pct.fixed_value > 0


def test_keine_nettoinvestition_ronic_unendlich():
    r = translate_legacy(**(B | {"cx_term": F(0.03), "nwc_term": F(0.0)}))
    assert math.isinf(r.ronic_terminal.fixed_value)
    assert r.maintenance_capex_pct.fixed_value == pytest.approx(0.03 - 0.04)


def test_c1_wird_gekappt():
    r = translate_legacy(**(B | {"revenue_growth": F(0.012), "terminal_growth": F(0.012),
                                 "cx": F(0.30)}))
    k = math.exp(-0.5)
    c_t = terminal_capital_per_revenue(r.ronic_terminal.fixed_value, 0.012, 0.22, 0.04, 0.25)
    assert c_t + (r.capital_per_revenue.representative_value() - c_t) * k <= C_MAX + 1e-9
    assert "c1_gekappt" in r.flags


def test_c1_gekappt_jahr1_genau_c_max():
    r = translate_legacy(**(B | {"revenue_growth": F(0.012), "terminal_growth": F(0.012),
                                 "cx": F(0.30)}))
    k = math.exp(-0.5)
    c_t = terminal_capital_per_revenue(r.ronic_terminal.fixed_value, 0.012, 0.22, 0.04, 0.25)
    c_start = r.capital_per_revenue.representative_value()
    assert c_t + (c_start - c_t) * k == pytest.approx(C_MAX)
    assert c_start > C_MAX


def test_kleines_wachstum_c1_gleich_ct():
    z = B | {"revenue_growth": F(0.0), "terminal_growth": F(0.0)}
    r = translate_legacy(**z)
    k = math.exp(-0.5)
    c_t = terminal_capital_per_revenue(r.ronic_terminal.fixed_value, 0.0, 0.22, 0.04, 0.25)
    assert "g1_klein" in r.flags
    assert c_t + (r.capital_per_revenue.representative_value() - c_t) * k == pytest.approx(float(c_t))
    r0 = translate_legacy(**(z | {k_: None for k_ in ("cx_term", "nwc_term", "em_term", "da_term", "tx_term")}))
    assert r0.ronic_terminal is None and r0.capital_per_revenue.representative_value() == 0.0


def test_ohne_parameter_fade():
    r = translate_legacy(**(B | {k: None for k in ("cx_term", "nwc_term", "em_term", "da_term", "tx_term")}))
    assert r.ronic_terminal is None and r.capital_per_revenue.representative_value() >= 0


def test_cx_verteilung_wird_linear_uebertragen():
    pert = DistributionConfig(dist_type=DistributionType.PERT, low=0.07, mode=0.08, high=0.09)
    r = translate_legacy(**(B | {"cx": pert}))
    c = r.capital_per_revenue
    k = math.exp(-0.5)
    g1 = 0.025 + (0.10 - 0.025) * k
    assert c.dist_type == DistributionType.PERT
    assert (c.high - c.low) == pytest.approx(0.02 * (1 + g1) / g1)


def test_lognormal_wird_fest():
    ln = DistributionConfig(dist_type=DistributionType.LOGNORMAL, ln_mu=math.log(0.08), ln_sigma=0.1)
    r = translate_legacy(**(B | {"cx": ln}))
    assert r.capital_per_revenue.dist_type == DistributionType.FIXED and "verteilung_fest" in r.flags


@pytest.mark.parametrize("rg,tvg,cx", [(0.012, 0.012, 0.30), (0.0, 0.0, 0.08)])
def test_jahr1_gleich_bei_kappung_und_kleinem_wachstum(rg, tvg, cx):
    z = B | {"revenue_growth": F(rg), "terminal_growth": F(tvg), "cx": F(cx)}
    r = translate_legacy(**z)
    k = math.exp(-0.5)
    g1 = tvg + (rg - tvg) * k
    c_t = terminal_capital_per_revenue(r.ronic_terminal.fixed_value, tvg, 0.22, 0.04, 0.25)
    c1 = min(max(c_t + (r.capital_per_revenue.representative_value() - c_t) * k, 0.0), C_MAX)
    d_t = r.maintenance_capex_pct_terminal.fixed_value
    d1 = d_t + (r.maintenance_capex_pct.fixed_value - d_t) * k
    cx1 = 0.06 + (cx - 0.06) * k
    assert c1 * g1 / (1 + g1) + d1 == pytest.approx((cx1 - 0.04) + 0.10 * g1 / (1 + g1))


def test_ungekappt_d_bleibt_konstant():
    r = translate_legacy(**B)
    assert r.maintenance_capex_pct.fixed_value == pytest.approx(r.maintenance_capex_pct_terminal.fixed_value)
    assert r.flags == ()


def test_terminal_c_wirft_bei_ronic_nicht_positiv():
    for r in (0.0, -0.05):
        with pytest.raises(ValueError):
            terminal_capital_per_revenue(r, 0.02, 0.2, 0.04, 0.25)


def test_ohne_fade_gordon_endwert_reinvestition_ist_r_t():
    z = dict(B, cx=F(0.08), da=F(0.05), nwc=F(0.10), revenue_growth=F(0.10), terminal_growth=F(0.02),
             growth_fade=False, **{k: None for k in ("cx_term", "nwc_term", "em_term", "da_term", "tx_term")})
    z["em"] = F(0.20)
    r = translate_legacy(**z)
    g, g1 = 0.02, 0.10
    r_t = 0.08 - 0.05 + 0.10 * g / (1 + g)
    r_1 = 0.08 - 0.05 + 0.10 * g1 / (1 + g1)
    c1 = r.capital_per_revenue.fixed_value
    assert r.ronic_terminal is None
    assert c1 * g / (1 + g) + r.maintenance_capex_pct_terminal.fixed_value == pytest.approx(r_t)
    assert c1 * g1 / (1 + g1) + r.maintenance_capex_pct.fixed_value == pytest.approx(r_1)
