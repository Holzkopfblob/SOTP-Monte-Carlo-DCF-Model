"""Laden alter/neuer Eingaben, Engine-Lauf mit c/RONIC/d, Kappung und Check 7."""
import math

import numpy as np
import pytest

from application.research_kit import FEST, build_config, d, segment
from application.scenario_service import apply_ops
from domain.checks import WARN, OK, config_checks, year1_fcff
from domain.models import DistributionConfig, SegmentConfig
from domain.reinvestment import C_MAX
from infrastructure.config_io import (
    apply_config, segment_config_from_state, simulation_config_from_state,
)
from infrastructure.monte_carlo_engine import MonteCarloEngine

BRIDGE = {**d("bridge_cc", FEST, 0.0), **d("bridge_cd", FEST, 9.0), **d("bridge_nd", FEST, 0.0),
          **d("bridge_sh", FEST, 100.0), "setup_ext_bridge": True}


def _seg(rg=10.0, tvg=2.5, cx=8.0, cx_t=6.0, wacc=8.0):
    f = lambda x: (FEST, x)  # noqa: E731
    return segment(0, "Seg", 1000, 5, 0.5, f(rg), f(20.0), f(22.0), f(4.0), f(4.0), f(25.0), f(25.0),
                   f(cx), f(cx_t), f(10.0), f(10.0), f(wacc), f(tvg))


def _cfg(seg, n=2000):
    return build_config(company="T", ccy="EUR", kurs=10.0, stichtag="2026-12-01", stand="t", basis="LTM",
                        bilanz="2026-09-30", segments=[seg], bridge=BRIDGE, corr={}, quellen={}, qv={},
                        szenarien=[], kd=(0.0, 25.0), n_sim=n)


def _state(seg, n=2000):
    return apply_config(_cfg(seg, n), {})


def _p50(state):
    r = MonteCarloEngine(simulation_config_from_state(state), diagnostics=False).run()
    return float(np.median(r.price_per_share))


def test_alter_state_behaelt_jahr1_fcff():
    seg = segment_config_from_state(_state(_seg()), 0)
    k = math.exp(-0.5)
    g1 = 0.025 + 0.075 * k
    rev1 = 1000 * (1 + g1)
    em1, cx1 = 0.22 + (0.20 - 0.22) * k, 0.06 + 0.02 * k
    alt = (em1 - 0.04) * rev1 * 0.75 + 0.04 * rev1 - cx1 * rev1 - 0.10 * (rev1 - 1000)
    assert year1_fcff(seg) == pytest.approx(alt, rel=1e-9)


def test_neue_kuerzel_werden_direkt_gelesen():
    st = {"seg_0_name": "N", "seg_0_growth_mode": _state(_seg())["seg_0_growth_mode"], "seg_0_param_fade": True,
          **d("s0_cpr", FEST, 0.8), **d("s0_ronic", FEST, 12.0), **d("s0_dcx", FEST, 1.0)}
    seg = segment_config_from_state(st, 0)
    assert seg.capital_per_revenue.fixed_value == 0.8
    assert seg.ronic_terminal is not None
    assert seg.ronic_terminal.fixed_value == pytest.approx(0.12)
    assert seg.maintenance_capex_pct.fixed_value == pytest.approx(0.01)


def test_neue_kuerzel_ohne_parameter_fade_kein_ronic():
    st = {"seg_0_name": "N", **d("s0_cpr", FEST, 0.8), **d("s0_ronic", FEST, 12.0)}
    assert segment_config_from_state(st, 0).ronic_terminal is None


def test_alter_state_ohne_parameter_fade_laeuft():
    st = _state(_seg())
    st["seg_0_param_fade"] = False
    r = MonteCarloEngine(simulation_config_from_state(st), diagnostics=False).run()
    assert np.isfinite(r.price_per_share).all()


def test_exit_multiple_mit_fade_laeuft():
    st = _state(_seg())
    st["seg_0_tv_method"] = "Exit-Multiple-Ansatz"
    st.update(d("s0_evm", FEST, 10.0))
    cfg = simulation_config_from_state(st)
    assert cfg.segments[0].ronic_terminal is not None
    r = MonteCarloEngine(cfg, diagnostics=False).run()
    assert np.isfinite(r.price_per_share).all()


def test_cx_shift_wirkt_weiter():
    st = _state(_seg())
    hoch = apply_ops(st, [{"muster": "s0_cx", "op": "+", "wert": 2.0}])[0]
    assert _p50(hoch) < _p50(st)


def test_c_pfad_wird_gekappt_start_nicht():
    # Kleines g1 mit hohem Capex: c1 > C_MAX wird in der Übersetzung gekappt; Pfad bleibt in [0, C_MAX]
    st = _state(_seg(rg=3.0, tvg=2.5, cx=30.0, cx_t=6.0))
    start = segment_config_from_state(st, 0).capital_per_revenue.fixed_value
    assert start > C_MAX                    # Startwert bleibt ungekappt, sonst trifft Jahr 1 nicht
    eng = MonteCarloEngine(simulation_config_from_state(st), diagnostics=False)
    eng.run()
    c = eng._cashflows["Seg"]
    assert np.isfinite(c.fcff).all()
    samples = eng._sample_segment(eng.config.segments[0], 50)
    cpath = samples["Kapital je Mehrumsatz"]
    assert cpath.min() >= 0.0 and cpath.max() <= C_MAX


def _check_seg(ronic, wacc=0.08, cpr=0.8, dcx=0.0, g=0.025):
    f = lambda x: DistributionConfig(fixed_value=x)  # noqa: E731
    return SegmentConfig(name="S", ebitda_margin=f(0.25), da_pct_revenue=f(0.04), tax_rate=f(0.25),
                         capital_per_revenue=f(cpr), ronic_terminal=None if ronic is None else f(ronic),
                         maintenance_capex_pct=f(dcx), wacc=f(wacc), terminal_growth_rate=f(g))


def test_check7_ronic_unter_wacc_warnt():
    cs = config_checks([_check_seg(0.05)])
    assert any(c.id == "7" and c.status == WARN and "vernichtet" in c.detail for c in cs)


def test_check7_ronic_ok():
    cs = [c for c in config_checks([_check_seg(0.10)]) if c.id == "7"]
    assert cs and cs[0].status == OK


def test_check7_ronic_zu_hoch_bei_kapitalintensiv_warnt():
    # Brutto-Capex = 0.04 + c_T·g/(1+g) + d >= 8 %: d = 0.05 reicht
    cs = config_checks([_check_seg(0.40, dcx=0.05)])
    assert any(c.id == "7" and c.status == WARN and "ronic" in c.detail.lower() for c in cs)


def test_check7_negatives_d_warnt():
    cs = config_checks([_check_seg(None, dcx=-0.01)])
    assert any(c.id == "7" and c.status == WARN and "Capex ≤ D&A" in c.detail for c in cs)


def test_check7_ohne_ronic_c_null_ok_hinweis():
    cs = [c for c in config_checks([_check_seg(None, cpr=0.0)]) if c.id == "7"]
    assert cs[0].status == OK and "kein Wachstumskapital" in cs[0].detail


@pytest.mark.parametrize("rg,tvg", [(1.2, 1.1), (0.0, 0.0)])
def test_jahr1_fcff_gleich_bei_kappung_und_kleinem_wachstum(rg, tvg):
    state = _state(_seg(rg=rg, tvg=tvg, cx=30.0, cx_t=6.0))
    seg = segment_config_from_state(state, 0)
    k = math.exp(-0.5)
    g1 = tvg / 100 + (rg - tvg) / 100 * k
    rev1 = 1000 * (1 + g1)
    em1, cx1 = 0.22 + (0.20 - 0.22) * k, 0.06 + 0.24 * k
    alt = (em1 - 0.04) * rev1 * 0.75 + 0.04 * rev1 - cx1 * rev1 - 0.10 * (rev1 - 1000)
    assert year1_fcff(seg) == pytest.approx(alt, rel=1e-9)
    res = MonteCarloEngine(simulation_config_from_state(state), diagnostics=False).run()
    cf = next(iter(res.segment_cashflows.values()))
    assert float(np.asarray(cf.fcff)[0, 0]) == pytest.approx(year1_fcff(seg), rel=1e-9)


def test_neuer_state_dcx_term_nur_mit_parameter_fade():
    s = segment(0, "N", 1000, 5, 0.5, (FEST, 5), (FEST, 20), (FEST, 20), (FEST, 4), (FEST, 4), (FEST, 25), (FEST, 25),
                None, None, None, None, (FEST, 8), (FEST, 2), cpr=(FEST, 0.8), ronic=(FEST, 12),
                dcx=(FEST, 1.0), dcx_t=(FEST, 0.0))
    assert s["s0_dcx_term_fixed"] == 0.0
    seg = segment_config_from_state(s, 0)
    assert seg.maintenance_capex_pct_terminal.fixed_value == 0.0
    s["seg_0_param_fade"] = False
    assert segment_config_from_state(s, 0).maintenance_capex_pct_terminal is None


def _seg_kapitalintensiv():
    """RONIC wird WACC (6 %): N_T = (0,50 − 0,10)·0,75 = 0,30, c_T = 1,02·0,30/0,06 = 5,1 > C_MAX."""
    f = lambda x: (FEST, x)  # noqa: E731
    return segment(0, "Seg", 1000, 5, 0.5, f(5.0), f(45.0), f(50.0), f(10.0), f(10.0), f(25.0), f(25.0),
                   f(25.0), f(22.0), f(10.0), f(10.0), f(6.0), f(2.0))


def test_ct_ueber_c_max_jahr1_und_endwert_stimmen():
    state = _state(_seg_kapitalintensiv())
    seg = segment_config_from_state(state, 0)
    k = math.exp(-0.5)
    g1 = 0.02 + 0.03 * k
    rev1 = 1000 * (1 + g1)
    em1, cx1 = 0.50 - 0.05 * k, 0.22 + 0.03 * k
    alt = (em1 - 0.10) * rev1 * 0.75 + 0.10 * rev1 - cx1 * rev1 - 0.10 * (rev1 - 1000)
    assert year1_fcff(seg) == pytest.approx(alt, rel=1e-9)
    eng = MonteCarloEngine(simulation_config_from_state(state), diagnostics=False)
    res = eng.run()
    cf = next(iter(res.segment_cashflows.values()))
    assert float(np.asarray(cf.fcff)[0, 0]) == pytest.approx(year1_fcff(seg), rel=1e-9)
    # Endwert-Zähler: NOPAT_{T+1}·(1 − g/RONIC) − d_T·Umsatz_{T+1}
    rev = 1000.0
    for t in range(1, 6):
        rev *= 1 + 0.02 + 0.03 * math.exp(-0.5 * t)
    rev_n = rev * 1.02
    r_t = 0.22 - 0.10 + 0.10 * 0.02 / 1.02
    d_t = r_t - 0.02 * 0.30 / 0.06
    erwartet = rev_n * (0.30 * (1 - 0.02 / 0.06) - d_t)
    assert float(np.asarray(cf.tv_num).ravel()[0]) == pytest.approx(erwartet, rel=1e-9)


def test_dcx_t_ohne_cpr_ist_fehler():
    f = lambda x: (FEST, x)  # noqa: E731
    with pytest.raises(ValueError):
        segment(0, "S", 1000, 5, 0.5, f(5), f(20), f(20), f(4), f(4), f(25), f(25), f(6), None, f(10), None,
                f(8), f(2), dcx_t=f(0.0))


def _neu(ronic):
    f = lambda x: (FEST, x)  # noqa: E731
    return segment(0, "N", 1000, 5, 0.5, f(5), f(20), f(20), f(4), f(4), f(25), f(25),
                   None, None, None, None, f(8), f(2), cpr=f(0.8), ronic=ronic)


def test_ronic_nicht_positiv_wird_beim_laden_abgelehnt():
    from application.research_kit import NORM
    for r in ((FEST, 0.0), (FEST, -5.0), (NORM, 8.0, 3.0)):   # NORMAL: Mittel − 3σ = −1 %
        with pytest.raises(ValueError, match="RONIC"):
            segment_config_from_state(_neu(r), 0)
    assert segment_config_from_state(_neu((FEST, 12.0)), 0).ronic_terminal.fixed_value == pytest.approx(0.12)


def test_engine_begrenzt_ronic_samples_auf_ein_prozent():
    from dataclasses import replace
    from domain.models import DistributionType
    from domain.reinvestment import RONIC_MIN
    cfg = simulation_config_from_state(_state(_seg()))
    seg = replace(cfg.segments[0], ronic_terminal=DistributionConfig(
        dist_type=DistributionType.LOGNORMAL, ln_mu=-700.0, ln_sigma=1.0))
    eng = MonteCarloEngine(replace(cfg, segments=[seg]), diagnostics=False)
    s = eng._sample_segment(seg, 50)
    c_t = s[eng._TERMINALS_KEY]["capital_per_revenue"]
    assert RONIC_MIN == 0.01
    # c_T = (1+g)·NOPAT/RONIC = 1,025·0,135/0,01 (em_T 22 %, da 4 %, tx 25 %, g 2,5 %)
    assert np.isfinite(c_t).all() and c_t == pytest.approx(1.025 * 0.135 / 0.01)


def test_check7_ronic_unendlich_ohne_dreifach_wacc_warnung():
    cs = [c for c in config_checks([_check_seg(math.inf, dcx=0.05)]) if c.id == "7"]
    assert cs[0].status == OK
    cs = [c for c in config_checks([_check_seg(math.inf, dcx=-0.01)]) if c.id == "7"]
    assert cs[0].status == WARN and "Capex ≤ D&A" in cs[0].detail


def test_check13_vergleicht_c1_plus_d_aufschlag_mit_panel():
    from domain.checks import INFO, branch_check
    bench = {"Tech": np.linspace(0.2, 1.0, 40)}   # P25 = 0,4
    f = lambda x: DistributionConfig(fixed_value=x)  # noqa: E731
    def seg(c, dd, g):
        return SegmentConfig(name="S", revenue_growth=f(g), capital_per_revenue=f(c), maintenance_capex_pct=f(dd))
    # c_1 allein (0,1) läge unter P25; mit d: 0,1 + 0,03·1,1/0,1 = 0,43 ≥ 0,4
    assert branch_check([seg(0.1, 0.03, 0.10)], "Tech", bench)[0].status == OK
    assert branch_check([seg(0.1, 0.02, 0.10)], "Tech", bench)[0].status == WARN   # 0,32
    c = branch_check([seg(0.1, 0.03, 0.005)], "Tech", bench)[0]
    assert c.status == INFO


def test_nicht_fade_gordon_endwert_nutzt_r_t_engine():
    f = lambda x: (FEST, x)  # noqa: E731
    s = segment(0, "Seg", 1000, 5, 0.5, f(10.0), f(20.0), f(20.0), f(5.0), f(5.0), f(25.0), f(25.0),
                f(8.0), f(8.0), f(10.0), f(10.0), f(8.0), f(2.0))
    s["seg_0_param_fade"] = False
    st = _state(s)
    seg = segment_config_from_state(st, 0)
    assert seg.ronic_terminal is None and seg.maintenance_capex_pct_terminal is not None
    k = math.exp(-0.5)
    g1 = 0.02 + 0.08 * k
    rev1 = 1000 * (1 + g1)
    alt = (0.20 - 0.05) * rev1 * 0.75 + 0.05 * rev1 - 0.08 * rev1 - 0.10 * (rev1 - 1000)
    assert year1_fcff(seg) == pytest.approx(alt, rel=1e-9)
    eng = MonteCarloEngine(simulation_config_from_state(st), diagnostics=False)
    cf = next(iter(eng.run().segment_cashflows.values()))
    assert float(np.asarray(cf.fcff)[0, 0]) == pytest.approx(alt, rel=1e-9)
    rev = 1000.0
    for t in range(1, 6):
        rev *= 1 + 0.02 + 0.08 * math.exp(-0.5 * t)
    rev_n = rev * 1.02
    erwartet = rev_n * ((0.20 - 0.05) * 0.75 - (0.08 - 0.05 + 0.10 * 0.02 / 1.02))
    assert float(np.asarray(cf.tv_num).ravel()[0]) == pytest.approx(erwartet, rel=1e-9)
