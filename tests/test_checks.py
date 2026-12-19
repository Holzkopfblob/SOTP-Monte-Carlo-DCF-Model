"""Tests for domain.checks – plausibility checks (synthetic numbers only)."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from domain.checks import FAIL, INFO, OK, WARN, config_checks, result_checks, roic_is_artifact, year1_fcff
from domain.models import (
    CorporateBridgeConfig, DistributionConfig, RevenueGrowthMode, SegmentConfig, SimulationConfig,
)


def F(v):
    return DistributionConfig(fixed_value=v)


def _cfg(*segs, corp=0.0):
    return SimulationConfig(n_simulations=10, segments=list(segs),
                            corporate_bridge=CorporateBridgeConfig(annual_corporate_costs=corp))


def _by(checks, cid):
    return [c for c in checks if c.id == cid]


class TestCheck4:
    def test_spread_thresholds(self):
        ok = SegmentConfig(name="a", wacc=F(0.07), terminal_growth_rate=F(0.02))
        warn = SegmentConfig(name="b", wacc=F(0.035), terminal_growth_rate=F(0.02))
        fail = SegmentConfig(name="c", wacc=F(0.02), terminal_growth_rate=F(0.02))
        st = [c.status for c in _by(config_checks([ok, warn, fail]), "4")]
        assert st == [OK, WARN, FAIL]


class TestCheck7:
    def test_negative_permanent_capex_warns(self):
        # Alt: End-D&A 12 % über End-Capex 11 % bei g 2 % (Telekom 05.11.2026). Neu: Dauer-Capex d < 0 bei g > 0.
        seg = SegmentConfig(name="us", revenue_growth_mode=RevenueGrowthMode.FADE,
                            da_pct_revenue=F(0.15), da_pct_revenue_terminal=F(0.12),
                            ebitda_margin_terminal=F(0.4), terminal_growth_rate=F(0.02),
                            ronic_terminal=F(0.10), maintenance_capex_pct=F(-0.01))
        c = _by(config_checks([seg]), "7")[0]
        assert c.status == WARN and "Capex ≤ D&A" in c.detail

    def test_reasonable_ronic_ok(self):
        # NOPAT (0.40 − 0.12) × 0.7 = 19.6 %, g 1 %, RONIC 10 % > WACC 7 % und < 3 × WACC
        seg = SegmentConfig(name="us", revenue_growth_mode=RevenueGrowthMode.FADE, wacc=F(0.07),
                            da_pct_revenue_terminal=F(0.12), ebitda_margin_terminal=F(0.40),
                            tax_rate_terminal=F(0.30), terminal_growth_rate=F(0.01), ronic_terminal=F(0.10))
        assert _by(config_checks([seg]), "7")[0].status == OK

    def test_growth_almost_without_capital_warns(self):
        # Telko-Muster (DTE Germany): RONIC ≈ 70 % bei kapitalintensivem Geschäft (Brutto-Capex ≈ 12 %)
        seg = SegmentConfig(name="de", revenue_growth_mode=RevenueGrowthMode.FADE, wacc=F(0.07),
                            da_pct_revenue_terminal=F(0.117), ebitda_margin_terminal=F(0.403),
                            tax_rate_terminal=F(0.30), terminal_growth_rate=F(0.018), ronic_terminal=F(0.70))
        c = _by(config_checks([seg]), "7")[0]
        assert c.status == WARN and "neues Kapital" in c.detail

    def test_ronic_threshold_is_three_wacc(self):
        def seg(ronic):  # WACC 8 % ⇒ Grenze 24 %
            return SegmentConfig(name="x", revenue_growth_mode=RevenueGrowthMode.FADE, wacc=F(0.08),
                                 da_pct_revenue_terminal=F(0.10), ebitda_margin_terminal=F(0.10 + 0.20 / 0.75),
                                 tax_rate_terminal=F(0.25), terminal_growth_rate=F(0.02), ronic_terminal=F(ronic))
        assert _by(config_checks([seg(0.267)]), "7")[0].status == WARN
        assert _by(config_checks([seg(0.222)]), "7")[0].status == OK

    def test_asset_light_growth_no_warning(self):
        # Software-Muster: Brutto-Capex ≈ 3,5 % ⇒ hoher RONIC ist plausibel, keine Warnung
        seg = SegmentConfig(name="sw", revenue_growth_mode=RevenueGrowthMode.FADE, wacc=F(0.08),
                            da_pct_revenue_terminal=F(0.025), ebitda_margin_terminal=F(0.38),
                            tax_rate_terminal=F(0.25), terminal_growth_rate=F(0.03), ronic_terminal=F(0.80))
        assert _by(config_checks([seg]), "7")[0].status == OK

    def test_no_growth_no_warning(self):
        seg = SegmentConfig(name="flat", da_pct_revenue=F(0.06), terminal_growth_rate=F(0.0))
        assert _by(config_checks([seg]), "7")[0].status == OK


class TestRoicArtifact:
    def test_zero_growth_is_artifact(self):
        assert roic_is_artifact(SegmentConfig(revenue_growth=F(0.0)))

    def test_negative_reinvestment_is_artifact(self):
        assert roic_is_artifact(SegmentConfig(revenue_growth=F(0.05), capital_per_revenue=F(0.0),
                                              maintenance_capex_pct=F(-0.02)))

    def test_heavy_capital_with_growth_is_real(self):
        # SpaceX SI-like: hohes Kapital je Mehrumsatz, Wachstum positiv → Warnung bleibt
        assert not roic_is_artifact(SegmentConfig(revenue_growth=F(0.30), capital_per_revenue=F(2.0)))


class TestYear1Fcff:
    def test_constant_growth_by_hand(self):
        seg = SegmentConfig(base_revenue=1000.0, revenue_growth=F(0.10), ebitda_margin=F(0.30),
                            da_pct_revenue=F(0.05), tax_rate=F(0.20), capital_per_revenue=F(0.8),
                            maintenance_capex_pct=F(0.01))
        # rev 1100; EBIT 275; NOPAT 220; − c·ΔUmsatz 0,8·100 − d·Umsatz 0,01·1100 = 129
        assert year1_fcff(seg) == pytest.approx(129.0)

    def test_parameter_fade_applies_in_year_1(self):
        base = dict(base_revenue=1000.0, revenue_growth=F(0.0), da_pct_revenue=F(0.0), tax_rate=F(0.0),
                    capital_per_revenue=F(0.0), maintenance_capex_pct=F(0.0), fade_speed=0.5,
                    revenue_growth_mode=RevenueGrowthMode.FADE, terminal_growth_rate=F(0.0))
        seg = SegmentConfig(ebitda_margin=F(0.40), ebitda_margin_terminal=F(0.20), **base)
        expected = 1000.0 * (0.20 + 0.20 * np.exp(-0.5))
        assert year1_fcff(seg) == pytest.approx(expected)

    def test_c_year1_is_faded_and_clipped(self):
        # c-Start 3,84 fadet auf c_T (RONIC 10 %); Jahr 1 liegt genau bei C_MAX, Pfad über 3 wird gekappt
        base = dict(base_revenue=1000.0, revenue_growth=F(0.10), ebitda_margin=F(0.20), da_pct_revenue=F(0.04),
                    tax_rate=F(0.25), fade_speed=0.5, revenue_growth_mode=RevenueGrowthMode.FADE,
                    terminal_growth_rate=F(0.025), ronic_terminal=F(0.10), ebitda_margin_terminal=F(0.20),
                    da_pct_revenue_terminal=F(0.04), tax_rate_terminal=F(0.25))
        k = np.exp(-0.5)
        c_t = 1.025 * 0.16 * 0.75 / 0.10
        start = c_t + (3.0 - c_t) / k
        seg = SegmentConfig(capital_per_revenue=F(start), **base)
        g1 = 0.025 + 0.075 * k
        expected = 1000 * (1 + g1) * 0.16 * 0.75 - 3.0 * 1000 * g1
        assert year1_fcff(seg) == pytest.approx(expected)


def _results(price, tv=0.5, pvd=0.1, name="a"):
    return SimpleNamespace(price_per_share=np.array([price]),
                           segment_tv_ev_ratios={name: np.array([tv])},
                           segment_prob_value_destruction={name: pvd})


class TestResultChecks:
    def test_tv_ev_and_roic_and_fair_value(self):
        seg = SegmentConfig(name="a", revenue_growth=F(0.05))
        ch = result_checks(_cfg(seg), _results(30.0, tv=0.82, pvd=0.9), {"kurs_bei_recherche": 15.0})
        assert _by(ch, "5")[0].status == WARN
        assert _by(ch, "6")[0].status == WARN
        assert _by(ch, "9")[0].status == WARN

    def test_roic_artifact_is_info_not_warning(self):
        seg = SegmentConfig(name="a", revenue_growth=F(0.0))
        ch = result_checks(_cfg(seg), _results(10.0, pvd=0.9))
        assert _by(ch, "6")[0].status == INFO

    def test_roic_artifact_without_warning_stays_ok(self):
        seg = SegmentConfig(name="a", revenue_growth=F(0.0))
        assert _by(result_checks(_cfg(seg), _results(10.0, pvd=0.0)), "6")[0].status == OK

    def test_fcff_vs_ist(self):
        seg = SegmentConfig(base_revenue=1000.0, revenue_growth=F(0.10), ebitda_margin=F(0.30),
                            da_pct_revenue=F(0.05), tax_rate=F(0.20), capital_per_revenue=F(0.8),
                            maintenance_capex_pct=F(0.01))
        cfg = _cfg(seg, corp=19.0)  # model 129 − 19 = 110
        assert _by(result_checks(cfg, _results(1.0), ist_fcff=105.0), "11")[0].status == OK
        assert _by(result_checks(cfg, _results(1.0), ist_fcff=90.0), "11")[0].status == WARN
        assert _by(result_checks(cfg, _results(1.0), ist_fcff=60.0), "11")[0].status == FAIL
        assert _by(result_checks(cfg, _results(1.0)), "11")[0].status == INFO
