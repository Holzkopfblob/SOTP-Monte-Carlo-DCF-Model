"""Baustein 7 B: Anteil des Wachstumswerts im Gordon-Endwert (tv_f)."""
import numpy as np
import pytest

from domain.irr import segment_ev_at
from domain.models import TerminalValueMethod
from domain.valuation import compute_segment_ev

N, T = 3, 5
ONE = np.ones(N)
SS = {"ebitda_margin": 0.25 * ONE, "da_pct_revenue": 0.05 * ONE, "tax_rate": 0.25 * ONE,
      "capex_pct_revenue": 0.07 * ONE, "nwc_pct_delta_revenue": 0.10 * ONE}


def _ev(tv_f=1.0, steady=True, ss=SS):
    return compute_segment_ev(1000.0, T, 0.04 * ONE, 0.30 * ONE, 0.05 * ONE, 0.25 * ONE, 0.06 * ONE, 0.10 * ONE,
                              np.array([0.07, 0.08, 0.09]), TerminalValueMethod.GORDON_GROWTH, 0.02 * ONE, 0 * ONE,
                              decompose=True, terminal_params=ss if steady else None, tv_f=tv_f)


@pytest.mark.parametrize("steady", [True, False])
def test_f1_unchanged_f0_is_nopat_over_wacc_and_irr_consistent(steady):
    base = compute_segment_ev(1000.0, T, 0.04 * ONE, 0.30 * ONE, 0.05 * ONE, 0.25 * ONE, 0.06 * ONE, 0.10 * ONE,
                              np.array([0.07, 0.08, 0.09]), TerminalValueMethod.GORDON_GROWTH, 0.02 * ONE, 0 * ONE,
                              decompose=True, terminal_params=SS if steady else None)
    assert np.array_equal(_ev(1.0, steady).ev, base.ev)
    w = np.array([0.07, 0.08, 0.09])
    d0 = _ev(0.0, steady)
    if steady:
        nopat = 1000 * 1.04 ** T * 1.02 * 0.20 * 0.75
        assert np.allclose(d0.pv_tv * (1 + w) ** T, nopat / w)
    half = _ev(0.5, steady)
    assert np.allclose(half.pv_tv, (base.pv_tv + d0.pv_tv) / 2)
    for d in (d0, half):                                    # IRR-Neuberechnung trifft den Engine-EV bei r = WACC
        assert np.allclose(segment_ev_at(d, w), d.ev)


def test_f_pulls_value_destroying_tv_up():
    """Endwert-Capex weit über D&A ⇒ Gordon < NOPAT/WACC; f < 1 hebt ihn an."""
    ss = {**SS, "capex_pct_revenue": 0.25 * ONE}
    assert (_ev(0.0, ss=ss).pv_tv > _ev(1.0, ss=ss).pv_tv).all()
