"""Halbjahres-Endwert, wachsende Holdingkosten, Verlustvortrag."""
import numpy as np

from domain.irr import segment_ev_at
from domain.models import RevenueGrowthMode, TerminalValueMethod
from domain.valuation import compute_corporate_costs_pv, compute_fcff_vectors, compute_segment_ev


def _a(x):
    return np.array([x], float)


def _ev(method=TerminalValueMethod.GORDON_GROWTH, margin=0.15, growth=0.02, **kw):
    return compute_segment_ev(1000.0, 5, _a(growth), _a(margin), _a(0.04), _a(0.25), _a(0.0), _a(0.0),
                              _a(0.08), method, _a(0.02), _a(10.0), decompose=True, **kw)


def test_mid_year_gilt_auch_fuer_den_gordon_endwert():
    # konstantes Wachstum g = TV-g ⇒ der ganze DCF ist eine geometrische Reihe: EV = FCFF_1 / (r − g) · √(1+r)
    d = _ev()
    np.testing.assert_allclose(d.ev, d.fcff[:, 0] / (0.08 - 0.02) * np.sqrt(1.08))
    np.testing.assert_allclose(segment_ev_at(d, _a(0.08)), d.ev)


def test_exit_multiple_bleibt_auf_jahresende():
    mit = _ev(TerminalValueMethod.EXIT_MULTIPLE)
    ohne = _ev(TerminalValueMethod.EXIT_MULTIPLE, mid_year_convention=False)
    np.testing.assert_allclose(mit.pv_tv, ohne.pv_tv)
    np.testing.assert_allclose(segment_ev_at(mit, _a(0.08)), mit.ev)


def test_holdingkosten_wachsen():
    np.testing.assert_allclose(compute_corporate_costs_pv(50.0, _a(0.08), growth=0.02), 50 * 1.02 / 0.06)
    np.testing.assert_allclose(compute_corporate_costs_pv(50.0, _a(0.08), growth=0.02, mid_year=True),
                               50 * 1.02 / 0.06 * np.sqrt(1.08))


def test_verlustvortrag_wird_verrechnet():
    # EBIT: −100, +60, +60 bei 25 % Steuer ⇒ Jahr 2 steuerfrei, Jahr 3 nur 20 steuerpflichtig
    margin = np.array([[-0.10, 0.06, 0.06]])
    fcff, _, _ = compute_fcff_vectors(1000.0, 3, _a(0.0), margin, _a(0.0), _a(0.25), _a(0.0), _a(0.0))
    np.testing.assert_allclose(fcff, [[-100.0, 60.0, 55.0]])


def test_vortrag_wird_nicht_im_endwert_verewigt():
    # Verlust in Jahr 1–4, Gewinn in Jahr 5 (voll durch Vortrag gedeckt): der Endwert zahlt trotzdem Steuer
    margin = np.array([[-0.5, -0.5, -0.5, -0.5, 0.15]])
    d = compute_segment_ev(
        1000.0, 5, _a(0.0), margin, _a(0.0), _a(0.25), _a(0.0), _a(0.0), _a(0.08),
        TerminalValueMethod.GORDON_GROWTH, _a(0.02), _a(10.0), decompose=True)
    np.testing.assert_allclose(d.fcff[0, -1], 150.0)
    np.testing.assert_allclose(d.tv_num, 150.0 * 0.75 * 1.02)


def test_reinvestition_folgt_dem_umsatzzuwachs():
    fcff, _, rev = compute_fcff_vectors(1000.0, 2, _a(0.10), _a(0.20), _a(0.0), _a(0.0), _a(0.5), _a(0.01),
                                        growth_mode=RevenueGrowthMode.CONSTANT)
    np.testing.assert_allclose(fcff[0], [220 - 0.5 * 100 - 11, 242 - 0.5 * 110 - 12.1])


def test_schock_kostet_kapital_schrumpfen_gibt_frei_d_bleibt():
    up = np.full((1, 2), 0.05); down = -up
    base, _, _ = compute_fcff_vectors(1000.0, 2, _a(0.0), _a(0.2), _a(0.0), _a(0.0), _a(1.0), _a(0.02))
    hi, _, _ = compute_fcff_vectors(1000.0, 2, _a(0.0), _a(0.2), _a(0.0), _a(0.0), _a(1.0), _a(0.02), g_shock=up)
    lo, _, _ = compute_fcff_vectors(1000.0, 2, _a(0.0), _a(0.2), _a(0.0), _a(0.0), _a(1.0), _a(0.02), g_shock=down)
    assert hi[0, 0] < base[0, 0] < lo[0, 0]          # Mehrwachstum kostet, Schrumpfen setzt frei
    np.testing.assert_allclose(base[0], [200 - 20, 200 - 20])   # ΔUmsatz 0 ⇒ nur d


def test_gordon_endwert_ist_nopat_mal_eins_minus_g_durch_ronic():
    ronic, g = 0.12, 0.02
    n_m = (0.15 - 0.04) * 0.75
    c_t = (1 + g) * n_m / ronic
    d = compute_segment_ev(1000.0, 5, _a(g), _a(0.15), _a(0.04), _a(0.25), _a(c_t), _a(0.0), _a(0.08),
                           TerminalValueMethod.GORDON_GROWTH, _a(g), _a(10.0), decompose=True,
                           terminal_params={"capital_per_revenue": _a(c_t)})
    nopat_t1 = d.revenue[0, -1] * (1 + g) * n_m
    np.testing.assert_allclose(d.tv_num, nopat_t1 * (1 - g / ronic))


def test_endwert_setzt_bei_negativem_g_kein_kapital_frei():
    d = compute_segment_ev(1000.0, 5, _a(0.0), _a(0.15), _a(0.04), _a(0.25), _a(2.0), _a(0.01), _a(0.08),
                           TerminalValueMethod.GORDON_GROWTH, _a(-0.01), _a(10.0), decompose=True)
    rev_t1 = d.revenue[0, -1] * 0.99
    np.testing.assert_allclose(d.tv_num, rev_t1 * (0.11 * 0.75 - 0.01))
