"""Halbjahres-Endwert, wachsende Holdingkosten, Verlustvortrag."""
import numpy as np

from domain.irr import segment_ev_at
from domain.models import TerminalValueMethod
from domain.valuation import compute_corporate_costs_pv, compute_fcff_vectors, compute_segment_ev


def _a(x):
    return np.array([x], float)


def _ev(method=TerminalValueMethod.GORDON_GROWTH, margin=0.15, growth=0.02, **kw):
    return compute_segment_ev(1000.0, 5, _a(growth), _a(margin), _a(0.04), _a(0.25), _a(0.04), _a(0.0),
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
