import numpy as np
import pytest

from domain.irr import R_MAX, equity_at, implied_irr, irr_summary
from domain.models import (
    CorporateBridgeConfig, DistributionConfig as D, DistributionType as T, RevenueGrowthMode,
    SegmentConfig, SimulationConfig, TerminalValueMethod,
)
from infrastructure.monte_carlo_engine import MonteCarloEngine

WACC = D(T.NORMAL, mean=0.08, std=0.01)   # gleiche Verteilung, aber je Segment eigene Ziehung


def _results(corp_costs=0.0):
    gordon_fade = SegmentConfig(
        name="A", base_revenue=1000.0, forecast_years=6, revenue_growth=D(T.PERT, low=0.0, mode=0.06, high=0.12),
        ebitda_margin=D(T.NORMAL, mean=0.30, std=0.03), wacc=WACC,
        terminal_growth_rate=D(T.PERT, low=0.01, mode=0.02, high=0.03),
        revenue_growth_mode=RevenueGrowthMode.FADE, ebitda_margin_terminal=D(T.NORMAL, mean=0.32, std=0.02))
    exit_mult = SegmentConfig(
        name="B", base_revenue=400.0, forecast_years=5, wacc=WACC, terminal_method=TerminalValueMethod.EXIT_MULTIPLE,
        exit_multiple=D(T.NORMAL, mean=9.0, std=1.0), ownership_share=0.6, subsidiary_net_debt=D(fixed_value=150.0))
    bridge = CorporateBridgeConfig(annual_corporate_costs=corp_costs, net_debt=800.0, shares_outstanding=50.0)
    cfg = SimulationConfig(n_simulations=4000, random_seed=7, segments=[gordon_fade, exit_mult], corporate_bridge=bridge)
    return MonteCarloEngine(cfg).run()


def test_rebuilt_equity_matches_engine_at_each_samples_wacc():
    # Ein Segment, keine Holdingkosten: Bewertung bei der gezogenen WACC muss die Engine exakt treffen.
    from domain.irr import segment_ev_at
    r = _results()
    for k in ("A", "B"):
        assert np.allclose(segment_ev_at(r.segment_cashflows[k], r.input_samples[f"{k} | WACC"]), r.segment_evs[k],
                           rtol=1e-10)


def test_ownership_subsidiary_debt_and_exit_multiple_against_engine():
    seg = SegmentConfig(name="B", base_revenue=400.0, forecast_years=5, wacc=WACC,
                        terminal_method=TerminalValueMethod.EXIT_MULTIPLE, exit_multiple=D(T.NORMAL, mean=9.0, std=1.0),
                        ownership_share=0.6, subsidiary_net_debt=D(T.NORMAL, mean=150.0, std=20.0))
    cfg = SimulationConfig(n_simulations=3000, random_seed=5, segments=[seg],
                           corporate_bridge=CorporateBridgeConfig(annual_corporate_costs=0.0, net_debt=200.0,
                                                                  shares_outstanding=30.0))
    r = MonteCarloEngine(cfg).run()
    assert np.allclose(implied_irr(r, r.price_per_share), r.input_samples["B | WACC"], atol=1e-8)


def test_price_equal_to_model_value_returns_that_samples_rate_single_rate_world():
    # Beide Segmente mit derselben WACC-Ziehung ⇒ Preis = Modellwert je Sample ⇒ IRR = diese WACC.
    cfg_seg_wacc = D(T.NORMAL, mean=0.08, std=0.01)
    seg = SegmentConfig(name="A", base_revenue=1000.0, forecast_years=6, wacc=cfg_seg_wacc,
                        revenue_growth=D(T.NORMAL, mean=0.05, std=0.02),
                        terminal_growth_rate=D(T.PERT, low=0.01, mode=0.02, high=0.03))
    cfg = SimulationConfig(n_simulations=3000, random_seed=3, segments=[seg],
                           corporate_bridge=CorporateBridgeConfig(annual_corporate_costs=0.0, net_debt=300.0,
                                                                  shares_outstanding=40.0))
    r = MonteCarloEngine(cfg).run()
    irr = implied_irr(r, r.price_per_share)
    assert np.allclose(irr, r.input_samples["A | WACC"], atol=1e-8)


def test_two_segments_exit_multiple_ownership_and_holding_costs_are_consistent():
    r = _results(corp_costs=40.0)
    price = 45.0
    irr = implied_irr(r, price)
    inside = irr < R_MAX - 1e-6
    # Bei der gefundenen Rate ergibt die Neubewertung genau den Preis (wo eine Wurzel existiert).
    assert np.allclose(equity_at(r, irr)[inside] / r.bridge_samples["aktien"][inside], price, atol=1e-6)
    # Höherer Preis ⇒ niedrigere Rendite, je Sample.
    assert np.all(implied_irr(r, 60.0) <= irr + 1e-12)


def test_summary_fields_and_edge_flags():
    r = _results()
    s = irr_summary(r, 45.0, rf=0.03)
    assert s["p5"] < s["p50"] < s["p95"] and s["vorsprung_p50"] == pytest.approx(s["p50"] - 0.03)
    assert s["anteil_am_rand"] == 0.0
    # Preis weit über jedem endlichen Wert ⇒ Rendite = Untergrenze (größtes ewiges Wachstum + 0,01 pp)
    g = r.segment_cashflows["A"].tv_g
    assert np.allclose(implied_irr(r, 1e9), g + 1e-4, atol=1e-9)


def test_hold_returns_median_surprise_one_and_leverage():
    from domain.irr import hold_returns
    r = _results()
    px = float(np.median(r.price_per_share))
    h = hold_returns(r, px, k_d=0.03, h=10)
    S = (h["R"] + 1) / (1 + h["irr_ek"]) ** 10
    assert np.mean(S > 1) == pytest.approx(0.5, abs=0.01)        # S > 1 ⇔ r_i > r̄ (Wert monoton in r)
    assert h["d_e"] == pytest.approx((800.0 - 0.4 * 150.0) / (px * 50.0))   # Fremdanteil Tochterschulden raus
    assert h["irr_ek"] == pytest.approx(h["irr"] + h["d_e"] * (h["irr"] - 0.03))
    assert h["irr_ek"] > h["irr"] > 0.03                          # Hebel bei r̄ > k_d erhöht die EK-Rendite
    assert hold_returns(r, px, k_d=h["irr"], h=10)["irr_ek"] == pytest.approx(h["irr"])   # k_d = r̄ ⇒ neutral
    assert h["am_rand"] == 0.0


def test_minorities_and_stakes_do_not_lever():
    from domain.irr import debt_like
    r = _results()
    base = debt_like(r)
    n = len(r.price_per_share)
    for k in ("minderheiten", "beteiligungen", "nicht_operativ"):
        r.bridge_samples[k] = np.full(n, 500.0)
    r.bridge_samples["pensionen"] = np.full(n, 100.0)
    assert debt_like(r) == pytest.approx(base + 100.0)


def test_bridge_assets_are_streams_so_rich_bridge_still_gives_finite_irr():
    # VW/Mercedes 11/2026: Beteiligungen größer als der Börsenwert. Fest gerechnet läge die Rendite am Rand (R_MAX);
    # als Ertragsstrom (zum Holding-Satz bewertet) sinkt ihr Wert mit r ⇒ endliche Rendite. Bei r = Holding-Satz
    # bleibt der Wert unverändert, negatives nicht-operatives (Rechtsrisiken) bleibt fest.
    r = _results()
    n = len(r.price_per_share)
    r0 = r.bridge_samples["diskont_holding"]
    r.bridge_samples["beteiligungen"] = np.full(n, 5000.0)
    r.bridge_samples["nicht_operativ"] = np.full(n, -300.0)
    base = equity_at(r, r0)
    assert np.allclose(base - equity_at(r, r0 + 0.05) > 0, True)                      # Wert fällt mit r
    r.bridge_samples["nicht_operativ"] = np.full(n, -600.0)
    assert np.allclose(equity_at(r, r0), base - 300.0)                                  # negativer Posten fest
    price = 0.5 * 5000.0 / float(np.median(r.bridge_samples["aktien"]))                 # Börsenwert < Beteiligungen
    irr = implied_irr(r, price)
    assert np.mean(irr >= R_MAX - 1e-6) < 0.05 and np.all(irr > r0)


def _mk_results(nd, mk=None, nd_pert=None, mk_pert=None):
    seg = SegmentConfig(name="A", base_revenue=1000.0, forecast_years=5, wacc=WACC,
                        ebitda_margin=D(T.NORMAL, mean=0.30, std=0.03),
                        terminal_growth_rate=D(T.PERT, low=0.01, mode=0.02, high=0.03))
    bridge = CorporateBridgeConfig(net_debt=nd, shares_outstanding=50.0, stochastic_net_debt=nd_pert,
                                   minimum_cash=mk or 0.0, stochastic_minimum_cash=mk_pert)
    return MonteCarloEngine(SimulationConfig(n_simulations=3000, random_seed=3, segments=[seg],
                                             corporate_bridge=bridge)).run()


def test_mindestkasse_fest_senkt_eigenkapital_um_genau_x():
    ohne, mit = _mk_results(800.0), _mk_results(800.0, mk=1000.0)
    assert np.allclose(ohne.equity_values - mit.equity_values, 1000.0)
    assert np.all(mit.bridge_samples["mindestkasse"] == 1000.0)
    assert mit.base_minimum_cash == pytest.approx(1000.0)


def test_mindestkasse_gleich_aufgeschlagenen_nettoschulden_aber_ohne_hebel():
    from domain.irr import debt_like
    a, b = _mk_results(1800.0), _mk_results(800.0, mk=1000.0)
    assert np.array_equal(a.price_per_share, b.price_per_share)
    assert debt_like(a) - debt_like(b) == pytest.approx(1000.0)
    r = np.full(len(a.price_per_share), 0.08)
    assert np.allclose(equity_at(a, r), equity_at(b, r))


def test_mindestkasse_stochastisch_verschiebt_zufallsfolge_nicht():
    p = D(T.PERT, low=600.0, mode=800.0, high=1100.0)
    a = _mk_results(800.0, nd_pert=p)
    b = _mk_results(800.0, nd_pert=p, mk=1000.0, mk_pert=D(T.PERT, low=500.0, mode=1000.0, high=1500.0))
    assert np.array_equal(a.bridge_samples["nettoschulden"], b.bridge_samples["nettoschulden"])
    assert np.array_equal(a.segment_evs["A"], b.segment_evs["A"])
    assert "Bridge | Mindestkasse" in b.input_samples


def test_irr_ohne_mindestkasse_schluessel():
    r = _mk_results(800.0)
    x = np.full(len(r.price_per_share), 0.08)
    vorher = equity_at(r, x)
    r.bridge_samples.pop("mindestkasse")
    assert np.array_equal(equity_at(r, x), vorher)


def test_ev_inputs_zaehlt_mindestkasse_wie_vorher_zu_den_schulden():
    # EV/EBITDA-Faktor ist auf der alten Definition kalibriert: Migration darf ihn nicht verschieben
    from application.portfolio_service import ev_inputs
    seg = SegmentConfig(name="A", base_revenue=1000.0, forecast_years=5, wacc=WACC)
    alt = SimulationConfig(segments=[seg], corporate_bridge=CorporateBridgeConfig(net_debt=1800.0))
    neu = SimulationConfig(segments=[seg], corporate_bridge=CorporateBridgeConfig(net_debt=800.0, minimum_cash=1000.0))
    assert ev_inputs(neu)["schulden"] == pytest.approx(ev_inputs(alt)["schulden"])
