"""
Tests for presentation.charts – chart functions return valid Plotly figures.

We do NOT test visual correctness (that's Plotly's job), only that:
- Functions return go.Figure
- No exceptions on valid input
- Dead-code functions are confirmed removed after cleanup
"""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import pytest

from presentation.charts import (
    histogram_kde,
    waterfall_chart,
)


@pytest.fixture
def sample_values():
    return np.random.default_rng(42).normal(100, 15, 5_000)


class TestHistogramKDE:
    def test_returns_figure(self, sample_values):
        fig = histogram_kde(sample_values, "Test", "X")
        assert isinstance(fig, go.Figure)

    def test_custom_vlines(self, sample_values):
        vlines = {"Ref": (100.0, "#ff0000", "dash")}
        fig = histogram_kde(sample_values, "Test", "X", vlines=vlines)
        assert isinstance(fig, go.Figure)

    def test_no_percentile_lines(self, sample_values):
        fig = histogram_kde(sample_values, "T", "X", show_percentile_lines=False)
        assert isinstance(fig, go.Figure)






class TestWaterfallChart:
    def test_basic(self):
        fig = waterfall_chart(
            {"Seg A": 500.0, "Seg B": 300.0},
            corporate_costs_pv=55.6,
            net_debt=200.0,
            equity_value=544.4,
        )
        assert isinstance(fig, go.Figure)

    def test_extended_bridge(self):
        fig = waterfall_chart(
            {"S1": 1000.0},
            corporate_costs_pv=100.0,
            net_debt=300.0,
            equity_value=450.0,
            minority_interests=50.0,
            pension_liabilities=30.0,
            non_operating_assets=20.0,
            associate_investments=10.0,
        )
        assert isinstance(fig, go.Figure)










class TestDeadCodeRemoved:
    """Verify dead-code wrappers have been removed."""

    def test_fv_vs_price_removed(self):
        from presentation import charts
        assert not hasattr(charts, "fv_vs_price_chart")

    def test_return_distribution_chart_removed(self):
        from presentation import charts
        assert not hasattr(charts, "return_distribution_chart")

    def test_price_histogram_removed(self):
        from presentation import charts
        assert not hasattr(charts, "price_histogram"), (
            "price_histogram was a thin wrapper – use histogram_kde directly"
        )

    def test_sotp_treemap_removed(self):
        from presentation import charts
        assert not hasattr(charts, "sotp_treemap"), (
            "sotp_treemap was removed in Phase 1 cleanup"
        )


# ── Phase 2: New chart smoke tests ───────────────────────────────────────













def test_wasserfall_zeigt_mindestkasse():
    from presentation.charts.allocation import waterfall_chart
    fig = waterfall_chart({"A": 1000.0}, 0.0, 100.0, 850.0, minimum_cash=50.0)
    assert "Mindestkasse" in list(fig.data[0].x)
    assert "Mindestkasse" not in list(waterfall_chart({"A": 1000.0}, 0.0, 100.0, 900.0).data[0].x)
