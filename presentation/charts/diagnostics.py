"""Diagnostics and quality-related charts."""

from __future__ import annotations

import plotly.graph_objects as go


from .common import COLORS, apply_figure_defaults



def valuation_timeline(
    labels: list[str],
    p5: list[float],
    p50: list[float],
    p95: list[float],
    market_prices: list[float | None] | None = None,
    y_label: str = "Preis je Aktie",
) -> go.Figure:
    """Median with P5–P95 range per saved version, optional market price."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=labels,
        y=p50,
        mode="lines+markers",
        name="Median (P50)",
        line=dict(color=COLORS["primary"], width=2.5),
        marker=dict(size=9),
        error_y=dict(
            type="data", symmetric=False,
            array=[hi - mid for hi, mid in zip(p95, p50)],
            arrayminus=[mid - lo for lo, mid in zip(p5, p50)],
            color=COLORS["primary"], thickness=1.5, width=8,
        ),
        hovertemplate="%{x}<br>P50: %{y:,.2f}<extra></extra>",
    ))
    if market_prices and any(p is not None for p in market_prices):
        fig.add_trace(go.Scatter(
            x=labels,
            y=market_prices,
            mode="markers",
            name="Kurs bei Recherche",
            marker=dict(color=COLORS["secondary"], size=10, symbol="diamond"),
        ))
    apply_figure_defaults(
        fig,
        title="Bewertung über die Zeit (Balken = P5–P95)",
        xaxis_title="Version",
        yaxis_title=y_label,
        height=420,
    )
    fig.update_xaxes(type="category")
    return fig
