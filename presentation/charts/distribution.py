"""Distribution-oriented charts."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from scipy.stats import gaussian_kde

from presentation.format import num

from .common import COLORS, apply_figure_defaults


def _short_num(v: float) -> str:
    return num(v, 0 if abs(v) >= 1_000 else 1)


def histogram_kde(
    values: np.ndarray,
    title: str,
    x_label: str = "Wert",
    n_bins: int = 80,
    color: str = COLORS["primary"],
    vlines: dict | None = None,
    show_percentile_lines: bool = True,
) -> go.Figure:
    """Histogram overlaid with a Kernel Density Estimate curve."""
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=values,
        nbinsx=n_bins,
        name="Häufigkeit",
        marker_color=color,
        opacity=0.7,
        histnorm="probability density",
    ))

    try:
        kde = gaussian_kde(values, bw_method="scott")
        x_range = np.linspace(np.percentile(values, 0.5), np.percentile(values, 99.5), 500)
        fig.add_trace(go.Scatter(
            x=x_range,
            y=kde(x_range),
            mode="lines",
            name="KDE",
            line=dict(color=COLORS["secondary"], width=2.5),
        ))
    except Exception:
        pass

    if vlines:
        for label, (val, clr, dash) in vlines.items():
            fig.add_vline(
                x=val,
                line_dash=dash,
                line_color=clr,
                line_width=2,
                annotation_text=label,
                annotation_position="bottom right",   # oben stehen P5/P50/P95, sonst überlappen die Beschriftungen
                annotation_font_size=10,
            )

    if show_percentile_lines:
        # Labels left of P5 / right of P95 so the three never collide.
        for q, dash_style, pos in [(5, "dot", "top left"), (50, "solid", "top"), (95, "dot", "top right")]:
            val = float(np.percentile(values, q))
            fig.add_vline(
                x=val,
                line_dash=dash_style,
                line_color=COLORS["negative"],
                annotation_text=f"P{q}: {_short_num(val)}",
                annotation_position=pos,
                annotation_font_size=11,
            )

    apply_figure_defaults(fig, title=title, xaxis_title=x_label, yaxis_title="Häufigkeit", height=480, margin_top=50)
    fig.update_yaxes(showticklabels=False)  # density values carry no meaning for the reader
    fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1))
    return fig



