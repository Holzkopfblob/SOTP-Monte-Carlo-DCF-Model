"""Common chart constants and layout helpers."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import plotly.io as pio

from presentation.theme.tokens import (
    CHART_COLORS, GRID, INK, INK_FAINT, INK_MUTED, LINE, PLOTLY_FONT, PLOTLY_SEPARATORS, PLOTLY_TEMPLATE,
)

# Recessive axes and grid, white hover card with hairline border, titles in the condensed heading face.
_AXIS = dict(gridcolor=GRID, linecolor=LINE, zeroline=False, tickfont=dict(color=INK_FAINT, size=12),
             title=dict(font=dict(color=INK_MUTED, size=12)))
pio.templates["sotp"] = go.layout.Template(layout=dict(
    separators=PLOTLY_SEPARATORS, font=PLOTLY_FONT,
    title=dict(font=dict(family="IBM Plex Sans Condensed, IBM Plex Sans, sans-serif", size=16, color=INK),
               x=0, xanchor="left"),
    hoverlabel=dict(bgcolor="white", bordercolor=LINE, font=dict(family=PLOTLY_FONT["family"], size=13, color=INK)),
    legend=dict(font=dict(size=12, color=INK_MUTED)),
    xaxis=_AXIS, yaxis=_AXIS,
))
pio.templates.default = PLOTLY_TEMPLATE

COLORS = {
    "primary": CHART_COLORS["primary"],
    "secondary": CHART_COLORS["secondary"],
    "positive": CHART_COLORS["positive"],
    "negative": CHART_COLORS["negative"],
    "neutral": CHART_COLORS["neutral"],
    "accent": CHART_COLORS["accent"],
}

TEMPLATE = PLOTLY_TEMPLATE


def p1_p99_range(values, *keep: float, pad: float = 0.04) -> list[float]:
    """x-axis range P1–P99 (extreme tails hide the shape), widened so reference lines in *keep* stay visible."""
    lo, hi = (float(v) for v in np.percentile(values, [1, 99]))
    lo, hi = min([lo, *keep]), max([hi, *keep])
    d = (hi - lo) * pad or 1.0
    return [lo - d, hi + d]


def hex_to_rgba(hex_color: str, alpha: float) -> str:
    """Convert #RRGGBB to rgba(r, g, b, a) string for Plotly."""
    h = hex_color.lstrip("#")
    r = int(h[0:2], 16)
    g = int(h[2:4], 16)
    b = int(h[4:6], 16)
    return f"rgba({r}, {g}, {b}, {alpha})"

PALETTE_EXTENDED = [
    COLORS["primary"],
    COLORS["secondary"],
    COLORS["positive"],
    COLORS["negative"],
    COLORS["accent"],
    COLORS["neutral"],
    CHART_COLORS["tertiary"],
    CHART_COLORS["quaternary"],
]


def apply_figure_defaults(
    fig: go.Figure,
    *,
    title: str,
    xaxis_title: str | None = None,
    yaxis_title: str | None = None,
    height: int = 480,
    margin_top: int = 60,
    margin_bottom: int = 40,
    showlegend: bool | None = None,
) -> go.Figure:
    """Apply standard figure defaults for consistent appearance."""
    update_kwargs: dict = {
        "title": title,
        "template": TEMPLATE,
        "height": height,
        "margin": dict(t=margin_top, b=margin_bottom),
    }
    if xaxis_title is not None:
        update_kwargs["xaxis_title"] = xaxis_title
    if yaxis_title is not None:
        update_kwargs["yaxis_title"] = yaxis_title
    if showlegend is not None:
        update_kwargs["showlegend"] = showlegend

    fig.update_layout(**update_kwargs)
    return fig
