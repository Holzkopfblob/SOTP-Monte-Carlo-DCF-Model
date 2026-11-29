"""Centralized style and color tokens for Streamlit presentation (mirrors .streamlit/config.toml)."""

from __future__ import annotations

APP_LAYOUT = "wide"
APP_SIDEBAR_STATE = "expanded"

# Ink scale with a slight cobalt bias (neutrals lean toward the accent instead of pure grey).
INK = "#141c2b"          # text
INK_MUTED = "#5b6475"    # secondary text, chart labels
INK_FAINT = "#8a93a3"    # captions, axis ticks
LINE = "#e2e6ee"         # borders
GRID = "#eef0f4"         # chart grid
SURFACE_ALT = "#f3f5f9"  # quiet fills
ACCENT = "#2457c5"       # cobalt – the one accent
RAIL = "#0e1726"         # sidebar ink

METRIC_BORDER_COLOR_DCF = ACCENT   # kept for callers; metric cards no longer draw a colour bar

# German number format in every chart (decimal comma, thousands dot) plus the app font.
# "plotly_white+sotp" layers our tweaks over plotly_white; registered in presentation.charts.common.
PLOTLY_TEMPLATE = "plotly_white+sotp"
PLOTLY_SEPARATORS = ",."
PLOTLY_FONT = dict(family="IBM Plex Sans, Segoe UI, sans-serif", size=13, color=INK)

CHART_COLORS = {
    "primary": ACCENT,
    "secondary": "#e8853d",
    "positive": "#2f9e6e",
    "negative": "#d1495b",
    "neutral": "#8792a2",
    "accent": "#7a5cc7",
    "tertiary": "#2a9fb5",
    "quaternary": "#c95f9e",
    "danger_bg": "#fee0d2",
    "warning_bg": "#fff3cd",
    "success_bg": "#d4edda",
}
