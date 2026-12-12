"""Summary metric card row."""

from __future__ import annotations

from collections.abc import Sequence

import streamlit as st


MetricTriplet = tuple[str, str, str | None]


def render_summary_cards(items: Sequence[MetricTriplet]) -> None:
    """Render a summary metric card row."""
    if not items:
        return
    for col, (label, value, delta) in zip(st.columns(len(items)), items):
        col.metric(label, value, delta=delta)
