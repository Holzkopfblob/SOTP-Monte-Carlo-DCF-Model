"""
Tests for presentation.ui_helpers – distribution input renderer & exports.

For Streamlit widget functions we can only test the non-UI parts.
"""
from __future__ import annotations

import pytest

from presentation.ui_helpers import DIST_OPTIONS, render_info_box
from domain.models import DistributionType


class TestDistOptions:
    def test_all_types_covered(self):
        """DIST_OPTIONS must contain a label for every DistributionType."""
        for dt in DistributionType:
            assert dt.value in DIST_OPTIONS, f"{dt.value} missing from DIST_OPTIONS"

    def test_no_duplicates(self):
        assert len(DIST_OPTIONS) == len(set(DIST_OPTIONS))


class _DummyExpander:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class TestInfoRegistry:
    def test_render_info_box_uses_registry_text(self, monkeypatch):
        calls: list[str] = []

        monkeypatch.setattr("presentation.ui_helpers.st.expander", lambda _title: _DummyExpander())
        monkeypatch.setattr("presentation.ui_helpers.st.markdown", lambda text: calls.append(text))

        render_info_box("fcff")

        assert len(calls) == 1
        assert "Free Cash Flow to Firm" in calls[0]
