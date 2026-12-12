"""Pult (web/): Routen gegen ein Test-Vault (Fixtures in conftest.py)."""
from __future__ import annotations

from fastapi.testclient import TestClient

from web.app import app


def test_static_und_plotly_ausgeliefert():
    c = TestClient(app)
    assert c.get("/static/pult.css").status_code == 200
    assert c.get("/plotly/plotly.min.js").status_code == 200
