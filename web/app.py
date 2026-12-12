"""Pult: schnelle Leseoberfläche neben Streamlit (Port 8502). Start: scripts/start_web.ps1.

Liest nur über application/ und infrastructure/; einziger Schreibweg ist das Journal über den Orders-Lauf.
Spec: docs/superpowers/specs/2026-12-12-sotp-pult-frontend-design.md
"""
from __future__ import annotations

from pathlib import Path

import plotly
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from presentation.format import eur, num, pct, short_name

HIER = Path(__file__).parent

app = FastAPI(title="SOTP Pult", docs_url=None, redoc_url=None)
app.mount("/static", StaticFiles(directory=HIER / "static"), name="static")
# Plotly.js aus dem installierten Python-Paket: Browser- und Python-Version passen immer zusammen.
app.mount("/plotly", StaticFiles(directory=Path(plotly.__file__).parent / "package_data"), name="plotly")

templates = Jinja2Templates(directory=HIER / "templates")
templates.env.filters.update(num=num, pct=pct, eur=eur, kurz=short_name)
