"""Pult: schnelle Leseoberfläche neben Streamlit (Port 8502). Start: scripts/start_web.ps1.

Liest nur über application/ und infrastructure/; einziger Schreibweg ist das Journal über den Orders-Lauf.
Spec: docs/superpowers/specs/2026-12-12-sotp-pult-frontend-design.md
"""
from __future__ import annotations

from datetime import date
from functools import lru_cache
from pathlib import Path

import plotly
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from application.portfolio_service import load_depot
from infrastructure import paths
from infrastructure.market_data import fetch_closes
from presentation.charts import valuation_timeline
from presentation.format import eur, num, pct, short_name
from web import daten

HIER = Path(__file__).parent

app = FastAPI(title="SOTP Pult", docs_url=None, redoc_url=None)
app.mount("/static", StaticFiles(directory=HIER / "static"), name="static")
# Plotly.js aus dem installierten Python-Paket: Browser- und Python-Version passen immer zusammen.
app.mount("/plotly", StaticFiles(directory=Path(plotly.__file__).parent / "package_data"), name="plotly")

templates = Jinja2Templates(directory=HIER / "templates")
templates.env.filters.update(num=num, pct=pct, eur=eur, kurz=short_name)


def tm(iso: str | None) -> str:
    """'2026-12-11' → '11.12.'"""
    return f"{iso[8:10]}.{iso[5:7]}." if iso and len(iso) >= 10 else "–"


def sid(ticker: str) -> str:
    """Ticker als HTML-id (Punkt würde im CSS-Selektor als Klasse gelesen: RHM.DE)."""
    return "".join(c if c.isalnum() else "_" for c in ticker)


templates.env.filters.update(tm=tm, sid=sid)


@app.get("/", response_class=HTMLResponse)
def start(request: Request):
    return templates.TemplateResponse(request, "start.html", {"seite": "start", "lb": daten.lagebild()})


@lru_cache(maxsize=4)
def _verlaeufe(tickers: tuple[str, ...], tag: date) -> dict[str, list[float]]:   # tag nur als Cache-Schlüssel
    kurse = fetch_closes(list(tickers), years=1)
    return {t: kurse[t].dropna().tail(90).tolist() for t in tickers if t in kurse}


def _spark(werte: list[float], b: int = 80, h: int = 20) -> str:
    if len(werte) < 2:
        return ""
    lo, hi = min(werte), max(werte)
    sp = (hi - lo) or 1.0
    pts = " ".join(f"{i * b / (len(werte) - 1):.1f},{h - 1 - (v - lo) / sp * (h - 2):.1f}" for i, v in enumerate(werte))
    return f'<svg class="spark" viewBox="0 0 {b} {h}" aria-hidden="true"><polyline points="{pts}"/></svg>'


@app.get("/teil/sparks", response_class=HTMLResponse)
def sparks():
    """Kursverlauf 90 Tage je Titel als Out-of-band-Zellen (#spark-<ticker>); ohne Netz leer."""
    tickers = tuple(sorted(q["ticker"] for q in load_depot(paths.depot()).get("positionen") or []))
    try:
        verl = _verlaeufe(tickers, date.today())
    except Exception:  # Netz/Yahoo: Sparklines sind Zierde, die Seite darf daran nicht scheitern
        verl = {}
    return "".join(f'<td id="spark-{sid(t)}" hx-swap-oob="true">{_spark(verl.get(t, []))}</td>' for t in tickers)


def fig_json(fig) -> str:
    return fig.to_json()


@app.get("/firma/{ticker}", response_class=HTMLResponse)
def firmenseite(request: Request, ticker: str):
    f = daten.firma(ticker)
    if f is None:
        raise HTTPException(404, f"{ticker} steht nicht im Depot")
    zeitleiste = None
    if len(f["versionen"]) > 1:
        v = f["versionen"]
        zeitleiste = fig_json(valuation_timeline([x["stichtag"] for x in v], [x["p5"] for x in v],
                                                 [x["p50"] for x in v], [x["p95"] for x in v],
                                                 [x["kurs"] for x in v]))
    return templates.TemplateResponse(request, "firma.html", {"seite": "firma", "f": f, "zeitleiste": zeitleiste})
