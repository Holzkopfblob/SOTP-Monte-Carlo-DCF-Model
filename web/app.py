"""Pult: schnelle Leseoberfläche neben Streamlit (Port 8502). Start: scripts/start_web.ps1.

Liest nur über application/ und infrastructure/; einziger Schreibweg ist das Journal über den Orders-Lauf.
Spec: docs/superpowers/specs/2026-12-12-sotp-pult-frontend-design.md
"""
from __future__ import annotations

import json
import os
from datetime import date
from html import escape
from functools import lru_cache
from pathlib import Path

import pandas as pd
import plotly
import plotly.graph_objects as go
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from application.holdings_service import CASH
from application.portfolio_service import kurs_trigger, load_depot
from infrastructure import paths
from infrastructure.market_data import fetch_closes
from application.scenario_service import named_steps_for, walk
from presentation.charts import histogram_kde, valuation_timeline, waterfall_chart
from presentation.theme.tokens import CHART_COLORS
from presentation.format import eur, num, pct, short_name
from web import daten, lauf_job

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


def _kursverlauf(ticker: str, p50: float) -> str | None:
    """Kurs 3 Jahre mit waagrechter P50-Linie; None ohne Netz."""
    try:
        k = fetch_closes([ticker], years=3)[ticker].dropna()
    except Exception:  # Netz/Yahoo
        return None
    if k.empty:
        return None
    fig = go.Figure(go.Scatter(x=k.index, y=k.values, mode="lines", name="Kurs", line={"width": 1.6}))
    fig.add_hline(y=p50, line_dash="dash", annotation_text=f"P50 {num(p50, 2)}", annotation_position="top left")
    fig.update_layout(template="plotly_white+sotp", height=320, margin=dict(l=40, r=10, t=30, b=30), showlegend=False,
                      title="Kurs (Handelswährung) gegen fairen Wert")
    return fig_json(fig)


@app.get("/firma/{ticker}/simulation", response_class=HTMLResponse)
def firma_simulation(request: Request, ticker: str):
    f = daten.firma(ticker)
    if f is None:
        raise HTTPException(404)
    j = f["jetzt"]
    if j is None:
        return HTMLResponse("")
    r = daten.simuliere(j["pfad"], os.path.getmtime(j["pfad"]))
    vlines = {"Kurs bei Recherche": (j["kurs"], CHART_COLORS["negative"], "dash")} if j["kurs"] else None
    verteilung = fig_json(histogram_kde(r.price_per_share, "Fairer Wert je Aktie", "Wert je Aktie", vlines=vlines))
    bruecke = fig_json(waterfall_chart(
        r.base_segment_evs, r.base_corporate_costs_pv, r.base_net_debt, r.base_equity_value,
        minority_interests=r.base_minority_interests, pension_liabilities=r.base_pension_liabilities,
        non_operating_assets=r.base_non_operating_assets, associate_investments=r.base_associate_investments,
        subsidiary_minorities=r.base_subsidiary_minorities, ownership=r.segment_ownership))
    return templates.TemplateResponse(request, "_teile/simulation.html", {
        "verteilung": verteilung, "bruecke": bruecke, "kurs": _kursverlauf(f["ticker"], j["p50"])})


@app.get("/firma/{ticker}/bruecke", response_class=HTMLResponse)
def firma_bruecke(request: Request, ticker: str, a: str, b: str):
    """Überleitung zwischen zwei Bewertungsständen (scenario_service.walk, rechnet mehrere Simulationen)."""
    f = daten.firma(ticker)
    pfade = {v["datei"]: v["pfad"] for v in (f or {}).get("versionen", [])}
    if a not in pfade or b not in pfade:       # nur Dateien dieser Firma, kein freier Pfad
        raise HTTPException(404)
    cfg_a, cfg_b = (json.loads(Path(pfade[x]).read_text(encoding="utf-8")) for x in (a, b))
    try:
        w = walk(cfg_a, cfg_b, named_steps_for(cfg_a, cfg_b))
    except ValueError as e:
        return HTMLResponse(f'<p class="hinweis fehler">Benannter Schritt ungültig: {escape(str(e))}</p>')
    return templates.TemplateResponse(request, "_teile/bruecke.html", {"w": w})


def _orders_sicht(erg: dict) -> dict:
    """Tickets, Sparpläne, Ist→Ziel und Kursalarme aus einem Lauf."""
    t = erg["res"].table
    umsetzung = t["Umsetzung"] if "Umsetzung" in t else pd.Series("Order", index=t.index)
    o = t[(t["Firma"] != CASH) & (t["Order €"].abs() > 0.5) & (umsetzung != "Sparplan")]
    sparplaene = t[umsetzung == "Sparplan"]
    try:
        alarme = kurs_trigger(erg["positions"], erg["valuations"], t, erg["p"])
    except Exception:  # Alarme sind Zusatz; ein Fehler darf die Orders nicht verdecken
        alarme = pd.DataFrame()
    return {"verkaeufe": o[o["Order €"] < 0].sort_values("Order €").to_dict("records"),
            "kaeufe": o[o["Order €"] > 0].sort_values("Order €", ascending=False).to_dict("records"),
            "sparplaene": sparplaene.to_dict("records"),
            "titel": t[t["Firma"] != CASH].sort_values("Ziel-Gewicht", ascending=False).to_dict("records"),
            "cash": t[t["Firma"] == CASH].to_dict("records")[:1],
            "alarme": alarme.to_dict("records") if not alarme.empty else [],
            "hinweise": erg["res"].warnings, "kurse_zeit": erg["kurse_zeit"], "journal_fehler": erg.get("journal_fehler")}


@app.get("/orders", response_class=HTMLResponse)
def orders(request: Request):
    z = lauf_job.zustand()
    sicht = _orders_sicht(z["ergebnis"]) if z["ergebnis"] else None
    return templates.TemplateResponse(request, "orders.html", {"seite": "orders", "z": z, "o": sicht})


@app.post("/orders/lauf", response_class=HTMLResponse)
def orders_lauf(request: Request):
    if not lauf_job.starte(paths.depot()):
        return HTMLResponse('<p class="hinweis">Lauf läuft bereits.</p>', status_code=409)
    return orders_status(request)


@app.get("/orders/status", response_class=HTMLResponse)
def orders_status(request: Request):
    z = lauf_job.zustand()
    antwort = templates.TemplateResponse(request, "_teile/lauf_status.html", {"z": z})
    if not z["laeuft"] and request.headers.get("HX-Request") and request.url.path == "/orders/status":
        antwort.headers["HX-Refresh"] = "true"     # fertig ⇒ ganze Seite mit Ergebnis neu laden
    return antwort
