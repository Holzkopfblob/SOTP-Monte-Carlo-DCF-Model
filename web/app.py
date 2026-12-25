"""Pult: die SOTP-App (Port 8501). Start: scripts/start_app.ps1.

Rechnet nur über application/, domain/ und presentation/charts. Schreibt das Journal (Orders-Lauf) und depot.json
(Seite Depot, über web/pflege.py mit Prüfung der Änderungszeit).
Specs: docs/superpowers/specs/2026-12-12-sotp-pult-frontend-design.md, 2026-12-12-eine-app-design.md
"""
from __future__ import annotations

import json
import os
from datetime import date, timedelta
from html import escape
from functools import lru_cache, partial
from urllib.parse import parse_qsl, quote
from pathlib import Path

import numpy as np
import pandas as pd
import plotly
import plotly.graph_objects as go
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from application.holdings_service import CASH
from application.portfolio_service import (
    find_valuations, journal_auswertung, journal_path, journal_titel, kurse_eur_tr, load_depot, load_journal,
)
from application.calibration_service import (
    URTEIL_AB, convergence, evaluate, load_realisierungen, missing_actuals, sammelstand,
)
from domain.calibration import summarize
from presentation.charts.calibration import interval_chart, pit_histogram, sammel_chart
from domain.base_rates import SEKTOREN
from domain.ledger import TYPEN
from infrastructure import paths
from infrastructure.market_data import fetch_closes, fetch_roh_bereinigt
from application.holdings_service import (
    beitrag_je_titel, depot_verlauf, geldgewichtet, gewichte_verlauf, kurse_je_stueck, werte_je_titel,
)
from domain.beta import MARKET_TICKER
from presentation.charts.portfolio import beitrag_chart, ergebnis_chart, gewichte_chart, treffer_chart, verlauf_chart
from application.scenario_service import named_steps_for, walk
from presentation.charts import histogram_kde, valuation_timeline, waterfall_chart
from presentation.theme.tokens import CHART_COLORS
from presentation.format import eur, num, pct, short_name
from web import daten, lauf_job, pflege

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
# Neuer Dateistand ⇒ neue Adresse, sonst behält der Browser das alte Skript/CSS
templates.env.globals["v"] = int(max(f.stat().st_mtime for f in (Path(__file__).parent / "static").iterdir()))


@app.get("/", response_class=HTMLResponse)
def start(request: Request):
    return templates.TemplateResponse(request, "start.html", {"seite": "start", "lb": daten.lagebild(closes=_sprungkurse())})


@lru_cache(maxsize=4)
def _closes(tickers: tuple[str, ...], tag: date) -> pd.DataFrame:   # tag nur als Cache-Schlüssel
    return fetch_closes(list(tickers), years=1)


def _sprungkurse() -> pd.DataFrame | None:
    """Kurse für die Kurssprung-Prüfung; None ohne Netz (die Startseite sagt das dann)."""
    tickers = tuple(sorted(q["ticker"] for q in load_depot(paths.depot()).get("positionen") or []))
    try:
        return _closes(tickers, date.today())
    except Exception:  # Netz/Yahoo
        return None


@lru_cache(maxsize=4)
def _verlaeufe(tickers: tuple[str, ...], tag: date) -> dict[str, list[float]]:   # tag nur als Cache-Schlüssel
    kurse = _closes(tickers, tag)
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


@app.get("/firma/{ticker}", response_class=HTMLResponse)
def firmenseite(request: Request, ticker: str):
    f = daten.firma(ticker)
    if f is None:
        raise HTTPException(404, f"{ticker} steht nicht im Depot")
    zeitleiste = None
    if len(f["versionen"]) > 1:
        v = f["versionen"]
        zeitleiste = valuation_timeline([x["stichtag"] for x in v], [x["p5"] for x in v],
                                        [x["p50"] for x in v], [x["p95"] for x in v],
                                        [x["kurs"] for x in v]).to_json()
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
    fig.update_layout(template="plotly_white+sotp", height=480, margin=dict(l=40, r=10, t=30, b=30), showlegend=False,
                      title="Kurs (Handelswährung) gegen fairen Wert")
    return fig.to_json()


@app.get("/firma/{ticker}/simulation", response_class=HTMLResponse)
def firma_simulation(request: Request, ticker: str):
    f = daten.firma(ticker)
    if f is None:
        raise HTTPException(404)
    j = f["jetzt"]
    if j is None:
        return HTMLResponse("")
    r = daten.simuliere(j["pfad"], os.path.getmtime(j["pfad"]))
    neu = float(np.median(r.price_per_share))   # gespeichertes Ergebnis kann vor einer Änderung am Rechenkern entstanden sein
    abw = neu / j["p50"] - 1 if j["p50"] else 0.0
    vlines = {"Kurs bei Recherche": (j["kurs"], CHART_COLORS["negative"], "dash")} if j["kurs"] else None
    verteilung = histogram_kde(r.price_per_share, "Fairer Wert je Aktie", "Wert je Aktie", vlines=vlines).to_json()
    bruecke = waterfall_chart(
        r.base_segment_evs, r.base_corporate_costs_pv, r.base_net_debt, r.base_equity_value,
        minority_interests=r.base_minority_interests, pension_liabilities=r.base_pension_liabilities,
        non_operating_assets=r.base_non_operating_assets, associate_investments=r.base_associate_investments,
        minimum_cash=getattr(r, "base_minimum_cash", 0.0),   # Test-Stubs/ältere Ergebnisse ohne das Feld
        subsidiary_minorities=r.base_subsidiary_minorities, ownership=r.segment_ownership).to_json()
    return templates.TemplateResponse(request, "_teile/simulation.html", {
        "verteilung": verteilung, "bruecke": bruecke, "kurs": _kursverlauf(f["ticker"], neu),
        "neu": neu, "abw": abw})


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
    titel = t[t["Firma"] != CASH].sort_values("Ziel-Gewicht", ascending=False).to_dict("records")
    return {"puffer": daten.puffer_je_firma(load_depot(paths.depot()), titel),
            "verkaeufe": o[o["Order €"] < 0].sort_values("Order €").to_dict("records"),
            "kaeufe": o[o["Order €"] > 0].sort_values("Order €", ascending=False).to_dict("records"),
            "sparplaene": sparplaene.to_dict("records"),
            "titel": titel,
            "cash": t[t["Firma"] == CASH].to_dict("records")[:1],
            "alarme": erg.get("alarme"), "alarme_fehler": erg.get("alarme_fehler"),   # None = rechnet noch (lauf_job)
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


# ── Depot-Pflege: schlichte Formulare, POST → 303 (PRG); Bearbeiten/Löschbestätigung per Query ────────────────────
BRANCHEN = ["", *sorted({n for *_, n in SEKTOREN if n != "Finanz"} | {"Sonstige"})]


async def _formular(request: Request) -> dict[str, str]:
    # parse_qsl statt request.form(): das bräuchte python-multipart
    return dict(parse_qsl((await request.body()).decode("utf-8"), keep_blank_values=True))


def _zahl_q(request: Request, k: str) -> int | None:
    v = request.query_params.get(k, "")
    return int(v) if v.isdigit() else None


def _depot_seite(request: Request, status: int = 200, fehler: str | None = None, ziel: str | None = None,
                 formular: dict | None = None, hinweis: str | None = None):
    p = paths.depot()
    d = pflege.roh(p)
    pos = d.get("positionen") or []
    abgeleitet = load_depot(p).get("positionen") or []
    vals = find_valuations(d.get("bewertungen_ordner", ""))
    tx = sorted(enumerate(d.get("transaktionen") or []), key=lambda e: str(e[1].get("datum") or ""), reverse=True)
    edit_tx, edit_pos = _zahl_q(request, "tx"), _zahl_q(request, "pos")
    if ziel and ziel.startswith("tx-") and ziel[3:].isdigit():
        edit_tx = int(ziel[3:])
    if ziel and ziel.startswith("pos-") and ziel[4:].isdigit():
        edit_pos = int(ziel[4:])
    return templates.TemplateResponse(request, "depot.html", {
        "seite": "depot", "d": d, "stand": pflege.stand(p), "tx": tx,
        "pos": list(zip(range(len(pos)), pos, abgeleitet)),
        "gebucht": {t.get("ticker") for t in d.get("transaktionen") or []},
        "tickers": sorted({x.get("ticker") for x in pos if x.get("ticker")}),
        "namen": {x["ticker"]: x.get("firma") or "" for x in pos if x.get("ticker")},
        "firmen": sorted(set(vals) | {x.get("firma") for x in pos if x.get("firma")}),
        "dateien": {f: [v.name for v in vs] for f, vs in vals.items()},
        "branchen": BRANCHEN, "typen": TYPEN, "edit_tx": edit_tx, "edit_pos": edit_pos,
        "weg_tx": _zahl_q(request, "weg_tx"), "weg_pos": _zahl_q(request, "weg_pos"),
        "fehler": fehler, "ziel": ziel, "formular": formular or {}, "hinweis": hinweis,
        "ok": request.query_params.get("ok")}, status_code=status)


@app.get("/depot", response_class=HTMLResponse)
def depot(request: Request):
    return _depot_seite(request)


async def _speichere(request: Request, ziel: str, ok: str, aenderung):
    """aenderung(form) liefert fn(depot); Ungueltig ⇒ 422 mit Eingaben, Konflikt ⇒ 409 mit frischem Stand."""
    form = await _formular(request)
    try:
        stand = int(form.get("stand", ""))
    except ValueError:
        stand = -1
    try:
        pflege.aendere(paths.depot(), stand, aenderung(form))
    except pflege.Konflikt as e:
        return _depot_seite(request, 409, hinweis=str(e))
    except pflege.Ungueltig as e:
        return _depot_seite(request, 422, fehler=str(e), ziel=ziel, formular=form)
    return RedirectResponse("/depot?ok=" + quote(ok), status_code=303)


@app.post("/depot/transaktion")
async def tx_neu(request: Request):
    return await _speichere(request, "tx-neu", "Transaktion erfasst.",
                            lambda f: partial(pflege.setze_transaktion, i=None, tx=pflege.transaktion(f)))


@app.post("/depot/transaktion/{i}")
async def tx_aendern(request: Request, i: int):
    return await _speichere(request, f"tx-{i}", "Transaktion geändert.",
                            lambda f: partial(pflege.setze_transaktion, i=i, tx=pflege.transaktion(f)))


@app.post("/depot/transaktion/{i}/loeschen")
async def tx_loeschen(request: Request, i: int):
    return await _speichere(request, "tx-weg", "Transaktion gelöscht.", lambda f: partial(pflege.loesche_transaktion, i=i))


@app.post("/depot/position")
async def pos_neu(request: Request):
    return await _speichere(request, "pos-neu", "Position angelegt.",
                            lambda f: partial(pflege.setze_position, i=None, pos=pflege.position(f)))


@app.post("/depot/position/{i}")
async def pos_aendern(request: Request, i: int):
    return await _speichere(request, f"pos-{i}", "Position geändert.",
                            lambda f: partial(pflege.setze_position, i=i, pos=pflege.position(f)))


@app.post("/depot/position/{i}/loeschen")
async def pos_loeschen(request: Request, i: int):
    return await _speichere(request, "pos-weg", "Position gelöscht.", lambda f: partial(pflege.loesche_position, i=i))


@app.post("/depot/konto")
async def konto(request: Request):
    return await _speichere(request, "konto", "Konto gespeichert.", lambda f: partial(pflege.setze_konto, k=pflege.konto(f)))


# ── Entwicklung: Depot aus dem Transaktionsbuch gegen dieselben Käufe im Weltmarkt-ETF ────────────────────────────
@lru_cache(maxsize=4)
def _roh_bereinigt(tickers: tuple[str, ...], start: str, tag: date):   # tag nur als Cache-Schlüssel
    roh, ber = fetch_roh_bereinigt(list(tickers), start)
    if MARKET_TICKER not in ber or ber[MARKET_TICKER].dropna().empty:   # yfinance offline wirft nicht, liefert leer
        raise ConnectionError("keine Kurse von Yahoo")   # Ausnahme statt Rückgabe: lru_cache merkt sich nichts
    return roh, ber


@app.get("/entwicklung", response_class=HTMLResponse)
def entwicklung(request: Request):
    return templates.TemplateResponse(request, "entwicklung.html", {"seite": "entwicklung"})


@app.get("/entwicklung/teil", response_class=HTMLResponse)
def entwicklung_teil(request: Request):
    d = load_depot(paths.depot())
    tx = [t for t in d.get("transaktionen") or [] if t.get("datum") and t.get("ticker")]
    if not tx:
        return HTMLResponse('<p class="hinweis">Noch keine Transaktionen – der Verlauf entsteht aus dem Transaktionsbuch '
                            '(Seite <a href="/depot">Depot</a>).</p>')
    tickers = tuple(sorted({str(t["ticker"]) for t in tx}))
    try:
        roh, ber = _roh_bereinigt(tickers, min(str(t["datum"]) for t in tx), date.today())
        kurse = kurse_je_stueck(roh, list(tickers))
        v = depot_verlauf(tx, kurse, ber[MARKET_TICKER])
        werte, fluss = werte_je_titel(tx, kurse)
    except Exception as e:   # yfinance offline/geändert: Hinweis statt Fehlerseite
        return HTMLResponse(f'<p class="hinweis">Kursverlauf gerade nicht abrufbar ({escape(type(e).__name__)}). '
                            'Später erneut versuchen.</p>')
    if v.empty:
        return HTMLResponse('<p class="hinweis">Für die Transaktionen liegen noch keine Kurse vor.</p>')
    positionen = d.get("positionen") or []
    w = gewichte_verlauf(werte, {p["ticker"]: p.get("gruppe") or "" for p in positionen})
    tief = v["Rückgang vom Hoch €"].idxmin()   # nach € ranken: in % dominierte sonst die winzige Anfangsphase
    return templates.TemplateResponse(request, "_teile/entwicklung.html", {
        "z": v.iloc[-1], "gg": geldgewichtet(v), "start": v.index[0], "tief": tief, "rueck": v.loc[tief],
        "fehlt": [t for t in tickers if t not in kurse or kurse[t].dropna().empty],
        "b_summe": float(beitrag_je_titel(werte, fluss).sum()),
        "verlauf": verlauf_chart(v).to_json(), "ergebnis": ergebnis_chart(v).to_json(),
        "beitrag": beitrag_chart(beitrag_je_titel(werte, fluss), {p["ticker"]: p["firma"] for p in positionen}).to_json(),
        "gewichte": gewichte_chart(w).to_json() if not w.empty else None})


# ── Treffsicherheit: Kalibrierung (Prognose gegen Ist) und Entscheidungsjournal (Lauf gegen ETF) ──────────────────
def _ordner() -> Path:
    return Path(load_depot(paths.depot()).get("bewertungen_ordner", ""))


@lru_cache(maxsize=4)
def _evaluate(csv_pfad: str, mtime: float, ordner: str) -> pd.DataFrame:   # mtime nur als Cache-Schlüssel
    return evaluate(load_realisierungen(csv_pfad), ordner)


@lru_cache(maxsize=4)
def _letzte_kurse(tickers: tuple[str, ...], tag: date) -> dict[str, float]:   # tag nur als Cache-Schlüssel
    closes = fetch_closes(list(tickers))
    return {t: float(closes[t].dropna().iloc[-1]) for t in tickers if t in closes and not closes[t].dropna().empty}


@app.get("/treffsicherheit", response_class=HTMLResponse)
def treffsicherheit(request: Request):
    depot = load_depot(paths.depot())
    termine = paths.research() / "termine.csv"
    fehlt = pd.DataFrame()
    if termine.exists():
        fehlt = missing_actuals(pd.read_csv(termine, sep=";", dtype=str, keep_default_na=False),
                                load_realisierungen(_ordner() / "realisierungen.csv"), depot.get("positionen", []),
                                date.today().isoformat())
    heute = date.today().isoformat()
    s = sammelstand(_ordner(), heute)
    return templates.TemplateResponse(request, "treffsicherheit.html", {
        "seite": "treffsicherheit", "fehlt": fehlt.to_dict("records"), "live_k": _live_k(), "sammel": s, "schwelle": URTEIL_AB,
        "sammel_fig": sammel_chart(s["belegt"], s["kommend"], heute, URTEIL_AB).to_json() if s and s["kommend"] else None})


def _live_k() -> dict | None:
    """live_k.json (Spec 2026-12-14) für den Block „Modellvertrauen k“; fehlt oder kaputt ⇒ None."""
    import json

    from application.live_k import LIVE_K_DATEI
    from infrastructure.sec_xbrl import data_dir
    try:
        return json.loads((data_dir() / LIVE_K_DATEI).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


@app.get("/treffsicherheit/kalibrierung", response_class=HTMLResponse)
def kalibrierung(request: Request):
    csv_pfad = _ordner() / "realisierungen.csv"
    if not csv_pfad.exists():
        return HTMLResponse('<p class="hinweis">Noch keine realisierten Werte (realisierungen.csv neben den Bewertungen).</p>')
    ev = _evaluate(str(csv_pfad), csv_pfad.stat().st_mtime, str(_ordner()))
    ok, bad = ev[ev["fehler"] == ""].copy(), ev[ev["fehler"] != ""]
    s = summarize(ok["pit"].tolist())
    return templates.TemplateResponse(request, "_teile/kalibrierung.html", {
        "s": s, "lesart": daten.lesart(ok, s), "ok": ok.to_dict("records"),
        "bad": list(zip(bad["firma"], bad["fehler"])),
        "intervall": interval_chart(ok).to_json() if len(ok) else None,
        "pit": pit_histogram(ok["pit"].tolist()).to_json() if len(ok) else None})


def _konvergenz(depot: dict) -> dict:
    tick = {p["firma"]: p["ticker"] for p in depot.get("positionen", [])}
    register = _ordner() / "annahmen_register.csv"
    if not register.exists() or not tick:
        return {"hinweis": "Register oder Depot-Ticker fehlen."}
    try:
        px = _letzte_kurse(tuple(sorted(set(tick.values()))), date.today())
    except Exception as e:   # offline
        return {"hinweis": f"Kurse nicht abrufbar ({type(e).__name__})."}
    return {"zeilen": convergence(register, {f: px[t] for f, t in tick.items() if t in px}).to_dict("records")}


def _journal(depot_pfad: Path, lauf: str | None) -> dict:
    j = load_journal(journal_path(depot_pfad))
    if j.empty:
        return {}
    paare = dict(zip(j["ticker"].astype(str), j["firma"].astype(str)))
    start = (date.fromisoformat(str(j["datum"].min())[:10]) - timedelta(days=7)).isoformat()   # Puffer für Feiertage
    try:
        roh, ber = _roh_bereinigt(tuple(sorted(paare)), start, date.today())
    except Exception as e:   # offline / Yahoo geändert
        return {"hinweis": f"Journal: Kurse ab {start} nicht abrufbar ({type(e).__name__})."}
    kurse = kurse_eur_tr(roh, ber, daten.waehrungen(paare))
    a = journal_auswertung(j, kurse)
    if a.empty:
        return {}
    laeufe = sorted(a["Datum"].astype(str))
    lauf = lauf if lauf in laeufe else laeufe[0]
    jt = journal_titel(j, kurse, lauf)
    return {"erst": a.sort_values("Datum").iloc[0].to_dict(), "laeufe": laeufe, "lauf": lauf,
            "treffer": treffer_chart(jt).to_json() if not jt.empty else None,
            "spalten": list(a.columns), "zeilen": a.sort_values("Datum", ascending=False).to_dict("records")}


@app.get("/treffsicherheit/kurse", response_class=HTMLResponse)
def treffsicherheit_kurse(request: Request, lauf: str | None = None):
    depot = load_depot(paths.depot())
    return templates.TemplateResponse(request, "_teile/treffsicherheit_kurse.html", {
        "konv": _konvergenz(depot), "jn": _journal(paths.depot(), lauf),
        "prozent": {"Ziel-Depot", "Ist-Depot", "ETF", "Auswahl vs. ETF"}})
