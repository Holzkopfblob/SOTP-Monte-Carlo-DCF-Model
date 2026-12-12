# SOTP Pult – neues Frontend – Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Eine zweite, schnelle Oberfläche (FastAPI + HTMX, Port 8502) mit Startseite „Heute zu tun“, Firmenseite je Ticker und Orders-Seite – neben der bestehenden Streamlit-App.

**Architecture:** `web/` liest nur über `application/` und `infrastructure/`; Plotly-Figures aus `presentation/charts/` gehen als JSON an Plotly.js. Einziger Schreibweg ist das Journal über den Orders-Lauf, dessen Logik aus der Streamlit-Seite nach `application/lauf.py` wandert, damit beide Oberflächen denselben Rechenweg haben.

**Tech Stack:** Python 3.12, FastAPI, uvicorn, Jinja2, htmx 2.0.4 (lokal), Plotly.js aus dem installierten `plotly`-Paket, pytest + `fastapi.testclient`.

**Spec:** `docs/superpowers/specs/2026-12-12-sotp-pult-frontend-design.md`

## Global Constraints

- Python immer `.venv\Scripts\python.exe -X utf8`; Tests `... -m pytest`.
- Neue Abhängigkeiten nur `fastapi`, `uvicorn`, `jinja2` (+ `httpx` für TestClient) in neuer Gruppe `web` in `pyproject.toml`; `dev` schließt `web` ein.
- Kein CDN, kein npm. htmx als Datei `web/static/htmx.min.js`; Plotly.js aus `plotly/package_data/plotly.min.js` per StaticFiles-Mount (Version passt immer zum Python-Paket).
- Oberfläche schreibt nichts außer dem Journal (`journal_append`). `depot.json`, Vault-Dateien: nur lesen.
- Alle Pfade über `infrastructure/paths.py` (Funktionen zur Laufzeit aufrufen, Tests setzen `SOTP_DEPOT`, `SOTP_RESEARCH`, `SOTP_BEWERTUNGEN`). **Achtung:** `holdings_service.RESEARCH` ist beim Import eingefroren ⇒ immer `research=paths.research()` übergeben.
- Optik „Research-Pult+“: Farben aus `presentation/theme/tokens.py` als CSS-Variablen; IBM Plex (Sans, Sans Condensed, Mono) über Google Fonts wie in `.streamlit/config.toml`; Hell + Dunkel (`prefers-color-scheme` + Umschalter, Wahl in `localStorage`).
- Zahlen deutsch über `presentation/format.py` (`num`, `pct`, `eur`) als Jinja-Filter.
- Texte deutsch, Port 8502, Streamlit (8501) bleibt unverändert lauffähig.

## Review Focus

1. **Firma im Depot ohne Bewertungs-JSON** (Beobachtung frisch aufgenommen) → Firmenseite zeigt Hinweis „Keine Bewertung gefunden“, kein 500. Test in Task 5.
2. **Journal fehlt oder leer** (erster Start) → Startseite zeigt „Heute zu tun“ trotzdem und statt Bestand den Hinweis „Noch kein Lauf – Orders → Neu rechnen“. Test in Task 3/4.
3. **Ticker mit Punkt** (`RHM.DE`, `MRK.DE`, `ABI.BR`) und Kleinschreibung in der URL → Seite gefunden (Abgleich ohne Groß/Klein). Test in Task 5.
4. **Lauf scheitert** (Netz weg, ValueError aus `rebalance`) → Status „fehlgeschlagen: <Meldung>“, Sperre wieder frei, nächster Start möglich. Test in Task 7.
5. **Journal enthält verkaufte/entfernte Firmen** → Startseite zeigt nur Firmen aus den aktuellen `positionen`. Test in Task 3.

---

### Task 1: Gerüst, Theme, Start-Skript

**Files:**
- Modify: `pyproject.toml` (Gruppe `web`, `dev` inkl. `web`)
- Create: `web/__init__.py`, `web/app.py`, `web/templates/base.html`, `web/static/pult.css`, `web/static/pult.js`, `web/static/htmx.min.js`
- Create: `scripts/start_web.ps1`
- Test: `tests/test_web.py`

**Interfaces:**
- Produces: `web.app.app: FastAPI`; `web.app.templates: Jinja2Templates` mit Filtern `num`, `pct`, `eur`; `base.html` mit Blöcken `title`, `inhalt`; Leiste mit Links `/` „Lagebild“, `/orders` „Orders“ und Link auf `http://localhost:8501` „Streamlit (Pflege)“; Static-Mounts `/static` (web/static) und `/plotly` (plotly/package_data).
- Produces: `pult.js` – `window.pultPlot(el, figJson)` rendert eine Figure mit `responsive: true, displayModeBar: false` und setzt im Dunkelmodus `paper_bgcolor/plot_bgcolor` transparent sowie Schrift-/Gitterfarbe aus CSS-Variablen `--ink`, `--grid`; HTMX-Hook `htmx:afterSwap` rendert neue `[data-fig]`-Elemente.

- [ ] **Step 1: Abhängigkeiten installieren** – Gruppe `web = ["fastapi>=0.115", "uvicorn>=0.30", "jinja2>=3.1", "httpx>=0.27"]`, `dev = [{include-group="app"}, {include-group="web"}, "pytest>=8"]`; `.venv\Scripts\python.exe -m pip install --group dev`. htmx 2.0.4 von `https://unpkg.com/htmx.org@2.0.4/dist/htmx.min.js` nach `web/static/htmx.min.js` (Fetch braucht ggf. `dangerouslyDisableSandbox`, PowerShell).
- [ ] **Step 2: Failing test**

```python
from fastapi.testclient import TestClient
from web.app import app

def test_static_und_plotly_ausgeliefert():
    c = TestClient(app)
    assert c.get("/static/pult.css").status_code == 200
    assert c.get("/plotly/plotly.min.js").status_code == 200
```
- [ ] **Step 3: Run** `... -m pytest tests/test_web.py -q` → FAIL (`web.app` fehlt).
- [ ] **Step 4: Implementieren** – `app.py` mit Mounts und Filtern; `base.html` (Leiste dunkel `--rail`, Brand-Glyph aus `presentation/layout/base.py:_GLYPH` übernehmen, Theme-Umschalter-Knopf); `pult.css` mit `:root`-Tokens (aus `tokens.py`: INK, INK_MUTED, INK_FAINT, LINE, GRID, SURFACE_ALT, ACCENT, RAIL), Dunkel-Satz unter `[data-theme=dark]` und `@media (prefers-color-scheme: dark) :root:not([data-theme=light])`, Klassen `.karte`, `.kennzahl`, `.streifen`, `.tabelle` (tabular-nums, Mono-Zahlen), `.ticket` (Muster `.sotp-ticket` aus `base.py`).
- [ ] **Step 5: Run** → PASS.
- [ ] **Step 6: Start-Skript** `scripts/start_web.ps1` nach Muster `start_app.ps1`: `& "$repo\.venv\Scripts\python.exe" -X utf8 -m uvicorn web.app:app --port 8502`.
- [ ] **Step 7: Commit** `git add pyproject.toml web scripts/start_web.ps1 tests/test_web.py; git commit -m "web: Gerüst, Theme Research-Pult+, Start-Skript"`

### Task 2: Orders-Lauf aus Streamlit lösen

**Files:**
- Create: `application/lauf.py`
- Modify: `presentation/pages/portfolio.py` (`STANDARD` und die vier Markt-Fallbacks von dort importieren statt definieren; sonst nichts)
- Test: `tests/test_lauf.py`

**Interfaces:**
- Produces:
  - `STANDARD: dict` (unverändert verschoben, `portfolio.py:243`).
  - `marktdaten() -> dict[str, tuple[float, str]]` – Schlüssel `rf`, `rf_usd`, `rf_jpy`, `erp`; je `(wert, stand)`; Fallbacks exakt wie heute: Bund `0.0331, "Fallback 04.12.2026"`, Treasury `0.0507, "Fallback 02.12.2026"`, JGB `0.0281, "Fallback 03.12.2026"`, ERP über `fetch_damodaran_erp()` (fällt selbst zurück).
  - `standard_params(markt: dict, cash_zins: float) -> Params` – exakt die Konstruktion aus `portfolio.py:359-365` mit `STANDARD`-Werten, `faktor=True ⇒ p_market 0, factor_shrink 0, rho 0.4, horizon_years 10`, `**labor_parameter()`.
  - `rechne(depot_path: str | Path, schritt: Callable[[str], None] = lambda s: None) -> dict` – lädt Depot, `find_valuations(depot["bewertungen_ordner"])`, Datei je Position (`datei` oder jüngste), simuliert (`simulate_universe` mit `(firma, pfad, sektor)` bei Faktor, sonst `simulate_valuation`), `fetch_closes`, `rebalance(positions, valuations, closes, cash_eur, p, verlusttopf_eur=…, etf_stueck=…)`, `journal_append(journal_path(depot_path), …)`. Rückgabe `{"res", "p", "positions", "valuations", "kurse_zeit": datetime}`. Ruft `schritt("1 · Bewertungen simulieren")`, `"2 · Kurse laden"`, `"3 · Optimieren"`. Fehlt eine Bewertung ⇒ `ValueError(f"Keine Bewertung für {firma}")`.

- [ ] **Step 1: Failing tests**

```python
def test_standard_params_entspricht_reglern():
    p = standard_params({"rf": (0.03, ""), "rf_usd": (0.05, ""), "rf_jpy": (0.02, ""), "erp": (0.045, "")}, 0.025)
    assert (p.kappa, p.fraction, p.max_w, p.group_cap, p.horizon_years) == (0.01, 0.5, 0.35, 0.20, 10)
    assert p.faktor_szenarien and p.rf == 0.03 and p.erp == 0.045 and p.cash_zins == 0.025

def test_rechne_schreibt_journal(tmp_path, monkeypatch):
    # Depot wie tests/test_portfolio_page.py::_berechnen (ein Titel "A AG", Bewertung A_2026-11-01.json);
    # monkeypatch lauf.simulate_universe, lauf.fetch_closes, lauf.rebalance (Stub-Result mit table wie dort),
    # lauf.marktdaten → feste Werte
    out = rechne(tmp_path / "depot.json")
    assert (tmp_path / "depot_journal.csv").exists() and out["positions"][0]["firma"] == "A AG"

def test_rechne_ohne_bewertung_meldet_firma(tmp_path, monkeypatch):
    # Depot mit Firma "B AG", leerer Bewertungsordner
    with pytest.raises(ValueError, match="B AG"):
        rechne(tmp_path / "depot.json")
```
- [ ] **Step 2: Run** → FAIL (Modul fehlt).
- [ ] **Step 3: Implementieren** in `application/lauf.py`; in `portfolio.py` `STANDARD` und `_bund/_treasury/_jgb`-Fallbackwerte durch Import ersetzen (`_bund` etc. bleiben als `st.cache_data`-Hüllen um die Lauf-Funktionen).
- [ ] **Step 4: Run** `tests/test_lauf.py tests/test_portfolio_page.py tests/test_portfolio_next.py` → PASS.
- [ ] **Step 5: Commit** `"lauf: Orders-Rechnung ohne Streamlit (application/lauf.py)"`

### Task 3: Lagebild-Daten

**Files:**
- Create: `web/daten.py`
- Test: `tests/test_web_daten.py`

**Interfaces:**
- Consumes: `load_depot`, `load_journal`, `journal_path` (portfolio_service); `work_queue`, `next_events`-Logik (holdings_service); `paths`.
- Produces: `lagebild(heute: date | None = None) -> dict` mit
  - `stand: str | None` (letztes `datum` im Journal, sonst None),
  - `depotwert: float | None` = Σ `stueck × kurs_eur` (Position × Journalzeile des letzten Laufs) + `cash_eur`,
  - `ziel_rendite: float | None` = Σ `ziel_w × rendite_pa`, `cash: float`,
  - `zeilen: list[dict]` je aktueller Position mit Journalzeile: `ticker, firma, kurs, p50, potenzial (=p50/kurs−1), ist_w, ziel_w, rendite_pa`; sortiert nach `max(ist_w, ziel_w)` absteigend,
  - `aufgaben: list[dict]` = `work_queue(table, positions, datenstand, depotwert, research=paths.research())` mit `table` aus Journal (`Firma, Ist-Gewicht, Ziel-Gewicht`) und `datenstand` = `metadata.bilanzstichtag or stichtag` der jüngsten Bewertung je Firma → je Zeile `{ticker, firma, grund, betrag}`,
  - `termine: list[dict]` = offene Zeilen aus `termine.csv` mit `heute ≤ datum ≤ heute+14`, Ticker in den Positionen, sortiert nach Datum → `{datum, ticker, firma, ereignis}`.

- [ ] **Step 1: Failing tests** (tmp-Vault: depot.json mit `A AG/A` und `C AG/C`, Journal mit Zeilen für A, C und verkaufte `X AG`, termine.csv mit A in 3 Tagen, A in 20 Tagen, C erledigt)

```python
def test_lagebild_kennzahlen_und_nur_aktuelle_positionen(vault):
    lb = lagebild(heute=date(2026, 12, 12))
    assert lb["stand"] == "2026-12-11"
    assert {z["firma"] for z in lb["zeilen"]} == {"A AG", "C AG"}          # X AG verkauft ⇒ nicht da
    assert lb["depotwert"] == pytest.approx(2 * 10.0 + 1 * 20.0 + 1000.0)

def test_termine_nur_14_tage_und_offen(vault):
    assert [t["ticker"] for t in lagebild(heute=date(2026, 12, 12))["termine"]] == ["A"]

def test_ohne_journal(vault_ohne_journal):
    lb = lagebild(heute=date(2026, 12, 12))
    assert lb["stand"] is None and lb["zeilen"] == [] and lb["termine"]   # Termine trotzdem da
```
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implementieren** `web/daten.py::lagebild`.
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `"web: Lagebild-Daten aus Journal, work_queue, Terminen"`

### Task 4: Startseite

**Files:**
- Modify: `web/app.py` (Route `GET /`)
- Create: `web/templates/start.html`
- Test: `tests/test_web.py`

**Interfaces:**
- Consumes: `lagebild()` (Task 3).
- Produces: Startseite: Kopf „Lagebild · Stand <TT.MM.> “; Kennzahl-Karten Depotwert, Ziel-Rendite p. a., Cash; Streifen „Heute zu tun“ (Abschnitt „Nachziehen“ aus `aufgaben`, „Termine 14 Tage“ aus `termine`; leer ⇒ „Nichts offen.“); Tabelle Bestand mit Firmen als Link `/firma/<ticker>`, Potenzial farbig (positiv/negativ aus CHART_COLORS); Sparkline-Zelle `hx-get="/teil/sparks" hx-trigger="load"` (siehe Step 5).

- [ ] **Step 1: Failing tests**

```python
def test_startseite_zeigt_streifen_und_links(vault):
    html = TestClient(app).get("/").text
    assert "Heute zu tun" in html and 'href="/firma/A"' in html

def test_startseite_ohne_lauf(vault_ohne_journal):
    html = TestClient(app).get("/").text
    assert "Noch kein Lauf" in html and 'href="/orders"' in html
```
(`vault`-Fixtures aus `tests/test_web_daten.py` nach `tests/conftest.py` heben.)
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implementieren** Route + Template.
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Sparklines** – Route `GET /teil/sparks` liefert je Ticker ein Inline-SVG (Polyline, 90 Tage, 80×20 px, Farbe `--ink-muted`) aus `fetch_closes(tickers, years=1)`, `functools.lru_cache` mit Schlüssel `(tuple(tickers), date.today())`; Fehler beim Abruf ⇒ leere Zellen, kein Fehler. Test: `monkeypatch` `web.app.fetch_closes` wirft `OSError` → Status 200.
- [ ] **Step 6: Commit** `"web: Startseite Lagebild mit Heute-zu-tun und Sparklines"`

### Task 5: Firmenseite – sofortiger Teil

**Files:**
- Modify: `web/daten.py`, `web/app.py` (Route `GET /firma/{ticker}`)
- Create: `web/templates/firma.html`
- Test: `tests/test_web.py`, `tests/test_web_daten.py`

**Interfaces:**
- Produces: `firma(ticker: str) -> dict | None` (None ⇒ Route 404) mit
  - `ticker, firma, position` (Depotzeile; Abgleich `ticker.upper()`),
  - `versionen: list[dict]` je Bewertungsdatei der Firma (`find_valuations`, älteste zuerst): `{datei, stichtag, stand, kurs, p5, p50, p95}` aus `metadata` und `ergebnis.preis_je_aktie`; leer ⇒ Template-Hinweis „Keine Bewertung gefunden“,
  - `jetzt`: letzte Version + `irr`, `reverse_dcf`, `szenarien` aus deren `ergebnis` (wie gespeichert, keine Neuberechnung),
  - `these: str`, `entscheidungslog: list[str]` aus `Firmen/<TICKER>.md` (Abschnitte `## These`, `## Entscheidungslog`; Zeilen ohne Leerzeilen, `_`-Entwurfszeilen raus wie `thesis()`),
  - `annahmen: list[dict]` = Zeilen aus `paths.bewertungen()/annahmen_register.csv` mit `firma == firma` und `datei == jetzt.datei`; Spalten `bereich, feld, verteilung, lo, mode, hi, text`,
  - `termine: list[dict]` offen, Ticker == ticker, nach Datum.
- Template: Kopf (Firma, Ticker, Stand, Währung) · Karten P5/P50/P95, Kurs bei Recherche, Potenzial · Zeitleiste `valuation_timeline(labels, p5, p50, p95, market_prices)` als `data-fig` · Szenario-Tabelle (`zeilen`: name, p50, delta) · These + Entscheidungslog · Annahmen-Tabelle · Termine · Platzhalter `hx-get="/firma/{ticker}/simulation" hx-trigger="load"` mit Text „Verteilung wird simuliert …“.

- [ ] **Step 1: Failing tests**

```python
def test_firmenseite_klein_und_mit_punkt(vault):            # Depot-Ticker "RHM.DE"
    r = TestClient(app).get("/firma/rhm.de")
    assert r.status_code == 200 and "Rheinmetall" in r.text

def test_unbekannter_ticker_404(vault):
    assert TestClient(app).get("/firma/ZZZ").status_code == 404

def test_firma_ohne_bewertung_zeigt_hinweis(vault):          # Position "C AG", keine JSON
    r = TestClient(app).get("/firma/C")
    assert r.status_code == 200 and "Keine Bewertung gefunden" in r.text

def test_firma_daten_versionen_sortiert(vault):
    f = firma("A")
    assert [v["stichtag"] for v in f["versionen"]] == ["2026-08-01", "2026-11-01"]
```
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implementieren** `firma()`, Route, Template.
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `"web: Firmenseite mit Versionen, Szenarien, Dossier, Annahmen, Terminen"`

### Task 6: Firmenseite – nachgeladene Simulation und Versionsbrücke

**Files:**
- Modify: `web/daten.py`, `web/app.py`
- Create: `web/templates/_teile/simulation.html`, `web/templates/_teile/bruecke.html`
- Test: `tests/test_web.py`

**Interfaces:**
- Produces:
  - `simuliere(pfad: str, mtime: float)` → Results-Objekt, `@lru_cache(maxsize=16)`, Körper `MonteCarloEngine(build_simulation_config(json.load(pfad))).run()` (wie `dcf_simulation.py:105`; fester Seed aus der Datei ⇒ deterministisch).
  - `GET /firma/{ticker}/simulation` → Fragment mit drei Figures: `histogram_kde(results.price_per_share, "Wert je Aktie", vlines={"Kurs": kurs})`, `waterfall_chart(...)` mit denselben Argumenten wie `dcf_results.py` (Wertbrücke je Segment), Kursverlauf 3 J. aus `fetch_closes` als Linie mit waagrechter P50-Linie (bei Netzfehler weglassen, Satz „Kurse nicht erreichbar“).
  - `GET /firma/{ticker}/bruecke?a=<datei>&b=<datei>` → Fragment mit Tabelle aus `walk(cfg_a, cfg_b, named_steps_for(cfg_a, cfg_b))` (Schritt, ΔP50). Auf der Firmenseite zwei Auswahllisten (Vorgabe: vorletzte → letzte Version), `hx-get` bei Änderung. Nur sichtbar bei ≥ 2 Versionen.

- [ ] **Step 1: Failing tests** – `monkeypatch` `web.daten.simuliere` → Stub mit `price_per_share=np.linspace(5, 15, 1000)` und den `base_*`-Feldern aus `tests/test_charts.py`-Mustern; `web.app.fetch_closes` wirft `OSError`.

```python
def test_simulation_fragment_ohne_netz(vault, stub_sim):
    r = TestClient(app).get("/firma/A/simulation")
    assert r.status_code == 200 and r.text.count("data-fig") == 2 and "Kurse nicht erreichbar" in r.text

def test_bruecke_fragment(vault, monkeypatch):
    monkeypatch.setattr("web.app.walk", lambda a, b, s, **k: [{"schritt": "WACC", "delta": -1.5}])
    r = TestClient(app).get("/firma/A/bruecke", params={"a": "A_2026-08-01.json", "b": "A_2026-11-01.json"})
    assert "WACC" in r.text
```
(Rückgabeform von `walk` vor dem Stub in `application/scenario_service.py:304` nachlesen und Stub/Template daran ausrichten.)
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implementieren.**
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `"web: Firmenseite Verteilung, Wertbrücke, Kursverlauf, Versionsbrücke"`

### Task 7: Orders-Seite mit Hintergrundlauf

**Files:**
- Create: `web/lauf_job.py`, `web/templates/orders.html`, `web/templates/_teile/lauf_status.html`
- Modify: `web/app.py`
- Test: `tests/test_web.py`

**Interfaces:**
- Consumes: `application.lauf.rechne`, `kurs_trigger` (portfolio_service).
- Produces: `web/lauf_job.py`
  - `starte(depot_path) -> bool` – False, wenn schon ein Lauf läuft (`threading.Lock` non-blocking); sonst Thread mit `rechne(depot_path, schritt=…)`.
  - `zustand() -> dict` – `{"laeuft": bool, "schritt": str, "fehler": str | None, "ergebnis": dict | None, "ende": datetime | None}`. Ausnahme im Thread ⇒ `fehler = str(e)`, Lock frei. `ponytail: Ergebnis nur im Speicher, nach Neustart weg; persistieren, wenn es stört.`
- Routen: `GET /orders` (Status + letztes Ergebnis), `POST /orders/lauf` (409 + Satz „Lauf läuft bereits“, wenn `starte` False), `GET /orders/status` (Fragment; solange `laeuft`: `hx-trigger="every 2s"`, danach volle Ergebnis-Teile per `HX-Refresh: true`).
- Ergebnis-Darstellung: Order-Tickets aus `res.table` (`Order €` ≠ 0, Cash raus) im `.ticket`-Muster (KAUF/VERKAUF, Betrag, Kurs, Ziel-Gewicht); Kursalarme `kurs_trigger(positions, valuations, res.table, p)`; Tabelle Ist→Ziel je Titel; `res.warnings` als Liste.

- [ ] **Step 1: Failing tests** (`monkeypatch` `web.lauf_job.rechne` mit `threading.Event`-gesteuertem Stub)

```python
def test_zweiter_start_abgewiesen(gate_stub):
    c = TestClient(app)
    assert c.post("/orders/lauf").status_code == 200
    assert c.post("/orders/lauf").status_code == 409
    gate_stub.set()

def test_fehler_gibt_sperre_frei(monkeypatch):
    monkeypatch.setattr("web.lauf_job.rechne", lambda *a, **k: (_ for _ in ()).throw(ValueError("Keine Bewertung für B AG")))
    assert lauf_job.starte("x"); warte_bis_fertig()
    assert "B AG" in lauf_job.zustand()["fehler"] and lauf_job.starte("x")
```
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implementieren.**
- [ ] **Step 4: Run** → PASS; volle Suite `... -m pytest -q` grün.
- [ ] **Step 5: Commit** `"web: Orders-Seite mit Hintergrundlauf, Tickets, Kursalarmen"`

### Task 8: Echter Durchgang

**Files:**
- Modify: `README.md` (Abschnitt „Pult (Port 8502)“: Start, was es kann, was in Streamlit bleibt)

- [ ] **Step 1:** `scripts\start_web.ps1` im Hintergrund starten (echtes Depot). `Measure-Command { Invoke-WebRequest http://localhost:8502/ -UseBasicParsing }` → unter 2 s (zweiter Aufruf, nach Import).
- [ ] **Step 2:** `/firma/NVDA` → 200, Kennzahlen gleich `ergebnis.preis_je_aktie` des jüngsten NVIDIA-JSON; `/firma/NVDA/simulation` → 200.
- [ ] **Step 3:** Nur nach Freigabe von Marius: `POST /orders/lauf`, warten, Journal hat eine Zeile mit heutigem Datum.
- [ ] **Step 4:** Hell/Dunkel: Screenshot nur nach ausdrücklicher Browser-Freigabe; sonst Marius bitten, selbst zu schauen.
- [ ] **Step 5:** Selbst gestarteten Server per Prozess-ID beenden. Commit `"web: README-Abschnitt Pult"`.
