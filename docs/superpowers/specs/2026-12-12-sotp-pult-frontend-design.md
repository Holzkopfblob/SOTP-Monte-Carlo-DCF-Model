# SOTP Pult: neues Frontend (Entwurf)

Repo: `C:\Users\westphal\Repos\Privat\SOTP-Monte-Carlo-DCF-Model`.
Nach Freigabe wird dieser Entwurf als `docs/superpowers/specs/2026-12-12-sotp-pult-frontend-design.md` committet. Danach folgt der Umsetzungsplan (writing-plans).

## Kontext und Warum
Marius will Aussehen und Bedienung des SOTP „auf das nächste Level“ heben. Die heutige Streamlit-App hat schon eine saubere Optik („Research-Pult“), krankt aber an drei Stellen:
1. Die Startseite (Portfolio) ist leer, bis man „Zielgewichte berechnen“ klickt, und der Lauf dauert etwa 1 Minute.
2. Sieben Reiter ohne Querverweise; was heute zu tun ist, muss man suchen.
3. Die Bewertung ist ein Assistent zur Eingabe. Bewertungen entstehen inzwischen aber per Skript (`build_and_run.py`), in der App liest man sie nur noch.

Die tägliche Arbeit ist **Recherche-Pflege** (Bewertungen nach Meldungen nachziehen, Termine im Blick), nicht der Handel. Orders kommen seltener dran.

## Ziele
- **Startseite `/`** öffnet in unter 2 s, ohne Rechenlauf.
  - Ganz oben steht der Streifen **„Heute zu tun“**: `work_queue` (Bewertung nachziehen, nach Euro-Wirkung) und Termine der nächsten 14 Tage für gehaltene Titel und Beobachtungen.
  - Darunter: Kennzahlen und Bestandstabelle aus dem **letzten Journal-Lauf**, mit Stand-Datum. Je Titel: Kurs, P50, Potenzial, Ist → Ziel und eine Sparkline. Jede Firma ist ein Link.
- **Firmenseite `/firma/<TICKER>`** mit vier Teilen:
  1. Wert gegen Kurs: P5/P50/P95, Verteilung, Kursverlauf mit P50-Linie.
  2. Versionsverlauf: P50 über die Bewertungsstände, Brücke zwischen zwei Ständen (heute Versionsvergleich).
  3. Dossier und Annahmen: These, Entscheidungslog, Annahmen-Register, nächste Termine.
  4. Segmente und Szenarien: Wertbrücke je Segment, Szenario-Tabelle, Sensitivität.
- **Orders-Seite `/orders`**: Knopf „Neu rechnen“ (Lauf im Hintergrund, die Seite bleibt bedienbar), danach Order-Tickets, Kursalarme und Zielgewichte. Ein Lauf schreibt wie heute ins Journal.
- **Optik „Research-Pult+“**: die bestehenden Tokens (`presentation/theme/tokens.py`), IBM Plex, dunkle Leiste, Kobalt. Dazu mehr Dichte (Mono-Zahlen, Sparklines, ruhige Tabellen), **Hell und Dunkel** über CSS-Variablen, Diagramme in derselben Formensprache (Median-Marker, P5–P95-Bänder).

## Nicht-Ziele (erste Fassung)
- Kein Ersatz für Streamlit. Depot-Pflege, Bewertungs-Assistent, Treffsicherheit/Labor und die Reiter Risiko/Allokation bleiben in Streamlit (Port 8501) und ziehen später nach.
- Die neue Oberfläche **schreibt nichts** außer dem Journal (über „Neu rechnen“). `depot.json` und die Vault-Dateien bleiben unberührt, damit es keine Konflikte mit Skripten und Streamlit gibt.
- Keine Anmeldung (läuft nur lokal), kein Deployment.

## Anti-Ziele
- Zwei Rechenwege: Die Oberfläche rechnet nichts selbst, sie ruft nur `application/` auf.
- Ein JavaScript-Build (npm/React). Es soll Python-only bleiben.
- Eine Startseite, die wieder auf einen Rechenlauf wartet.

## Ansätze (gewählt: B)
- A: In Streamlit ausbauen. Am schnellsten, aber Layout, Links und Tempo bleiben begrenzt, und ein späteres Frontend wäre doppelte Arbeit.
- **B: Neues Frontend neben Streamlit, Schritt für Schritt (gewählt).** FastAPI + Jinja2 + HTMX + Plotly.js über `application/` und `infrastructure/`. Bringt volle Gestaltungsfreiheit, echte URLs und schnelles Laden. Der Preis: eine Weile zwei Oberflächen.
- C: Streamlit mit eingebetteten HTML-Komponenten. Kampf an zwei Fronten, das Neurechnen bei jeder Eingabe bleibt. Verworfen.

## Aufbau
```
web/
  app.py            FastAPI-Routen: /, /firma/{ticker}, /orders, /orders/lauf (POST), Teilstücke für HTMX
  daten.py          dünne Lesefunktionen: Depot, Journal, Bewertungen, Register, Dossier, Termine
  templates/        base.html (Leiste, Theme-Umschalter), start.html, firma.html, orders.html, _teile/*.html
  static/           pult.css (Tokens als CSS-Variablen, hell/dunkel), htmx.min.js, plotly.min.js (lokal, kein CDN)
tests/test_web.py   FastAPI TestClient gegen depot.example.json
```
- **Wiederverwenden** statt neu schreiben:
  - Daten: `holdings_service.work_queue` / `next_events` / `thesis` / `holdings`, `portfolio_service.load_depot` / `find_valuations` / `load_journal` / `simulate_valuation` / `rebalance` / `kurs_trigger` / `journal_append`, `scenario_service.walk` (Versionsbrücke), `infrastructure/paths.py` (alle Pfade, per `SOTP_*` überschreibbar), `infrastructure/market_data.fetch_closes`.
  - Diagramme: Die Funktionen in `presentation/charts/*` liefern Plotly-Figures ohne Streamlit. Im Browser werden sie per `fig.to_json()` an Plotly.js übergeben. Die Farben kommen aus `tokens.py`. Für den Dunkelmodus setzt eine kleine JS-Hilfe nach dem Laden Layout-Farben aus den CSS-Variablen.
- **Firmenseite, schnell:** Die Kennzahlen kommen aus dem gespeicherten `ergebnis` im jüngsten Vault-JSON (sofort da). Verteilung und Segmentbrücke brauchen `simulate_valuation` (gleicher Seed, also deterministisch). Dieser Teil wird per HTMX nachgeladen und im Prozess nach (Pfad, mtime) zwischengespeichert (`functools.lru_cache`).
- **Ticker ↔ Firma:** `depot.json` → `positionen[].ticker/firma`; die Bewertungen hängen am Firmennamen (`find_valuations`).
- **„Neu rechnen“:** ein Hintergrund-Thread je Prozess, der Status wird per HTMX abgefragt (alle 2 s). Ein zweiter Klick während eines Laufs wird abgewiesen. `ponytail:` Lauf im Speicher, nach Neustart weg; persistieren erst, wenn nötig.
- **Neue Abhängigkeiten** (Gruppe `web` in `pyproject.toml`): `fastapi`, `uvicorn`, `jinja2`. htmx und Plotly.js liegen als Dateien in `static/`.
- **Start:** `scripts/start_web.ps1`, Port 8502. `start_app.ps1` bleibt unverändert.

## Entscheidungen von Marius (12.12.2026)
- Alle vier Richtungen gewünscht, umgesetzt über **Weg B** (eigenes Frontend, schrittweise).
- „Heute zu tun“ = Bewertungen nachziehen + Termine der nächsten 14 Tage. Orders und Alarme gehören **nicht** in den Streifen.
- Orders bekommen eine **eigene Seite**, die Startseite zeigt keine Orders.
- Firmenseite mit allen vier Teilen.
- Optik **Research-Pult+**.

## Meine Festlegungen (bitte prüfen)
- Ordner `web/`, Port 8502, Streamlit läuft parallel weiter.
- Die erste Fassung liest nur und schreibt allein das Journal.
- htmx und Plotly.js lokal ausgeliefert (kein CDN: lokal, privat, offline).
- Dossier-Anzeige: nur die Abschnitte „These“ und „Entscheidungslog“ als einfacher Text (Absätze, Listen). Obsidian-Links bleiben Text. Kein Markdown-Paket, solange einfacher Text reicht.
- Kennzahlen der Startseite aus dem Journal: Depotwert = Σ Stück × `kurs_eur` + Cash. Ziel-Rendite = Σ `ziel_w` × `rendite_pa`. Immer mit dem Stand-Datum des Laufs anzeigen.

## Dem Umsetzer überlassen
Genaues Raster und Abstände, Wortlaut der Texte, Wahl der Sparkline (Kurs 90 Tage aus `fetch_closes`, zwischengespeichert), Aufteilung in HTMX-Teilstücke.

## Vor dem Start
1. Die nicht committeten Änderungen am Diagramm „Treffsicherheit je Titel“ (`portfolio_service.py`, `charts/portfolio.py`, `pages/portfolio.py`, `tests/test_portfolio_next.py`) erst committen, nach Rückfrage bei Marius.
2. Entwurf ins Repo schreiben und committen, dann writing-plans.

## Prüfung
- `.venv\Scripts\python.exe -X utf8 -m pytest tests/test_web.py`: Startseite 200 und Streifen gefüllt, Firmenseite für einen Ticker aus `depot.example.json` 200, unbekannter Ticker 404, `/orders/lauf` startet einmal und weist den zweiten Start ab.
- Volle Testsuite bleibt grün.
- Echter Lauf: `scripts/start_web.ps1` mit echtem Depot. Startseite unter 2 s (Zeit in den Server-Logs), Firmenseite NVDA mit allen vier Teilen, „Neu rechnen“ schreibt eine Journal-Zeile. Hell/Dunkel per Umschalter. Ein Screenshot nur nach ausdrücklicher Browser-Freigabe.
