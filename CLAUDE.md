# SOTP-Monte-Carlo-DCF-Model

## Aufbau
- `domain/` Rechenkern (DCF, Checks, Verteilungen) · `infrastructure/` Monte-Carlo, Kurse, Pfade, SEC
- `application/research_kit.py` Bewertungen bauen und aktualisieren · `portfolio_service.py` Depotlauf und Journal · `holdings_service.py` Arbeitsliste, Kurssprung, Ruhend · `lauf.py` feste Regler
- `web/` Pult (FastAPI, `daten.py` liefert die Seitendaten) · `scripts/` Kommandozeile
- Analyse- und Update-Skripte je Firma liegen außerhalb: `~/Documents/<TICKER>-SOTP-JJJJ-MM/`
- Das Repo ist öffentlich: keine Stückzahlen, Beträge oder Depotwerte in Code, Doku oder Commits

## Befehle
- `.venv\Scripts\python.exe -X utf8 -m pytest -q` - ganze Suite (~30 s); Python immer mit `-X utf8`
- `git config core.hooksPath .githooks` - einmalig pro Klon: `pre-push` weist Depotdateien ab und fährt die Suite
- `scripts\start_app.ps1` - Pult (uvicorn ohne Reload, Port 8501): nach Änderungen an Python-Dateien (`web/`, `application/`) neu starten; Templates laden ohne Neustart
- `scripts/nach_analyse.py "<Datei>.json" --stand "…"` - nach jeder Bewertung; meldet derzeit immer „PROBLEME: daten_check“ (bekannt: ANT-Stichtag, `MAKRO` in termine.csv), neue Fehler darunter prüfen
- `scripts/sec_fetch.py <CIK> <Ordner> [--hole ACC=name]` - SEC-Filings holen
- `scripts/realisierungen_sec.py [--ticker …]` - nach Quartalsmeldungen: Ist-Umsatz/-Marge (Konzern) als Vorschlag in `realisierungen_auto.csv`; Status „passt“ ist nur ein Filter, vor Übernahme in `realisierungen.csv` gegen die Definition der Analyse prüfen
- `scripts/prognosen_einfrieren.py` - friert neue/geänderte Jahr-1-Prognosen ein; läuft in `nach_analyse.py` und `labor_monat.py` von selbst, nach Änderungen am Rechenkern von Hand mit `--alle`
- `scripts/labor_run.py` - setzt in `labor_bewertungen.parquet` fort; für Neuberechnung Datei vorher wegsichern
- Screenshot des Pults ohne Chrome-Erweiterung: `msedge --headless=new --window-size=1400,1800 --blink-settings=preferredColorScheme=1 --screenshot=<Datei> <URL>` (0 = dunkel, Breite 500 = schmal; Bilder zeigen Depotdaten ⇒ nur ins Scratchpad)

## Bewerten
- Vor jeder Erst- oder Neubewertung `prompts/sotp_research_prompt.md` lesen und Teil 7 (7a neu, 7b Quartals-Update, 7c Neubau) Punkt für Punkt abarbeiten; bei bewerteten Firmen zuerst die 7c-Anlässe prüfen; Ausgelassenes nennen
- `evaluate(..., ist_fcff=…)` immer mitgeben, sonst läuft Check 11 still nicht; `basis_marge={pct, quartale, einmal, quelle}` ebenso, sonst sind Ist-Margen später nicht automatisch vergleichbar
- Als „Annahme“/≈ markierte Zahlen mit großem Hebel gegen mehrere Jahre Historie halten
- Beim Berichten Einzelbewertung und Depotlauf trennen: Order und Ziel folgen dem Journal-P50 (Faktor-Szenarien), das abweichen kann

## Daten
- Pfade nur über Umgebung: `SOTP_DATA` (`infrastructure.sec_xbrl.data_dir()`), `SOTP_DEPOT`, `SOTP_RESEARCH`, `SOTP_BEWERTUNGEN`; nie Daten ins Repo
- Test-Fixture `vault` setzt `SOTP_DATA` nicht: Tests, die `labor_parameter()`/`live_k.json` berühren, setzen es selbst
- Gruppe ≠ Sektor: `gruppe` steuert nur die 20-%-Grenze (feste Liste `GRUPPEN` in `domain/base_rates.py`), `sektor` steuert Basisraten und Schocks (SIC, `SEKTOREN`). Sektoränderungen verschieben Ergebnisse ⇒ nur mit Vorher-Nachher-Vergleich
- Unbewertete Firmen in `kandidaten.csv` (Branche wörtlich aus der Damodaran-Tabelle), nie in `depot.json`/`firmen.csv`: Ein Ticker in `firmen.csv` gilt als erledigt. Banken/Versicherer nur im Analyseplan unter „Bewusst ausgelassen“
- Blöcke `<!-- …:start/end -->` im Analyseplan erzeugt `scripts/research_index.py`; nach Änderungen an den CSVs laufen lassen, dann `scripts/daten_check.py`

## Fallen
- Alle jüngsten Bewertungen neu rechnen: `ergebnis.ueberleitung` und jede Version, auf die eine andere Überleitung verweist, unverändert lassen (`wertkorrekturen.py` findet sie über den gespeicherten P50)
- Die Engine besteuert je Segment: Ein Verlustsegment neben Gewinnsegmenten bekommt kein Steuerschild ⇒ Verlustmarge × (1 − t) eingeben und in `quellen` begründen
- Versionen einer Firma können die Segmente anders ordnen: beim Vergleich über `seg_i_name` zuordnen, nie über den Index
- Wirkung einer Depot- oder Regeländerung: `rebalance` alt und neu im selben Prozess mit denselben Kursen und derselben Simulation rechnen (~2 min), nicht zwei Depotläufe vergleichen
- Szenarien „… (Margen −3 pp)“ (Preiskampf) verschieben nur das erste Segment; nur „Margen −3 pp“ verschiebt alle
- Ruhende Titel (`holdings_service.ruhende`) fehlen absichtlich in Terminlisten, außer zum Jahresabschluss
- Tests, die `/` aufrufen, stubben `web.app._sprungkurse` (sonst Netzzugriff)
- `depot_journal.csv`: `vorsprung_pa` ist schon mit k geschrumpft ⇒ roher Vorsprung = `vorsprung_pa / k` der Zeile
- Journal enthält Wochenendtage ⇒ Kurs = letzter Schluss davor (wie `journal_titel`)
- `labor_parameter()` liefert k aus `live_k.json`, wenn `k_labor` zum Labor-k passt und `anwenden` true ist
- Live-k-Regeln (Prognose-Kanal gesperrt über `PROGNOSE_KANAL_FREIGEGEBEN`, τ, Hysterese) nur über das Abweichungs-Log in `docs/superpowers/specs/2026-12-14-live-k-design.md` ändern, datiert und vor dem Blick auf Ergebnisse
- FCFF = NOPAT − c·ΔUmsatz − d·Umsatz: alte Bewertungen (cx/nwc-Schlüssel) übersetzt `domain/reinvestment.translate_legacy` beim Laden (Jahr 1 und Endwert bleiben gleich); neue nur mit `cpr`/`ronic`/`dcx`, nie gemischt. c_T wird nicht gekappt, RONIC muss > 0 sein
- Mindestkasse nur in `bridge_mk`, nie in `bridge_nd`: sie mindert den Wert, `irr.debt_like` zählt sie nicht in den Hebel (`daten_check` warnt)
- Skripte mit `sys.path.insert` erzeugen Pyright-Warnungen „unresolved import“: zur Laufzeit ok, nicht beheben
