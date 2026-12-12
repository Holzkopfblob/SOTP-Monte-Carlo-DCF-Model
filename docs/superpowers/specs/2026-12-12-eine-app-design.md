# Eine App: Das Pult löst Streamlit ab (Entwurf)

Repo: `C:\Users\westphal\Repos\Privat\SOTP-Monte-Carlo-DCF-Model`. Baut auf `2026-12-12-sotp-pult-frontend-design.md` auf.

## Warum
Marius will **eine einzige App**. Im ersten Entwurf (Weg B) wuchs das Pult neben Streamlit, ohne dass ein Ende dieser Phase festgelegt war. Dieses Ende kommt jetzt: Das Pult übernimmt, was noch gebraucht wird, und Streamlit fliegt ganz aus dem Repo.

## Entscheidungen von Marius (12.12.2026)
- **Ins Pult umziehen:** Depot-Pflege, Entwicklung, Treffsicherheit.
- **Ersatzlos weg:** Regler, Risiko/Allokation, Bewertungs-Assistent. Neue Bewertungen entstehen per Skript, die Firmenseite zeigt sie an.
- **Depot-Pflege per Formular (Weg A).** Eine Änderung wird sofort gespeichert und überschreibt nie einen Stand, den ein Skript inzwischen geschrieben hat.
- **Die öffentliche Streamlit-Fassung** (`sotp-monte-carlo-dcf-model.streamlit.app`) wird abgeschaltet. Der README-Link entfällt. Die Cloud-App löscht Marius selbst auf share.streamlit.io.

## Ziele
1. **Seite `/depot` (Depot-Pflege)**
   - Formular **„Transaktion erfassen“** mit Datum, Ticker (Auswahl aus den Positionen), Typ (kauf/verkauf/dividende), Stück, Kurs €/Stück inkl. Gebühr, Dividende €, Steuer € und Notiz. Die Hilfetexte aus Streamlit wandern mit (Kurs inkl. Gebühr, ADR-Umrechnung, Kaufsteuer unter Steuer €, FIFO).
   - **Transaktionen:** Tabelle, neueste zuerst. Je Zeile gibt es „Bearbeiten“ (die Zeile wird zur Eingabezeile) und „Löschen“.
   - **Positionen:** Tabelle mit Firma, Ticker, Stück, Einstand, Kaufdatum, Gruppe, Branche, Kaufsteuer % und Bewertung (neueste oder eine bestimmte Datei).
     - Wo Transaktionen vorliegen, sind Stück, Einstand und Kaufdatum nur zur Anzeige da, denn sie kommen per FIFO aus dem Buch (`apply_to_positions`).
     - Je Zeile gibt es Bearbeiten und Löschen, dazu „Position hinzufügen“.
     - Firma ist eine Auswahl aus den vorhandenen Bewertungen, Branche eine Auswahl aus `SEKTOREN`.
   - **Konto:** Cash €, Cash-Zins p. a., Aktienverlusttopf €, ETF-Stück (EUNL) und der Bewertungen-Ordner, alles in einem kleinen Formular.
   - **Konfliktschutz:** Jedes Formular sendet die Änderungszeit von `depot.json` mit, die beim Laden galt. Hat sich die Datei seitdem geändert (zum Beispiel durch `nach_analyse.py`), wird nichts geschrieben. Es erscheint ein Hinweis, und das Formular wird mit dem frischen Stand neu angezeigt.
   - **Gespeichert wird immer das rohe Depot:** `json.loads`, dann die Änderung, dann `save_depot`. Abgeleitete Felder aus `load_depot` (Stück und Einstand aus dem Buch) landen also nicht zusätzlich in der Datei, außer sie wurden ausdrücklich eingegeben.
2. **Seite `/entwicklung`:** Inhalt und Kennzahlen wie der Streamlit-Reiter „Entwicklung“.
   - Kennzahlen: Ergebnis seit Start, gegen den ETF bei gleichen Käufen, geld- und zeitgewichtete Rendite, größter Rückgang.
   - Diagramme: `verlauf_chart`, `ergebnis_chart`, `beitrag_chart`, `gewichte_chart`.
   - Ist Yahoo nicht erreichbar, erscheint ein Hinweis statt eines Fehlers.
   - Weil die Kurse langsam kommen, wird der Diagrammteil per HTMX nachgeladen. Die Seite steht sofort.
3. **Seite `/treffsicherheit`:** der Inhalt von `presentation/pages/calibration.py` und dazu der Journal-Teil aus `portfolio.py` (`_journal_section`).
   - Aus `calibration.py`: Prognose gegen Ist (`interval_chart` und Tabelle), Rang-Verteilung (`pit_histogram`), Konvergenz Kurs → Wert, fehlende Ist-Werte.
   - Aus dem Journal: Entscheidungsjournal mit Kennzahlen gegen den ETF und „Treffsicherheit je Titel“ (`treffer_chart`) mit Auswahl des Laufs.
   - Die Streamlit-Reiter werden Abschnitte untereinander, ohne Reiter. Kursabhängige Teile werden nachgeladen.
   - Die Währung je Ticker für `kurse_eur_tr` kommt aus der jeweils neuesten Bewertung (Metadaten). Bisher kam sie aus einem Optimierungslauf, den es auf dieser Seite nicht gibt.
4. **Navigation:** Lagebild, Depot, Orders, Entwicklung, Treffsicherheit. Der Link „Streamlit (Pflege)“ entfällt.
5. **Port 8501.** `scripts/start_app.ps1` startet künftig das Pult, `scripts/start_web.ps1` entfällt.
6. **Streamlit vollständig entfernen:**
   - Dateien: `app.py`, `presentation/pages/`, `presentation/layout/`, `presentation/ui_helpers.py`, `.streamlit/`.
   - Die Abhängigkeit `streamlit` in `pyproject.toml`.
   - Tests, die nur Streamlit prüfen: unter anderem `test_dcf_gui_contract.py`, `test_portfolio_page.py`, `test_ui_builder_equivalence.py` und Streamlit-Teile in `test_ui_helpers.py` und `test_portfolio_next.py`.
   - Was danach nur noch toten Code bedient, fällt mit (zum Beispiel `infrastructure/config_io.py`, wenn kein Aufrufer bleibt).
   - Erhalten bleiben `presentation/charts`, `presentation/format.py` und `presentation/theme/tokens.py`, denn das Pult nutzt sie. `presentation/explanations.py` bleibt, wenn das Pult die Begriffe als Hilfetexte nutzt, sonst entfällt es.
7. **`research_kit.ui_check` bleibt unter demselben Namen** (externe Analyse-Skripte rufen sie auf). Statt des Streamlit-Assistenten rechnet sie über den Rechenweg der Pult-Firmenseite (`web.daten.simuliere` bzw. `MonteCarloEngine(build_simulation_config(cfg)).run()`) und gibt den P50 zurück. Die Zusage bleibt: Er muss dem gespeicherten `ergebnis` auf den Cent entsprechen.
8. **`scripts/nach_analyse.py`:** `restart_app` entfällt. Das Pult liest Bewertungen bei jedem Aufruf frisch und speichert Simulationen nach Pfad und Änderungszeit. Stattdessen prüft das Skript nur, ob `http://localhost:8501/` antwortet, und meldet es.
9. **Dokumentation:** README (Start, Aufbau, kein Cloud-Link), `CLAUDE.md`/`AGENTS.md`, sofern sie Streamlit nennen.

## Nicht-Ziele
- Keine Regler im Pult. „Neu rechnen“ nutzt immer `application.lauf.STANDARD` plus den Cash-Zins aus dem Depot.
- Kein Risiko/Allokation, kein Versionsvergleich als eigene Seite (die Firmenseite hat die Brücke), kein Excel-Export.
- Keine Anmeldung, kein Deployment.

## Anti-Ziele
- Eine Pflege, die einen Skript-Stand von `depot.json` überschreibt.
- Ein JavaScript-Build oder eine Tabellen-Bibliothek.
- Rechenlogik in `web/`: Die Seiten rufen nur `application/`, `domain/` und `presentation/charts` auf.
- Das Repo kann danach nicht mehr ohne Streamlit installiert oder getestet werden.

## Ansätze
- **A. Formulare (gewählt):** Je Aktion ein kleines Formular mit HTMX und sofortiger Speicherung mit Änderungszeit-Prüfung. Wenig Code, kein JS-Paket. Kurzes Konfliktfenster, denn nur eine Änderung ist offen.
- B. Tabelle wie in Streamlit: frei editierbar, ein Speichern-Knopf. Braucht eine Tabellen-Bibliothek oder viel eigenes JS, und ungespeicherte Änderungen bleiben länger offen. Verworfen.
- C. JSON-Editor: billig, aber ein Tippfehler zerstört das Depot. Verworfen.

## Meine Festlegungen (bitte prüfen)
- **Prüfung der Eingaben auf dem Server:**
  - Datum als ISO, Typ aus `TYPEN`, Zahlen ≥ 0.
  - Ein Ticker in Transaktionen muss eine Position haben.
  - Eine Position braucht Firma und Ticker.
  - Ein Ticker darf nur einmal vorkommen.
  - Fehler werden am Formular angezeigt, und es wird nichts geschrieben.
- **Löschen ohne Browser-Dialog** (`hx-confirm` erzeugt einen Browser-Dialog): Es gibt einen zweiten Klick „Wirklich löschen?“ in der Zeile. Rückgängig machen lässt sich ein Löschen über die Sicherung im Vault-Git.
- **Speichern atomar:** in eine temporäre Datei schreiben, dann `os.replace`. Ein Absturz mitten im Schreiben hinterlässt so kein halbes Depot. Das geschieht in `save_depot`, gilt also auch für die Skripte.
- **Kennung je Zeile:** Transaktionen haben keine ID. Die Zeile wird über ihren Index in der rohen Liste angesprochen. Die Änderungszeit-Prüfung stellt sicher, dass sich die Liste dazwischen nicht verschoben hat.
- Die Seite „Treffsicherheit“ fasst Kalibrierung und Journal zusammen, weil beide die Frage „lag das Modell richtig?“ beantworten.

## Dem Umsetzer überlassen
Genaues Layout der Formulare und Tabellen, Wortlaut, Aufteilung in Teilstücke, Reihenfolge der Abschnitte, Cache-Dauer für Kurse.

## Prüfung
- Tests mit dem FastAPI-TestClient gegen die `vault`-Fixture:
  - Transaktion anlegen, bearbeiten, löschen, danach `depot.json` lesen.
  - Position anlegen und bearbeiten. Ein doppelter Ticker wird abgewiesen.
  - Konto ändern.
  - Veraltete Änderungszeit: 409 bzw. Hinweis, die Datei bleibt unverändert.
  - Ungültige Eingabe: nichts geschrieben.
  - `/entwicklung` und `/treffsicherheit` antworten 200 und zeigen bei fehlenden Kursen einen Hinweis.
- `ui_check` gibt für eine Testbewertung den gespeicherten P50 zurück.
- Die volle Suite ist grün, und `pip install -e .` braucht kein `streamlit` mehr. `grep -r streamlit` findet außer Doku-Historie nichts.
- Echter Lauf auf Port 8501: Depot-Seite mit echtem Depot, eine Testtransaktion anlegen und wieder löschen (nur mit Freigabe), Entwicklung und Treffsicherheit mit echten Daten. Screenshots in Hell und Dunkel nur nach Freigabe.
