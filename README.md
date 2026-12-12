# 📊 SOTP Monte-Carlo DCF Modell

Lokale App (das „Pult“) zum Bewerten von Unternehmen und Führen eines Depots nach dem Modell.

## Was ist das?

Die App bewertet Unternehmen mit einem stochastischen **Sum-of-the-Parts-DCF** (Monte Carlo):

- Mehrere Segmente mit eigenen Treiber-Verteilungen (Wachstum, Marge, CAPEX, WACC usw.)
- Korrelationen zwischen Segmenten und optional innerhalb von Segmenten
- Ergebnis nicht als einzelner Wert, sondern als Verteilung (inkl. Risiko-/Qualitätsdiagnostik)

Bewertungen entstehen per Skript (`application/research_kit.py`, Analyse-Ordner im Vault) und liegen als JSON neben dem Depot. Die App zeigt sie an, simuliert sie nach und leitet daraus Zielgewichte und Orders ab.

## Starten

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install --group dev
powershell -File scripts\start_app.ps1      # http://localhost:8501
```

Pfade zu Depot, Research und Bewertungen: `infrastructure/paths.py` (Standard: Vault `05_PRIVAT/Finanzen`, per `SOTP_DEPOT`, `SOTP_RESEARCH`, `SOTP_BEWERTUNGEN` überschreibbar).

## Seiten

- **Lagebild** (`/`): „Heute zu tun“ (Bewertungen nachziehen, Termine der nächsten 14 Tage) und Bestand aus dem letzten Journal-Lauf, ohne Rechenlauf.
- **Firmenseite** (`/firma/<TICKER>`): fairer Wert, Verteilung, Kursverlauf, Wertbrücke, Szenarien, Versionsverlauf mit Überleitung, Dossier, Annahmen-Register, Termine.
- **Depot** (`/depot`): Transaktionen, Positionen und Konto pflegen. Jede Änderung wird sofort gespeichert; hat ein Skript `depot.json` inzwischen geändert, wird nichts überschrieben.
- **Orders** (`/orders`): „Neu rechnen“ im Hintergrund mit den festen Reglern aus `application/lauf.py`, schreibt den Lauf ins Journal.
- **Entwicklung** (`/entwicklung`): Depot aus dem Transaktionsbuch gegen dieselben Käufe im Weltmarkt-ETF.
- **Treffsicherheit** (`/treffsicherheit`): Kalibrierung (Prognose gegen Ist) und Entscheidungsjournal (Läufe gegen den ETF).

Specs: `docs/superpowers/specs/2026-12-12-sotp-pult-frontend-design.md`, `docs/superpowers/specs/2026-12-12-eine-app-design.md`.

## Research Prompt

Die Ergebnisqualität hängt direkt von der Qualität der Eingaben ab. Der Prompt in [prompts/sotp_research_prompt.md](prompts/sotp_research_prompt.md) liefert dafür einen strukturierten Standard: vollständige Parameter-Checkliste je Segment, einheitliches Format für Verteilungen, Begründungen und Quellen (`[Q1]`, `[Q2]`, …) und einen JSON-Block am Ende, den die Analyse-Skripte übernehmen.

Wichtig im Prompt: Prozent als Prozentwerte (`5.0` für 5 %), Beträge in Mio., Unsicherheit realistisch modellieren (nicht alles „Fest“), jede zentrale Annahme belegen, Konsistenzchecks ernst nehmen.

## Beispiel

[examples/airbus_sotp_config.json](examples/airbus_sotp_config.json): vollständiges 3-Segment-Setup für Airbus (Setup, Corporate Bridge, Segmentannahmen, Cross-Segment-Korrelationen, Intra-Segment-Copula) als Startpunkt für eigene Modelle.

## Tests

```powershell
.venv\Scripts\python.exe -X utf8 -m pytest -q
```

---

## ⚠️ Disclaimer / Haftungsausschluss

**Keine Anlageberatung**
Diese Anwendung und alle damit erzeugten Ergebnisse stellen ausdrücklich **keine Anlageberatung, Vermögensberatung, Finanzanalyse oder Empfehlung zum Kauf oder Verkauf von Wertpapieren oder sonstigen Finanzinstrumenten** dar. Die bereitgestellten Modelle, Berechnungen und Ausgaben dienen ausschließlich allgemeinen Informations- und Bildungszwecken. Sie ersetzen nicht die individuelle Beratung durch eine zugelassene Finanzfachkraft oder einen regulierten Finanzdienstleister.

**Keine Gewährleistung**
Dieses Tool wird **ohne jegliche Gewährleistung** bereitgestellt – weder ausdrücklich noch stillschweigend. Insbesondere wird keine Gewährleistung für Richtigkeit, Vollständigkeit, Aktualität, Eignung für einen bestimmten Zweck oder Fehlerfreiheit der Berechnungen und Ausgaben übernommen. Die Nutzung erfolgt auf eigene Gefahr.

**Haftungsausschluss**
Der Ersteller dieses Tools übernimmt **keinerlei Haftung** für finanzielle Verluste, entgangene Gewinne oder sonstige Schäden, die unmittelbar oder mittelbar aus der Nutzung dieses Tools oder der daraus gewonnenen Ergebnisse entstehen. Dies gilt insbesondere für Anlage- oder Investitionsentscheidungen, die auf Basis der generierten Ausgaben getroffen werden.

**KI-gestützte Entwicklung**
Dieses Tool wurde unter Einsatz von **GitHub Copilot** (einem KI-gestützten Programmierwerkzeug von GitHub/Microsoft) entwickelt. Die generierten Code-Bestandteile wurden soweit möglich geprüft, jedoch wird keine Garantie für die Korrektheit oder Sicherheit KI-generierter Anteile übernommen.

**Geltungsbereich**
Dieser Haftungsausschluss gilt für alle Nutzer dieser Anwendung unabhängig von ihrem Standort. Soweit zwingende gesetzliche Vorschriften eine Haftungsbeschränkung im Einzelfall ausschließen, bleibt die gesetzlich vorgeschriebene Haftung unberührt.
