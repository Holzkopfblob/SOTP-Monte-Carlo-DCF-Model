# 📊 SOTP Monte-Carlo DCF Modell (Web-App)

Diese README ist für Nutzer der gehosteten Anwendung:

👉 https://sotp-monte-carlo-dcf-model.streamlit.app/

Sie erklärt **was** die App macht, **wie** du sie effizient nutzt und **warum** der Research Prompt der wichtigste Input-Baustein ist.

## Was ist das?

Die App bewertet Unternehmen mit einem stochastischen **Sum-of-the-Parts-DCF** (Monte Carlo):

- Mehrere Segmente mit eigenen Treiber-Verteilungen (Wachstum, Marge, CAPEX, WACC usw.)
- Korrelationen zwischen Segmenten und optional innerhalb von Segmenten
- Ergebnis nicht als einzelner Wert, sondern als Verteilung (inkl. Risiko-/Qualitätsdiagnostik)

## Warum der Research Prompt?

Die Ergebnisqualität hängt direkt von der Qualität deiner Eingaben ab.

Der Prompt in [prompts/sotp_research_prompt.md](prompts/sotp_research_prompt.md) liefert dafür einen strukturierten Standard:

- Vollständige Parameter-Checkliste für alle Segmente
- Einheitliches Format für Verteilungen, Begründungen und Quellen
- Strikte Zitationslogik (`[Q1]`, `[Q2]`, …)
- Ein JSON-Block am Ende, den die App direkt übernimmt – inklusive Begründung je Parameter

Kurz: Der Prompt sorgt dafür, dass du aus „Meinung“ belastbare, nachvollziehbare Inputs machst.

## Wie nutzen? (empfohlener Ablauf)

1. **Research vorbereiten**
	- Kopiere den Prompt aus [prompts/sotp_research_prompt.md](prompts/sotp_research_prompt.md)
	- Ersetze `[UNTERNEHMEN]`
	- Führe ihn mit einem Modell/Tool mit Web- und Datenzugriff aus

2. **Ergebnis in die App übernehmen**
	- Sidebar → **📋 Research-Ergebnis einfügen** → komplette LLM-Antwort einfügen → **Übernehmen**
	- Alle Werte stehen danach im Wizard; unter jedem Feld steht die Begründung (📎) mit Quellenverweis, das Quellenverzeichnis liegt in der Sidebar
	- **Setup → Segmente:** prüfen und bei Bedarf anpassen
	- **Simulation:** Lauf starten
	- **Ergebnisse:** Verteilungen, Risiko, Treiber und Qualität interpretieren

3. **Version speichern**
	- Nach der Simulation **⬇️ Konfiguration speichern**: Die Datei enthält Annahmen, Quellen und das Ergebnis (P5/P50/P95)
	- Das Ergebnis wird nur gespeichert, wenn es zu genau diesen Annahmen gehört – wer nach dem Lauf noch etwas ändert, muss neu simulieren

4. **Versionen vergleichen**
	- Sidebar → **🔍 Versionsvergleich** → zwei oder mehr gespeicherte Dateien hochladen
	- Zeitleiste: Bewertung je Version (P50 mit P5–P95-Spanne) neben dem Kurs zum Recherchezeitpunkt
	- Diff-Tabelle: welche Annahme sich wie geändert hat – mit der neuen Begründung daneben
	- Szenarien (konservativ / Base / Upside) lassen sich genauso als Versionen vergleichen

## Beispiel-Konfiguration

Im Repository ist eine fertige Beispieldatei enthalten:

- [airbus_sotp_config.json](examples/airbus_sotp_config.json)

Sie enthält ein vollständiges 3-Segment-Setup für Airbus (Setup, Corporate Bridge, Segmentannahmen, Cross-Segment-Korrelationen und Intra-Segment-Copula) und eignet sich als Startpunkt für eigene Modelle.

**Import in der App:**

1. In der Sidebar unter **💾 Speichern / Laden** auf **Konfiguration laden (.json)** klicken.
2. Die Datei [airbus_sotp_config.json](examples/airbus_sotp_config.json) auswählen.
3. **⬆️ Konfiguration anwenden** ausführen.
4. Danach durch **Setup → Segmente → Simulation** navigieren.

## Was im Prompt besonders wichtig ist

- **Einheiten:** Prozent als Prozentwerte (z. B. `5.0` für 5 %), Beträge in Mio.
- **Verteilungen:** Unsicherheit realistisch modellieren (nicht alles auf „Fest“)
- **Quellen:** Jede zentrale Annahme belegen und zitieren
- **Konsistenzchecks:** Plausibilitätsprüfungen im Prompt ernst nehmen

## Ergebnis-Interpretation (praktisch)

- Nutze nicht nur den erwarteten Wert, sondern v. a. Quantile (z. B. P5/P50/P95)
- Prüfe, welche Treiber Sensitivität und Tail-Risiko dominieren
- Achte auf Qualitätsindikatoren (Konvergenz, TV/EV-Anteil, Robustheit)

## Pult (Port 8502)

Schnelle Leseoberfläche neben der Streamlit-App: `scripts\start_web.ps1`, dann http://localhost:8502.

- **Lagebild** (`/`): „Heute zu tun“ (Bewertungen nachziehen, Termine 14 Tage) und Bestand aus dem letzten Journal-Lauf, ohne Rechenlauf.
- **Firmenseite** (`/firma/<TICKER>`): fairer Wert, Verteilung, Kursverlauf, Wertbrücke, Szenarien, Versionsverlauf mit Überleitung, Dossier, Annahmen-Register, Termine.
- **Orders** (`/orders`): „Neu rechnen“ im Hintergrund mit den Standard-Reglern (`application/lauf.py`), schreibt ins Journal.

Das Pult schreibt nichts außer dem Journal. Depot-Pflege, Bewertungs-Assistent, Regler, Risiko und Treffsicherheit bleiben in Streamlit (Port 8501). Spec: `docs/superpowers/specs/2026-12-12-sotp-pult-frontend-design.md`.

## Troubleshooting (Web-App)

- **Keine Ergebnisse sichtbar:** Im Schritt **Simulation** den Lauf starten.
- **Werte wirken unplausibel:** Quellen, Einheiten und Verteilungsparameter aus dem Prompt gegenprüfen.
- **Instabile Aussagen:** Mehr Iterationen wählen und Annahmenbandbreiten prüfen.

## Hinweis

Diese README beschreibt bewusst den Nutzer-Workflow der gehosteten App. Technische Setup-/Entwicklerhinweise sind hier nicht im Fokus.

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
