# Modellzeugnis: Welchen Teilen des Modells kann ich trauen? (Design)

Stand 23.12.2026 · Auftrag des Nutzers: Vertrauen aus den eigenen Zahlen aufbauen statt auf k zu warten. Regeln festgelegt **vor** dem ersten Rechnen.

## 1. Ziel und Grenzen
Vier Teile, jeder mit eigenem Urteil. Keine Gesamtnote. **Nichts davon ändert k**, Zielgewichte oder Bewertungen automatisch; k ändert sich nur über das Abweichungs-Log der Live-k-Spec.

Nicht prüfbar mit Quartalszahlen: Endmarge, Wachstum nach Jahr 5, WACC. Ein gutes Zeugnis für Jahr 1 beweist diese Annahmen nicht.

## 2. Gemeinsame Regeln
- Einheit ist die **Firma**. Mehrere Quartale oder Kennzahlen einer Firma sind keine unabhängigen Belege; Bootstrap immer über Firmen (2.000 Ziehungen, Seed 42, 90 %-Intervall).
- Urteil erst ab **20 Firmen** je Teil und Kennzahl, vorher nur Tabelle mit dem Vermerk „kein Urteil“.
- Nur Ist-Werte aus `realisierungen.csv` mit Quelle. Fehlendes ist nie 0. Marge ab dem 1. Quartal, Wachstum erst ab 3 Quartalen von Jahr 1 (Regel 18.11.).
- Verglichen wird gegen die Version, die **vor** der Meldung galt.
- Die Februar-Bewertungen (altes Modell) werden getrennt ausgewiesen und zählen nicht zum Urteil.

## 3. Teil 1: Treffer
Rang des Ist-Werts in der Jahr-1-Verteilung (`calibration_service.evaluate`), je Firma und Kennzahl der längste belegte Zeitraum.
- Hauptkennzahlen mit Urteil: **Marge, Wachstum**. CapEx, D&A und Steuerquote nur beschreibend (viele Tests ⇒ zufällige Funde).
- **Schief**, wenn das Intervall des mittleren Rangs 0,5 ausschließt und die Abweichung mindestens 0,05 beträgt.
- **Bänder zu eng / zu weit**, wenn das Intervall des Anteils zwischen P5 und P95 die 90 % ausschließt.
- Quartalsmargen schwanken mit der Saison. Unter 4 Quartalen wird zusätzlich saisonbereinigt gerechnet (Ist − (Vorjahresquartale − damaliges LTM)); ein Urteil gilt nur, wenn beide Rechnungen übereinstimmen.
- Nettoschuld, Aktienzahl, Pensionen: Das Modell hat dafür einen Stand, keine Prognose ⇒ nur Veränderung zur nächsten Bilanz, in Teil 3 als Wertwirkung. Zinsaufwand kommt im Modell nicht vor (FCFF) ⇒ nicht prüfbar.

## 4. Teil 2: Gegen die simple Prognose
Simpel = Marge der letzten zwölf Monate bleibt (`metadata.basis_marge`), Wachstum bleibt wie im letzten LTM. Je Firma Differenz |Ist − P50| − |Ist − simpel|, Median mit Intervall. **Besser / schlechter**, wenn das Intervall 0 ausschließt, sonst „kein Unterschied belegt“.

## 5. Teil 3: Wirkung in Geld
Je Kennzahl den Jahr-1-Wert der alten Version auf das Ist verschieben (Endwerte unverändert) und den P50 neu rechnen. Ausweis in % des P50: Median des Betrags je Kennzahl. Beschreibend, kein Test; dient der Reihenfolge der Verbesserungen.

## 6. Teil 4: Wertkorrekturen
**Frage:** Schließt sich die Lücke zwischen Wert und Kurs dadurch, dass der Wert nachgibt?

- Quelle: gespeicherte Überleitungen (`ergebnis.ueberleitung`), Schritte in log-Punkten ln(P50 nach / P50 vor).
- Klassen: **I** neue Information (Zahlen, Ausblick, Ereignis, Vorrücken der Basis) · **U** eigene Korrektur einer Annahme ohne neue Meldung · **M** Methode oder Regel über mehrere Firmen (Beta, ERP, Telko, Ansatz von Beteiligungen) · **K** Kapitalmarkt (Zins, Kurse) · **X** nicht trennbar (Neubau, Schritte nur „Segment n“).
- Die Klasse wird **ohne Blick auf den Betrag** vergeben und steht in `wertkorrekturen_klassen.csv` im Bewertungsordner. Neue Schritte zeigt das Skript mit maskierten Zahlen; die Firma bleibt bis zur Einordnung draußen.
- Einheit: Firma × Kalenderquartal. Alle Überleitungen darin werden summiert, Startlücke L = ln(P50 / Kurs) der ersten Ausgangsversion (P50 auf heutigem Modell).
- **Korrektur** C = Summe I + U. Firmen ohne I/U zählen nicht (nichts Neues gelernt), Firmen mit X nur als Sensitivität.
- Hauptmaß: b aus der Median-Regression C = a + b·L. b = 0: Wert bleibt im Schnitt stehen; b = −0,5: die Hälfte der Lücke verschwindet durch die eigene Korrektur.
- Urteil ab 20 Firmen: Obergrenze < 0 ⇒ **„Wert läuft zum Kurs“**; Untergrenze > −0,25 und Intervall enthält 0 ⇒ **„stabil“**; sonst **„offen“**.
- Daneben beschreibend: I und U getrennt, Kursbewegung R = ln(Kurs neu / Kurs alt), Zahl der Firmen mit Korrektur Richtung Kurs (|C| ≥ 1 %).

**Schwächen:** Bei jeder Neubewertung ist der Kurs bekannt; eine Anpassung kann Anker statt Einsicht sein. Updates entstehen oft nach Kursbewegungen oder Nachrichten (Auswahl). Die Einordnung in Klassen ist Urteil. b ist keine Schätzung von k: k misst den Kurs, b den Wert.

## 7. Ablauf
1. Teil 4 jetzt (Skript `scripts/wertkorrekturen.py`), Ergebnis in Abschnitt 8, danach nach jeder Meldewelle.
2. Teile 1–3 mit der Meldewelle Januar/Februar 2027. Erstes Urteil zur Marge, sobald 20 Firmen da sind; Wachstum frühestens August 2027 (Basis September 2026 + 3 Quartale).
3. Regeländerungen nur als datierte Zeile unten, vor dem Blick auf das Ergebnis.

| Datum | Änderung | Grund |
|---|---|---|
| 23.12.2026 | Erste Einordnung der Schritte vor dem ersten Lauf festgelegt, SHA-256 `aed5578a860c7f3a…` | Nachweis der blinden Einordnung |
| 23.12.2026 | Nur Technik, **nach** dem ersten Blick: Blume-Schritt in die feste Methodenliste (Beta, wie in Abschnitt 6 definiert), Ausgangsversion über das gespeicherte Datum, Tausenderkomma, Kette nach Ausgangsdatum sortiert, P50 ≤ 0 ausgeschlossen. Klassen, Maß und Schwellen unverändert | Erster Lauf erfasste nur 2 statt 11 Firmen |

## 8. Teil 4, erster Lauf (23.12.2026)
11 Firmen mit neuer Information oder eigener Korrektur (14 mit nicht trennbaren) ⇒ **kein Urteil**, Schwelle 20.

- b = −0,47, Intervall [−0,57; +0,01]. Von 9 Firmen mit spürbarer Korrektur ging der Wert bei 6 Richtung Kurs. Rangkorrelation Lücke/Korrektur −0,58.
- **Nicht robust:** ohne Stellantis b = −0,02, ohne Broadcom oder ohne Marvell −0,19. Wenige große Korrekturen tragen das Bild.
- Neue Information und eigene Korrekturen einzeln: b −0,02 und −0,03, also auch dort kein klarer Befund.
- Alle Firmen liegen in einem Quartal, und die Updates häufen sich bei Titeln mit Nachrichten (Auswahl).

Lesart: Verdacht, kein Befund. Nächster Lauf nach der Meldewelle Januar/Februar 2027.
