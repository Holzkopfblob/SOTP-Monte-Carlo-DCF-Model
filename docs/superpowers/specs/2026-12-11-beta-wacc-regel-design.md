# Einheitliche Beta-/WACC-Regel: Entwurf (11.12.2026)

Status: **Entwurf, wartet auf Freigabe.** Nichts davon ist gebaut, kein Bewertungs-JSON wird verändert.

## Anlass und Ziel
- Das Modell rechnet je Beta-Punkt ERP ≈ 4,3 pp mehr Eigenkapitalkosten, der Markt preist rund 1 pp (Studie `06_INVEST/SOTP-Modell/Markt-WACC je Branche 2026-12-02.md`, n = 97, Spearman −0,49).
- Blume (β' = ⅔β + ⅓) ist seit 02.12. Standard. Sehr niedrige Branchen-Betas bleiben trotzdem auffällig (Iberdrola: β_u 0,33, WACC ≈ 4,5 %, P50 10,71 € gegen 23,02 €).
- **Erfolgsmaß (Nutzer, 11.12.):** Die Regel muss über die Zeit spätere Realisierungen besser vorhersagen. Kein Anpassen an heutige Kurse.

## Nicht-Ziele
- Keine Neuberechnung der 21 Bewertungen in diesem Schritt.
- Keine Branchen-Sonderregeln, die nur eine Firma retten (Anti-Ziel: Iberdrola „reparieren“).
- Kein Feintuning von Parametern an denselben Kursen, an denen getestet wird.

## Wichtige Einsicht
`realisierungen.csv` (13 Zeilen, Wachstum und Marge) prüft die Cashflows, nicht den Diskontsatz. Der Diskontsatz ist nur an späteren **Kursrenditen** prüfbar. Deshalb drei Bausteine.

## Ansatz: A + B + C zusammen
Alternativen (A allein, B allein, C allein) wurden verworfen: A ist ein 10-Monats-Rückblick, B braucht Quartale bis zum ersten Ergebnis, C testet nichts.

### C: Literatur-Prior (zuerst, Grundlage für die Varianten)
Kurze Notiz im Vault, die jede Regel-Variante mit Quelle und Begründung belegt: Blume 1971, Vasicek 1973, Black/Jensen/Scholes 1972, Frazzini/Pedersen 2014, Berk/DeMarzo (Schuldenbeta), Damodaran (Cash-Korrektur). Sie legt fest, **welche höchstens vier Varianten** getestet werden, bevor ein Test läuft.

Vorläufige Variantenliste (Annahme, Umsetzer prüft gegen C):
1. V0 Status quo: Blume ⅔/⅓ auf Damodaran-Branchen-β.
2. V1 Rohes β ohne Blume (Referenz).
3. ~~V2 stärkere Schrumpfung~~ entfällt (11.12.): Literaturwert 0,6 (Frazzini/Pedersen, nur über Replikation belegt) liegt zu nah an Blume 0,67.
4. V3 V0 plus Untergrenze des Branchen-β_u (z. B. 0,5), ebenfalls aus der Literatur begründet.

### A: Rückwärts-Test (ENTFÄLLT, 11.12.: nicht machbar)
- **Nachprüfung:** Die 16 Februar-JSONs haben das alte Schema (version 1): nur Eingaben, weder P50 noch Sensitivitäten noch Kurs bei Bewertung. Ein Test bräuchte Neusimulation alter Bewertungen mit damaligem Modellstand, bei n ≈ 16. Das ist den Aufwand nicht wert. Ersatz: B startet sofort und liest ab jetzt `metadata.kurs_bei_recherche`, `metadata.stichtag` und `quellen.s0_wacc` der neuen JSONs.
- Der folgende Text bleibt als Verworfenes stehen:
- **Datenlage geprüft (11.12.):** Das Journal `depot_journal.csv` reicht nur 04.–11.12.2026 (7 Tage), taugt also nicht. Die 297 Bewertungs-JSONs stammen aus Februar (16), November (121) und Dezember (158). Nur die 16 Februar-Bewertungen haben ~10 Monate Kursverlauf, alle anderen höchstens 2–6 Wochen. A ist deshalb **kein belastbarer Test**: n ≈ 16, kein Quintil-Spread möglich, nur grobe Rang-Korrelation. Zweck: Skript und Pipeline erproben, grobe Plausibilität, die Auswertung wird zum Ausgangspunkt von B.
- Datenbasis: gespeicherte Bewertungs-JSONs mit den ±1-pp-WACC-Sensitivitäten (`ergebnis.szenarien`) plus Kurse aus Yahoo.
- Je alter Bewertung und Variante: WACC der Variante, P50 daraus durch Interpolation der gespeicherten Sensitivitäten (keine Neusimulation).
- Zielgröße: Überrendite des Titels gegen den Weltmarkt-ETF (EUNL.DE) über 3 und 6 Monate nach dem Bewertungsdatum.
- Statistik: Rang-Korrelation zwischen Modelllücke log(P50/Kurs) und späterer Überrendite, gesamt und je Beta-Tercil. Dazu Quintil-Spread. Konfidenzintervalle per Bootstrap über Firmen.
- Ehrlichkeit: höchstens 4 Varianten, vorab festgelegt. Mehrfachtests werden im Bericht genannt. Überlappende Zeiträume werden als eine Beobachtung je Firma und Horizont gezählt, nicht als unabhängig.

### B: Vorwärts-Test (dauerhaft)
- Eine Regel wird mit **Datum eingefroren** (Datei im Repo, Hash im Vault-Protokoll). Ab dann zählt nur, was sie vorher nicht kannte.
- Neues Skript wertet nach jedem Quartalsende dieselben Kennzahlen wie A aus und hängt sie an eine Protokolldatei an (mit Datum, Variante, n).
- Entscheidungsregel vorab: Eine Variante ersetzt die Standardregel erst, wenn sie über mindestens zwei aufeinanderfolgende Quartalsauswertungen im Quintil-Spread besser liegt und ihr Bootstrap-Intervall die Standardregel nicht mehr einschließt. Davor bleibt Blume.

## Rahmen und Grenzen
- A hat nur ~16 Firmen mit ~10 Monaten; die Masse (176 Firmen) hat eine Bewertung vom Nov./Dez. 2026. **Die belastbare Antwort kommt erst über B**, frühestens nach dem ersten vollen Quartal (März 2027) mit ~100+ Firmen; ein Marktzyklus bleibt zu wenig für einen Beweis.
- Preise können aus Dividenden/Splits verzerrt sein: Überrenditen auf Basis angepasster Kurse (Yahoo adj. close) in EUR.
- Der Test misst Preisannäherung, nicht innere Werte. Eine Lücke kann echte Fehlbewertung sein oder weiter bestehen.
- Neues Skript: eigener Ordner `Documents/KALIBRIERUNG-2026-12/` neben `markt_wacc.py`, Ergebnis als Vault-Notiz in `06_INVEST/SOTP-Modell/`. Der Modellcode (`domain/beta.py`, `application/research_kit.py`) bleibt unverändert, bis B eine Regeländerung rechtfertigt.

## Dem Umsetzer überlassen
- Genaue Bootstrap-Größe, Horizonte neben 3 und 6 Monaten, Dateiformat der Protokolldatei.
- Wie die Sensitivitäten zu interpolieren sind (linear in WACC genügt, Fehler im Bericht ausweisen).
- Aufnahme eines Kontrollbands (Zufalls-Lücke) zur Einordnung des Quintil-Spreads.

## Meine Annahmen (bitte prüfen)
- Zielgröße 3 und 6 Monate Überrendite gegen EUNL.DE.
- Vier Varianten, V3 mit Untergrenze 0,5.
- Freigabe-Schwelle: zwei Quartale in Folge.
