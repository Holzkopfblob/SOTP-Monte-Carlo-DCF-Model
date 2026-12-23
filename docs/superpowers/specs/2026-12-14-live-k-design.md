# Live-k: Modellvertrauen aus den eigenen Bewertungen lernen (Design)

Stand 14.12.2026 · Entscheidungen des Nutzers: Weg C (Prognose-Kanal + Rendite-Kanal), beide Richtungen, ab sofort,
wissenschaftlich (vorab festgelegt, validiert), τ = 0,10.

## 1. Zweck

`k_vorsprung` (heute 0,143 aus `labor_parameter.json`) bestimmt, wie viel vom berechneten Vorsprung eines Titels das
Depot glaubt: `m_neu = etf + k · (m − etf)` (`portfolio_service.py:366`). k stammt aus 6.697 mechanisch
rekonstruierten US-Bewertungen 2014–2020. Angewendet wird es auf **Handbewertungen** mit eigenem Urteil. Ob dieses
Urteil den Vorsprung besser oder schlechter vorhersagt, misst heute niemand.

Live-k schätzt k für die eigenen Bewertungen. Das Labor dient als Prior. Zwei Datenkanäle kommen ab sofort dazu, jeder
mit seiner tatsächlichen Information gewichtet.

**Erfolg:** k bewegt sich, sobald und soweit die Daten es tragen, in beide Richtungen. Die Intervalle halten in der
Simulation, was sie versprechen. Jede Änderung von k im Depot lässt sich auf einen Kanal und eine Zahl zurückführen.

**Ziele**
- Posterior für k mit 90-%-Intervall und Beitrag je Kanal, monatlich.
- Der Prognose-Kanal reagiert in Monaten, weil Quartalszahlen echte Belege sind.
- Der Rendite-Kanal läuft ab dem ersten Tag mit. Sein Gewicht wächst mit der Haltedauer, eine Schwelle gibt es nicht.
- Regel, Kennzahl und Parameter liegen vor den ersten Live-Ergebnissen fest (Commit).

**Nicht-Ziele**
- σ_idio und den Exponenten live schätzen (bleiben aus dem Labor).
- Die Bänder der Jahr-1-Verteilungen anpassen (Test vom 16.11.: wirkungslos auf den Preis).
- Je-Firma-k oder je-Sektor-k.

**Anti-Ziele** (Fehlschlag, auch wenn es technisch läuft)
- k springt durch Kursrauschen, und das Depot schichtet um.
- Kennzahl, Fenster oder Parameter werden nach dem Blick auf Live-Ergebnisse gewählt („Forking Paths“).
- Mehrfachbewertungen einer Firma zählen als unabhängige Belege.
- Der Prognose-Kanal erhöht k ohne Nachweis, dass Prognosegüte im Labor Überrendite vorhersagt.

## 2. Modell

### 2.1 Schätzgröße und Prior
k_live = k_Labor + δ, mit δ ~ N(0, τ²), **τ = 0,10** (Nutzerentscheid 14.12.2026). Die Unsicherheit von k_Labor selbst
(Bootstrap-SE aus dem Labor) wird addiert: Var_prior = τ² + SE(k_Labor)².

### 2.2 Rendite-Kanal (Likelihood L_R)
- **Einheit:** Intervalle je Firma. Jede gespeicherte Bewertung (jüngste je `stand`) gilt vom Stichtag bis zum Stichtag
  der nächsten Bewertung derselben Firma oder bis heute. So überlappen die Intervalle nicht, und Engie mit drei
  Bewertungen am 14.12. ergibt ein Intervall (die letzte des Tages).
- **Vorsprung v_i** zu Intervallbeginn mit derselben Funktion wie im Depot (annualisierte Median-Rendite zum Kurs −
  ETF-Rendite) aus der Bewertungs-JSON und dem Kurs zum Stichtag in EUR. Nicht der tägliche Journalwert.
- **Überrendite y_i** = annualisierte Log-Rendite des Titels (Kurs) minus
  ETF-Log-Rendite über das Intervall, in EUR. Kurse aus `depot_journal.csv`. Fehlt das Journal für frühe Intervalle,
  dann aus derselben Kursquelle wie das Journal.
- **Modell:** y_i = a_m + k · v_i + ε_i mit Var(ε_i) = σ_x(h_i)², σ_x(h) = σ_idio_5j · (5/h)^e (Labor-Skalierung der
  annualisierten Streuung, e = idio_exponent, h_i = Intervalllänge in Jahren). Ein Monat hat so σ ≈ 1,45 p. a.,
  fünf Jahre 0,19. Weighted least squares mit Gewicht 1/σ_x(h_i)² liefert k̂_R und SE(k̂_R). Dieselbe Schätzgröße
  wie im Labor (Überrendite p. a. auf Vorsprung p. a.), unter der Annahme, dass der Zusammenhang über h linear ist.
- **Haltung egal:** Jede Bewertung zählt, auch bei Stück 0 oder nach einem Verkauf. Gemessen wird die Vorhersage,
  nicht das Depot; so entsteht keine Auswahl über Kauf und Verkauf.
- **Dividenden (Entscheidung Claude):** Kursrenditen gegen den ETF-Kurs. Der systematische Unterschied durch
  Dividenden landet im Achsenglied a_m und verzerrt k nicht.
- **Gemeinsame Schocks:** a_m ist ein Achsenglied je Startmonat. Es nimmt Markt-/Sektorschocks heraus, die alle
  Intervalle mit gleichem Start teilen. Bei < 5 Intervallen im Monat Zusammenlegung mit dem Nachbarmonat.
- **Robustheit:** Haupt-Schätzer WLS. Median-Regression (wie im Labor) als Sensitivität, nicht als Haupt-Schätzer, weil
  sie bei kleinem n keine verlässliche SE liefert.

### 2.3 Prognose-Kanal (Likelihood L_P)
- **Kennzahl (primär, einzige):** Rang-Abweichung q = mittlerer PIT − 0,5 der Jahr-1-Realisierungen. PIT aus
  `calibration_service.evaluate`, zuerst je Firma gemittelt (Wachstum und Marge gleich gewichtet), dann über Firmen.
  q < 0 heißt zu optimistisch.
- **Brücke γ aus dem Labor:** Die Labor-Regression bekommt den Interaktionsterm
  `überrendite_5J = a + k·v + γ·v·(PIT₁ − 0,5) + u` (Median-Regression wie `kalibriere`). PIT₁ ist der Rang des
  tatsächlichen Jahr-1-Umsatzwachstums in der Labor-Verteilung des Jahr-1-Wachstums. Dafür muss das Labor je Fall die
  Quantile des Jahr-1-Wachstums speichern (heute nur 5-J.-CAGR, `CAGR_Q`) ⇒ Labor-Erweiterung und Neulauf.
- **Live:** δ_P = γ̂ · (q_live − q_Labor) mit q_Labor = mittlere Rang-Abweichung der Labor-Fälle.
  Var(δ_P) = γ̂²·Var(q_live) + (q_live − q_Labor)²·Var(γ̂). Var(q_live) = Var(PIT je Firma)/n_Firmen, mindestens
  1/(12·n_Firmen). Das ist die Varianz eines gleichverteilten PIT und verhindert Übervertrauen bei kleinem n.
- **Marge:** Das Labor hat nur Umsatz. Die Marge geht live mit der gleichen γ in q ein. Das ist eine Annahme und wird
  in Abschnitt 6 als Schwäche geführt. Sensitivität: q nur aus Wachstum.

### 2.4 Posterior
Normal-normal, Präzisionen addieren sich. Weil beide Kanäle über dieselben Firmen laufen, werden ihre Varianzen
konservativ mit dem Faktor 1 + ρ̂ aufgeschlagen, ρ̂ = Korrelation von q_i und Rendite-Residuum je Firma, sobald
n ≥ 20, vorher ρ = 0,5 (festgelegt).

```
präz = 1/Var_prior + 1/Var_R + 1/Var_P
δ̂   = ((k̂_R − k_Labor)/Var_R + δ_P/Var_P) / präz
k_post = clip(k_Labor + δ̂, 0, 1);   SE = präz^(−1/2);   90-%-Intervall ± 1,645·SE
```

### 2.5 Anwendung im Depot
- Monatlich am 3. im bestehenden Labor-Lauf (`labor_monat.py`) nach k_Labor.
- Ergebnis in `live_k.json` neben `labor_parameter.json` (k_post, SE, Intervall, Beiträge, n je Kanal, Datum,
  Code-Commit).
- `labor_parameter()` liefert k_post statt k_Labor, wenn |k_post − zuletzt angewandt| > 0,02 (Hysterese), sonst den
  zuletzt angewandten Wert. Grenzen aus `GRENZEN` gelten weiter.
- Schalter `live_k_anwenden` (Standard an). Aus heißt: nur anzeigen.

## 3. Prüfungen vor dem Einsatz (vorab festgelegte Abbruchkriterien)

| Prüfung | Kriterium | Wenn verfehlt |
|---|---|---|
| γ außerhalb der Stichprobe: schätzen auf 2014–2017, prüfen auf 2018–2020 | Vorzeichen gleich und 90-%-Intervall von γ in der Prüfung schließt 0 aus | Prognose-Kanal aus (γ = 0), kein Nachjustieren |
| Simulationsstudie: 1.000 künstliche Live-Datensätze mit bekanntem k ∈ {0; 0,14; 0,3}, Struktur wie heute (Firmen, Stichtage, Realisierungsquote) | Abdeckung des 90-%-Intervalls 85–95 %, Verzerrung < 0,02 | Varianzmodell korrigieren, erneut prüfen, vor dem Einsatz |
| Placebo: Vorsprünge über Firmen permutieren, 200 Läufe | Mittel von δ̂ innerhalb ± 0,5 SE von 0 | Fehlersuche, kein Einsatz |
| Power: erwartete SE(k_post) nach 3/12/36 Monaten aus der Simulation | nur berichten | – |

Ergebnisse als Bericht in `docs/` und im Pult, mit Commit, bevor `live_k_anwenden` zum ersten Mal wirkt.

## 4. Vorab-Festlegung
- Dieses Dokument und der Auswertungscode werden committet, bevor eine Live-Auswertung angesehen wird. Der
  Commit-Hash steht in jeder `live_k.json`.
- Festgelegt: τ, die Kennzahl q, ρ-Startwert, Hysterese 0,02, Intervall-Definition, Lern- und Prüf-Jahrgänge.
- Jede spätere Änderung daran kommt als datierte Zeile ins Abweichungs-Log unten, mit Grund, und gilt erst ab dem
  nächsten Monatslauf.
- Sensitivitäten (Median-Regression, q nur Wachstum, ρ = 0 / 1) werden immer mitberichtet, wirken aber nie aufs Depot.

## 5. Anzeige (Pult, Seite Treffsicherheit)
```
Modellvertrauen k            0,151   [0,02 ; 0,28]   angewandt 0,143 (Änderung < 0,02)
  Labor (Prior)              0,143   τ 0,10
  Prognose-Kanal             +0,012  n 13 Firmen, q −0,04
  Rendite-Kanal              k̂ 0,9   ± 1,1   n 131 Intervalle, Ø 1,2 Monate
  Power: SE in 12 Monaten ≈ …
```

## 6. Bekannte Schwächen
- **Auswahl:** Die Firmen sind handverlesen, keine Zufallsstichprobe. k_live gilt für genau dieses Vorgehen.
- **Labor ≠ live:** Das Labor rechnet US-Firmen in USD auf 5 Jahre mit Umsatz, live sind es gemischte Märkte in EUR,
  Jahr-1-Wachstum und Marge. γ wird übertragen.
- **Marge ohne Labor-Brücke** (2.3).
- **Kanalkorrelation** nur über den Aufschlag 1 + ρ behandelt.
- **Rückwirkung:** k wirkt aufs Depot, nicht auf v_i. Der Vorsprung kommt aus der Bewertung, deshalb gibt es keinen
  Kreisschluss.

## 7. Umfang und Teile
1. Labor: Jahr-1-Wachstum-Quantile je Fall speichern, PIT₁ in `faelle_mit_ergebnis`, Interaktionsregression mit
   Bootstrap-SE für k und γ, Lern-/Prüf-Split. Neulauf des Labors.
2. `application/live_k.py`: Intervalle bauen, Rendite-Kanal, Prognose-Kanal, Posterior. Reine Funktionen.
3. Validierung: Simulationsstudie, Placebo, Power als Skript plus Bericht.
4. Einbindung: `labor_monat.py`, `live_k.json`, `labor_parameter()` mit Hysterese und Schalter.
5. Pult: Block auf der Seite Treffsicherheit.
6. Tests: Posterior-Rechnung gegen Handrechnung, Intervallbildung (Mehrfachbewertung, Verkauf), Hysterese,
   Abschaltung bei γ = 0.

## 8. Entscheidungen Claude (bitte prüfen)
- Kursrenditen statt Gesamtrenditen (2.2), Haltung egal (2.2), WLS als Haupt-Schätzer (2.2).
- Untergrenze Var(q) = 1/(12·n) (2.3), ρ-Startwert 0,5 (2.4), Hysterese 0,02 und Lauf am 3. (2.5).
- Abbruchkriterien und Simulationsgrößen in Abschnitt 3.

## 9. Dem Umsetzenden überlassen
Dateiaufteilung innerhalb der Teile, Bootstrap-Anzahl (≥ 500), Kursquelle für Intervalle vor Journalbeginn, Format des
Validierungsberichts.

## Ansätze (erwogen)
- **A, nur Rendite-Kanal ehrlich gewichtet:** sauber, aber k bewegt sich 1–2 Jahre praktisch nicht (SE ≈ 0,5 nach
  einem Jahr). Verworfen, weil „spürbar“ nicht erfüllt.
- **B, Rendite-Kanal mit schwachem Prior:** bewegt sich schnell, aber überwiegend durch Rauschen. Verworfen.
- **C, Prognose-Kanal + Rendite-Kanal (gewählt):** echte Belege jedes Quartal, Richtung beidseitig, Übersetzung in k im
  Labor gemessen statt geschätzt.

## Abweichungs-Log
| Datum | Änderung | Grund |
|---|---|---|
| 2026-12-14 | Rendite: Netto-Gesamtrendite EUR aus `kurse_eur_tr` (Dividenden nach Quellensteuer, ETF thesaurierend) statt Kursrendite | vorhandene, geprüfte Funktion; genauer. Vor jedem Live-Ergebnis festgelegt |
| 2026-12-14 | Vorsprung v_i und Intervallbeginn aus `depot_journal.csv` (erster Journaltag ≥ Stichtag der Bewertung), nicht aus der JSON zum Stichtagskurs | genau der Vorsprung, auf den k im Depot wirkt; Journal ab 04.12.2026, frühere Zeit geht verloren (ponytail: Rückrechnung per `simulate_valuation`, wenn die Februar-Intervalle gebraucht werden). Vor jedem Live-Ergebnis festgelegt |
| 2026-12-14 | Ergebnis Hypothese 1 (Jahr-1-Rang): γ_lern +0,176, γ_prüf +0,101 [−0,234; +0,605] ⇒ Prognose-Kanal nach Vorab-Regel aus | Prüfung nicht bestanden; kein Nachjustieren an Hypothese 1 |
| 2026-12-14 | Hypothese 2 (Nutzerentscheid): Brücke über den Rang der 5-J.-Umsatz-CAGR (PIT₅ aus `cagr5_q`), sonst identische Regression, Lern-/Prüf-Split und Bootstrap. Bonferroni für den zweiten Versuch: Prüf-Intervall 95 % statt 90 %. Live-Eingang erst, wenn 5-J.-Ist-Werte vorliegen; bis dahin trägt der Kanal nichts bei | zweiter Test auf denselben Labor-Daten, vor dem Rechnen festgelegt; strengere Schwelle gegen Mehrfachtesten |
| 2026-12-14 | Ergebnis Hypothese 2 (5-J.-CAGR-Rang): γ_lern −0,022, γ_prüf +0,883 [+0,314; +1,275] (95 %) ⇒ Vorzeichenwechsel, Prognose-Kanal bleibt nach Vorab-Regel aus | Effekt nur in den Jahrgängen 2018–2020, nicht zeitstabil; keine weitere Hypothese auf diesen Daten. Nächster Versuch erst mit neuem Jahrgang (2021 ab April 2027) als echter Prüf-Jahrgang |
| 2026-12-14 | Korrektur der Abweichung „Vorsprung aus dem Journal“: Das Journal speichert den mit k geschrumpften Vorsprung; v_i = vorsprung_pa ÷ k der Journalzeile (exakt, da Achse 0) | Fehler bei der Validierung gefunden (Streuung 0,006 statt ~0,04); sonst schätzt der Kanal k_wahr/k_angewandt. Vor jeder Betrachtung eines Live-k̂ korrigiert |
| 2026-12-14 | Review-Korrekturen vor dem ersten Monatslauf: (a) Bewertungen mit demselben Starttag (vor Journalbeginn, Wochenende) ergeben ein Intervall; (b) h = tatsächlich abgedeckte Kurszeit, Intervalle mit Kurs älter als 7 Tage vor Ende verworfen; (c) Prognose-Kanal per Konstante gesperrt, der Monatslauf testet γ nicht neu; (d) `live_k.json` wirkt nur, wenn ihr `k_labor` zum aktuellen Labor-k passt; (e) ρ = 0, wenn nur ein Kanal beiträgt (Doppelzählung nur bei zwei Kanälen); ρ̂ mit denselben Monatsgruppen | (a) verletzte das Anti-Ziel Mehrfachzählung und machte den ersten Validierungsbericht ungültig; (b) veraltete Kurse verkleinerten y und überschätzten das Gewicht; (c) monatlicher Neutest = Forking Paths; (d) veraltete Datei hätte neuen Prior überstimmt; (e) Spec 2.4 begründet den Aufschlag nur mit zwei Kanälen |
| 2026-12-14 | Validierung: Verzerrungs-Kriterium < 0,02 ist bei MC-SE ≈ 0,13 (1.000 Läufe) nicht prüfbar und wird nur berichtet; Simulation folgt exakt dem WLS-Modell und kann Modellfehler nicht zeigen | ehrlicher als die zwischenzeitliche Toleranz max(0,02; 2·MC-SE) |
| 2026-12-14 | Neue bekannte Schwäche (zu Abschnitt 6): Varianzmodell überträgt den Labor-Exponenten auf Tage; Residuen gleicher Kalenderfenster teilen Sektor-, Stil- und β-Schocks, die die Startmonat-Achse nicht fängt ⇒ SE(k̂_R) eher zu klein. Vor nennenswertem Gewicht der Rendite-Spur: geklumpte SE und Simulation mit Faktor × β | Review 14.12.; heute Gewicht < 0,1 % |
| 2026-12-17 | Einmalige Übersteuerung der Hysterese: `k_angewandt` 0,143 → 0,1417 (= `k_post` vom 14.12.) von Hand in `live_k.json` (Sicherung `live_k.vor_override_2026-12-17.json`). Schwelle 0,02 bleibt | Nutzerentscheid, getroffen nach Ansicht von k̂, also nicht vorab festgelegt |
| 2026-12-23 | Probelauf Horizont-Skalierung (Spec labor-naeher Abschnitt 18/19), **vor dem Lauf festgelegt**: `rebalance` alt/neu im selben Prozess mit denselben Kursen und derselben Simulation, κ 0,01. Varianten: V0 linear mit `labor_parameter()` (heute), H1 k = k₅ × 5 / 10 (= 0,5 × V0), H2 k = 0,031 (untere Grenze k × h 0,31 / 10), H3 k = 0,112 (obere Grenze 1,12 / 10). Es wird nur berichtet, was sich im Depot ändert (Gewichte, Orders, Umschlag, Titelzahl); **`k_vorsprung` im Depot ändert sich dadurch nicht**, eine Änderung braucht eine eigene datierte Zeile mit Nutzerentscheid | Befund Stufe H: k fällt mit h, k × h ab h = 2 flach (teilweise bestätigt, Intervalle breit); Depot nutzt 5-J.-k bei 10 J. Horizont (Extrapolation). Nur der Probelauf, keine Parameteränderung |

