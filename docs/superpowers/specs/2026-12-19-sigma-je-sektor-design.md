# σ_idio je Sektor, geschrumpft, mit CRPS-Prüftest (Design)

Stand 19.12.2026 · Entscheidungen des Nutzers: σ je Sektor für die **Depotgewichte**; Weg A (zum globalen Wert
geschrumpft); Übernahme nur nach einem **Prüftest per CRPS**. Alles Übrige sind Vorschläge des Entwurfs, vom Nutzer
am 19.12. als Ganzes bestätigt („Passt so“).

## 1. Zweck

Das Depot legt auf die Halte-Rendite jedes Titels ein idiosynkratisches Rauschen σ_x = σ_idio_5j · (5/H)^Exponent
(`portfolio_service.py:357`). σ_idio_5j (heute 0,188, mit dem neuen FCFF-Kern 0,193) ist **ein** Wert für alle Titel,
kalibriert im Labor auf 90 % Abdeckung der tatsächlichen 5-J.-Aktionärsrendite (`labor.kalibriere`, `sigma_fuer`).

Im Labor streut der Fehler je Sektor sehr verschieden (σ für 90 % Abdeckung, 5 J., neuer Kern): Versorger 0,13,
Immobilien 0,14, Industrie 0,18, Konsum 0,20, Telko 0,42, Energie 0,59. Mit einem gemeinsamen σ bekommen Energie und
Telko zu schmale, Versorger zu breite Bänder ⇒ das Depot überschätzt die Sicherheit von Energie-/Telko-Titeln und
unterschätzt die von Versorgern.

**Erfolg:** Das Depot rechnet je Sektor mit dem σ, das die Daten tragen, und zwar nur, wenn ein vorab festgelegter
Test außerhalb der Lernjahre zeigt, dass die Vorhersageverteilung damit besser wird.

**Ziele**
- σ je Sektor, zum globalen σ geschrumpft (empirisches Bayes), monatlich aus `labor_monat`.
- Einmaliger Prüftest Lernen 2014–17 / Prüfen 2018–20 per CRPS, Regel vor dem Rechnen datiert festgelegt.
- Nach Bestehen: Depot nutzt σ des Sektors; ohne Sektor das globale σ.

**Nicht-Ziele**
- Anzeige der verbreiterten Bänder im Pult (eigene Baustelle).
- Schiefe/Tails (44 % der Fälle unter, 25 % über dem Band): Rauschen bleibt normalverteilt.
- `tau_branche` (gemeinsamer Branchenfehler) und `sigma_zins` unverändert.
- Exponent und `bias` je Sektor (bleiben global; ein Exponent je Sektor aus zwei Horizonten wäre zu wackelig).
- Live-k: `live_k_lauf` rechnet weiter mit dem **globalen** σ_idio_5j (Live-k-Regeln ändern sich nur über deren
  Abweichungs-Log).

**Anti-Ziele** (Fehlschlag, auch wenn es technisch läuft)
- Sektor-σ werden übernommen, obwohl sie außerhalb der Lernjahre nicht besser vorhersagen (Probe 19.12.: ungeschrumpft
  sinkt die Prüf-Abdeckung 91,1 % → 89,7 %).
- Regel, Kennzahl oder Schrumpfung werden nach dem Blick auf das CRPS-Ergebnis gewählt.
- Mehrere Jahrgänge derselben Firma zählen im Test als unabhängig.
- Depotgewichte ändern sich still: jede Übernahme steht in `labor_parameter_historie.csv` mit alten und neuen Werten.

## 2. Modell

### 2.1 Vorhersageverteilung eines Labor-Falls
Wie heute in `abdeckung`: Mitte m = re_p50 + bias; linke Halbbreite lo = √((re_p50 − re_p5)² + (Z90·σ)²), rechte
hi = √((re_p95 − re_p50)² + (Z90·σ)²), Z90 = 1,645. Als Verteilung gelesen: zweiseitige Normalverteilung um m mit
σ_links = lo/Z90, σ_rechts = hi/Z90 (P5 und P95 treffen dann genau lo und hi).

### 2.2 σ je Sektor (roh)
σ̂_s = `sigma_fuer(d[sektor == s], bias)` mit globalem bias (wie heute, Ziel 90 %), für h = 5.

### 2.3 Schrumpfung (log-σ, empirisches Bayes, Momentenmethode)
- ℓ_s = log σ̂_s, ℓ_0 = log σ_global (globales `sigma_fuer` auf allen Fällen).
- Stichprobenvarianz v_s = 1/(2·n_s) mit n_s = Zahl **verschiedener Firmen** im Sektor (nicht Fälle; Mehrfachjahrgänge
  sind nicht unabhängig).
- Zwischen-Sektor-Varianz τ² = max(0, Var_s(ℓ_s) − Mittel_s(v_s)), Var über Sektoren mit n_s-Gewichten nicht nötig
  (ungewichtet).
- w_s = τ²/(τ² + v_s); ℓ̃_s = ℓ_0 + w_s·(ℓ_s − ℓ_0); σ̃_s = exp(ℓ̃_s).
- Sektoren mit weniger als 30 Firmen: σ̃_s = σ_global.
- Kalibrierung danach nicht erneut auf 90 % zwingen (die Schrumpfung ist das Modell).

### 2.4 Horizont
σ̃_s gilt für 5 J.; das Depot skaliert wie heute mit dem **globalen** Exponenten: σ_x,s = σ̃_s · (5/H)^Exponent.

## 3. Prüftest (einmalig, vorab festgelegt)

1. Lernen auf Fällen mit t ∈ 2014–2017 (h = 5, `am_rand ≤ 0,05`, `tsr_pa_vorsichtig` vorhanden): bias_L, σ_global,L,
   σ̃_s,L nach 2.2–2.3.
2. Prüfen auf t ∈ 2018–2020: je Fall CRPS der Verteilung 2.1 einmal mit σ_global,L (Basis), einmal mit σ̃_s,L
   (Sektor; Fälle ohne Sektor oder mit Sektor < 30 Firmen ⇒ σ_global,L), beide mit bias_L.
3. CRPS: Näherung über den Quantilverlust, CRPS ≈ 2 · Mittel_τ Pinball_τ(y, q_τ) über τ = 0,01 … 0,99 (99 Stufen),
   q_τ aus der zweiseitigen Normalverteilung. (Builder darf die geschlossene Form der zweiseitigen Normalverteilung
   nehmen, wenn er sie gegen die Näherung prüft; Abweichung < 1 %.)
4. Kennzahl Δ = Mittel CRPS(Sektor) − Mittel CRPS(Basis), über Prüf-Fälle.
5. Unsicherheit: Bootstrap mit Ziehen **nach Firma** (cik), 2.000 Wiederholungen, fester Seed; 90-%-Perzentilintervall.
6. **Bestanden ⇔ Δ < 0 und obere Intervallgrenze < 0.**
7. Mitberichtet, wirkt aber nicht: Abdeckung je Sektor (Basis/Sektor), Δ je Sektor, Δ mit ungeschrumpftem σ̂_s.

Regel 1–6 kommt mit Datum ins Abweichungs-Log unten **vor** dem Lauf. Offenlegung: Am 19.12. wurde vor dieser Spec eine
Probe mit **ungeschrumpften** σ und **Abdeckung** (nicht CRPS) angesehen (Ergebnis oben unter Anti-Zielen); CRPS und
die Schrumpfung wurden danach gewählt, die Probe ist also bekannt.

**Bei Bestehen:** Konstante `SIGMA_SEKTOR_FREIGEGEBEN = True` (Muster wie `PROGNOSE_KANAL_FREIGEGEBEN`), Ergebnis ins Log.
**Bei Nichtbestehen:** Konstante bleibt `False`, Ergebnis ins Log, kein Nachjustieren auf diesen Daten; nächster
Versuch erst mit neuem Prüf-Jahrgang (2021, ab April 2027) und neuer datierter Regel.

## 4. Einbau

- `application/labor.py`: `sigma_je_sektor(d5, bias, sigma_global) -> dict[str, float]` (2.2–2.3); `kalibriere`
  liefert zusätzlich `sigma_idio_sektor` (Dict Sektor → σ̃_s) und `n_firmen_sektor`.
- `plausibel`: jedes σ̃_s in (0,05; 1,0) (eigene Grenze, weil Energie roh 0,59 über der globalen Grenze 0,5 liegt);
  sonst wie heute ⇒ nicht übernommen.
- `labor_parameter.json`: neues Feld `sigma_idio_sektor`; `labor_parameter()` gibt es durch; Historie-CSV bekommt die
  Spalte als JSON-Text.
- `application/portfolio_service.py`: `Params` bekommt `sigma_idio_sektor: dict[str, float] | None = None`. Ist es
  gesetzt **und** `SIGMA_SEKTOR_FREIGEGEBEN`, nimmt Zeile 357 je Titel σ_s des Sektors (`v["schock"]["sektor"]`),
  sonst `sigma_idio_5j`. Seed-Ströme `idio|{name}` unverändert.
- `scripts/labor_sigma_sektor_test.py`: der Prüftest aus Abschnitt 3; schreibt Ergebnis nach
  `~/Documents/KALIBRIERUNG-2026-12/sigma_sektor/` (JSON + kurze MD), nicht ins Repo.
- Tests: Schrumpfung mit Handwerten (zwei Sektoren, bekanntes τ², w_s); Sektor < 30 Firmen ⇒ global; CRPS-Näherung
  gegen geschlossene Form der Normalverteilung (Spezialfall σ_links = σ_rechts); Depot nutzt σ_s nur mit Freigabe;
  Titel ohne Sektor ⇒ global.

## 4a. Festlegungen nach der Builder-Prüfung (19.12.)
1. **Datenstand:** `labor_bewertungen.parquet` und `labor_faelle.parquet` sind am 19.12. mit dem neuen FCFF-Kern neu
   gerechnet (alt: `*.vor_fcff_b.parquet`). Der Test läuft auf diesem Stand.
2. **Wer den Test startet (Nutzerentscheid 19.12.):** Gebaut werden Code und Tests. Die Regel kommt datiert ins
   Abweichungs-Log und wird committet. Der Prüftest auf echten Daten startet erst nach Freigabe durch den Nutzer. Bei
   Bestehen wird `SIGMA_SEKTOR_FREIGEGEBEN` nach der Vorab-Regel gesetzt, ohne weiteres Ermessen.
3. **Unplausibles σ̃_s (Entwurf):** Nur `sigma_idio_sektor` fällt weg (Depot auf global), k, σ_global und Exponent
   laufen weiter. `plausibel` meldet Sektor-Fehler getrennt; `labor_monat` schreibt dann das Feld nicht.
4. **Sektormenge für τ² (Entwurf):** nur Sektoren mit ≥ 30 Firmen, „Sonstige“ zählt mit (Depot nutzt sie nicht,
   sie stützt aber τ²). σ̂_s wird vor dem Logarithmus auf 0,05 nach unten begrenzt (`sigma_fuer` kann 0 liefern).
   τ² = 0 ⇒ alle σ̃_s = σ_global ⇒ Δ = 0 ⇒ Test nicht bestanden; das ist ein gültiges Ergebnis.
5. **30-Firmen-Schwelle im Test (Entwurf):** gezählt im Lernfenster 2014–17; im Monatslauf auf allen Jahrgängen.
6. **Sektornamen (geprüft):** Alle 140 Depot-Positionen tragen einen der Labor-Sektoren (Industrie 29, Gesundheit 20,
   Konsum 19, Auto 13, Software/IT 12, Halbleiter/Elektronik 12, Rohstoffe/Chemie 9, Telko 8, Versorger 7, Energie 7,
   Konsum/Dienste 3, Immobilien 1). Ein Titel mit unbekanntem Sektor nimmt σ_global; `rebalance` hängt eine Warnung mit
   Namen an seine `warnings` (kein Eingriff in `scripts/depot_run.py`).
7. **Historie (Entwurf):** eigene Datei `labor_sigma_sektor_historie.csv` (Stand, Sektor, n_firmen, σ̂_s, w_s, σ̃_s,
   übernommen) statt neuer Spalte in `labor_parameter_historie.csv` (fester Header, Anhängen).
8. **Monatliche Drift (Entwurf):** keine Hysterese; σ̃_s ändern sich mit dem Labor monatlich, die Historie zeigt es.
   Der Test gilt einmal für die Methode, nicht je Monat.

## 5. Bekannte Grenzen
- n_s in Firmen ist grob; Jahrgänge derselben Firma tragen teils neue Information. Konservativ (schrumpft stärker).
- Das Prüffenster 2018–20 enthält 2020 (Pandemie) ⇒ Energie/Immobilien-Regime; ein Bestehen heißt „in diesem Regime
  besser“, nicht „immer“.
- Labor-Fälle sind US-Ein-Segment-Bewertungen; Handbewertungen im Depot sind SOTP mit Urteil. Übertragung wie bei k.

## 6. Nebenbefund (nicht Teil dieser Spec)
`labor_run.py` holt die Zinsen bei FRED; am 19.12. kam HTTP 403. Der Monatslauf am 03.01. (`labor_monat` ruft
`labor_run`) bricht daran ab, bis das behoben ist.

## Abweichungs-Log
| Datum | Änderung | Grund |
|---|---|---|
| 2026-12-19 | Prüfregel festgelegt vor dem Lauf: Abschnitt 3 Punkte 1–6 mit Festlegungen 4a (Schwelle 30 Firmen im Lernfenster, τ² nur über Sektoren ≥ 30 Firmen, Untergrenze 0,05 vor log). CRPS über 99 Mittelpunkt-Stufen τ = (i + 0,5)/99 statt 0,01 … 0,99 (Fehler gg. geschlossener Form < 0,1 % statt ≈ 1 %). Skript `scripts/labor_sigma_sektor_test.py`, Bootstrap 2.000 nach Firma, Seed 0. Bekannt vor dem Lauf: Probe vom 19.12. (ungeschrumpft, Abdeckung) | Vorab-Festlegung; Gitter vor jedem Ergebnis gewählt, aus dem Test gegen die geschlossene Form |
| 2026-12-19 | Ergebnis Prüftest (Nutzerfreigabe „ya“): Δ CRPS +0,00083 [+0,00014; +0,00153] ⇒ nach Vorab-Regel **nicht bestanden**; `SIGMA_SEKTOR_FREIGEGEBEN` bleibt `False`. Ergebnis `~/Documents/KALIBRIERUNG-2026-12/sigma_sektor/pruefung.md` | Vorab-Regel angewandt |
| 2026-12-19 | Befund nach dem Lauf (Diagnose, keine Neuberechnung des Vergleichs): mittlerer CRPS 52,7 bei Median 0,07; P99,9 61, Maximum 159.907. Ursache: wenige Labor-Fälle mit absurden Engine-Quantilen der EK-Rendite (z. B. MSG Networks 2019 re_p50 ≈ 2·10⁵ p. a., Maxar 2019 re_p95 ≈ 1,6·10⁴, Windstream, iHeart, Nielsen), vermutlich Hebel d_e in r_E = r + d_e·(r − k_d). Der Mittelwert misst damit fast nur diese Fälle; die Spec sah keinen Ausreißer-Filter vor. Ob der Test ungültig ist und ein zweiter Versuch mit Filter/robuster Kennzahl folgt, entscheidet der Nutzer; bis dahin gilt das Ergebnis | Testdesign-Lücke ehrlich festgehalten, bevor ein gefilterter Vergleich angesehen wird |
| 2026-12-19 | Nutzerentscheid: erster Versuch ungültig (Mittelwert von absurden Fällen beherrscht), **zweiter Versuch** auf denselben Daten, vor dem Rechnen festgelegt: (1) Filter: Fälle mit re_p95 > 1,0 (100 % p. a.) fallen vor Lernen **und** Prüfen heraus (`FILTER_P95_SEKTOR`); (2) sonst identisch zu Abschnitt 3 (Lern-/Prüfjahre, Schrumpfung, CRPS, Bootstrap 2.000 nach Firma, Seed 0); (3) Schwelle 95 % statt 90 % (Bonferroni für den zweiten Versuch, wie Live-k H2); (4) zusätzlich robust: Median der Fall-Differenzen CRPS(Sektor) − CRPS(global) < 0. **Bestanden ⇔ Δ < 0, obere 97,5-%-Grenze < 0 und Median-Δ < 0.** Bei Bestehen nutzt `kalibriere` für das Sektor-σ denselben Filter (globales σ unverändert ungefiltert). Kein dritter Versuch auf diesen Daten; danach erst Jahrgang 2021 (ab April 2027). Bekannt vor dem Lauf: ungefilterte Tabelle je Sektor des ersten Versuchs; ein gefilterter Vergleich wurde nicht angesehen | zweiter Test auf denselben Labor-Daten; strengere Schwelle und robuste Zusatzbedingung gegen Mehrfachtesten und Ausreißer |
| 2026-12-19 | Ergebnis zweiter Versuch (Nutzerfreigabe): 225 Fälle gefiltert, 2.924 Prüffälle, CRPS global 0,1224 (jetzt plausibel). Δ +0,00074 [+0,00014; +0,00141] (95 %), Median-Δ +0,000056 ⇒ alle drei Bedingungen verfehlt, **nicht bestanden**; `SIGMA_SEKTOR_FREIGEGEBEN` bleibt `False`. Größter Beitrag: Energie (σ̃ 0,57 aus 2014–17 mit Ölpreisverfall, Δ +0,055 je Fall). Kein weiterer Versuch auf diesen Daten; nächster frühestens mit Jahrgang 2021 als Prüfjahrgang (ab April 2027) und neuer datierter Regel | Vorab-Regel angewandt |
