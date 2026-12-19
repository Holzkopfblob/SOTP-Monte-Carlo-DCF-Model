# FCFF: Reinvestition an das Wachstum koppeln (Weg B)

Stand 19.12.2026 · baut auf Branch `fcff-korrekturen` (68fd84d) auf

## Warum

Capex ist heute ein fester Anteil vom Umsatz, unabhängig vom Wachstumstempo; nur das NWC reagiert auf ΔUmsatz.
Ein simulierter Pfad, der schneller wächst (Fade-Ziehung oder Faktor-Schock `g_shock`), bekommt das Mehrwachstum
fast geschenkt. Befund 19.12. über die 140 aktuellen Bewertungen: von 263 Segmenten mit g > 3 % investieren 46 in
Jahr 1 netto nichts, Median-Sales-to-Capital ≈ 4. Ziel sind bessere Kaufentscheidungen auf einer Methode, die sich
mit der Literatur begründen lässt (Damodaran: Reinvestition = ΔUmsatz / Sales-to-Capital, Endwert über RONIC).

## Ziele

- Ein Rechenweg: Nettoreinvestition folgt dem Umsatzzuwachs jedes Pfads, auch unter Schocks.
- Endwert über RONIC: `FCFF_{T+1} = NOPAT_{T+1} · (1 − g/RONIC) − Dauer-Capex`, in sich stimmig mit dem Pfad.
- Bestehende Bewertungen, Labor und Szenarien laufen ohne Neuanalyse weiter; Jahr-1-FCFF (Check 11) und
  End-FCFF bleiben bei den Zentralwerten gleich.
- Neuer Check: Kapitalbedarf je Mehrumsatz gegen die Branche aus dem SEC-Panel.
- Neue Analysen schreiben die neuen Kürzel direkt: `research_kit` (`fade_pert`, `build_config`) und
  Research-Prompt (Formelteil, Regeln R-05/Telko/Flotte, Check-Tabelle, Teil 7) umgestellt; letzter Schritt im Plan.

## Nicht-Ziele

- Keine Neubewertung der Firmen, keine Änderung an Vault-JSONs.
- Panel nicht um Working Capital oder Zukäufe erweitern (später, eigener Schritt).
- Keine neue Kalibrierung der Bandbreiten; nur messen und berichten.
- Kein Pult-Umbau über das Anzeigen der neuen Parameter hinaus.

## Anti-Ziele (wäre ein Fehlschlag, auch wenn es rechnet)

- Zwei dauerhafte Rechenwege (alt und neu) im Engine-Kern.
- Bewertungen verschieben sich beim Umstellen still: Jede Abweichung im Median je Aktie > 1 % muss im
  Vergleichsbericht stehen und begründet sein.
- Telko-/Flottenregeln gehen verloren: weniger Wachstum darf Frequenz- oder Erhaltungs-Capex nicht freisetzen.

## Rechnung (neu)

Je Segment und Jahr t:

```
Umsatz, EBITDA, D&A, EBIT, Steuer (inkl. Verlustvortrag): wie bisher
NOPAT_t     = EBIT_t − Steuer_t
Reinv_t     = c_t · (Umsatz_t − Umsatz_{t−1}) + d · Umsatz_t
FCFF_t      = NOPAT_t − Reinv_t
```

- `c` = Kapitalbedarf je Euro Mehrumsatz = 1 / Sales-to-Capital, c ≥ 0. Parametriert als c statt S2C, weil
  „kein Kapitalbedarf“ dann 0 ist statt ∞.
- `c` fadet wie alle Treiber: `c_t = c_T + (c_1' − c_T) · e^(−λt)` (Eingabe ist der Fade-Start, wie überall).
- `c_T = (1 + g_TV) · NOPAT-Marge_T / RONIC` je Sample (der Faktor 1 + g, weil ΔUmsatz_{T+1} = g/(1+g) · Umsatz_{T+1};
  nur so ergibt sich exakt `NOPAT · (1 − g/RONIC)`, Korrektur 19.12. beim Planen) (NOPAT-Marge aus End-EBITDA, End-D&A, End-Steuer). Eingabe ist RONIC,
  nicht c_T: Die Telko-Regel (RONIC = WACC) wird so eine Eingabe statt einer Capex-Formel.
- `d` = Dauer-Capex netto über D&A in % vom Umsatz (Frequenzen, Erhaltungsüberhang, Flottenerneuerung); d fadet wie alle Treiber; Übersetzung: d_1 nimmt den Jahr-1-Rest auf (Ruling 6, 19.12.),
  darf negativ sein (Capex < D&A, Check 7 warnt dann wie bisher).
- Schrumpft der Umsatz, wird Kapital frei (Reinv < 0). **Meine Wahl**, symmetrisch wie bei Damodaran; Ausnahme ist
  `d`, das bleibt.
- Endwert Gordon: `FCFF_{T+1} = NOPAT_{T+1} · (1 − g/RONIC) − d · Umsatz_{T+1}`, also exakt `c_T · ΔUmsatz_{T+1}`
  mit c_T wie oben. Exit-Multiple unverändert.
- Brutto-Capex für Anzeigen und Kennzahlen: `D&A + Reinv`.

## Parameter

`SegmentConfig` bekommt `capital_per_revenue` (c, Verteilung), `ronic_terminal` (Verteilung) und
`maintenance_capex_pct` (d, fest oder Verteilung). `capex_pct_revenue*` und `nwc_pct_delta_revenue*` verschwinden
aus der Engine. In JSON/State neue Kürzel (Vorschlag `cpr`, `ronic`, `dcx`); die alten `cx`, `cx_term`, `nwc`,
`nwc_term` bleiben als Eingabe erlaubt und werden beim Laden übersetzt.

## Übersetzung alter Eingaben (beim Laden, `infrastructure/config_io.py`)

Fehlen die neuen Kürzel, werden sie aus den alten Zentralwerten abgeleitet (gleiche Definition wie Check 7 und
`_ronic_ops`, Endwerte, sonst Startwerte):

1. Ende: `R_T = cx_T − da_T + nwc_T · g/(1+g)` (in % Umsatz), `NOPATm_T = (em_T − da_T)(1 − tx_T)`.
   - g > 0 und R_T > 0: `RONIC_impl = g · NOPATm_T / R_T` (Definition wie Check 7 in `domain/checks.py`).
     Ist RONIC_impl ≥ WACC: `RONIC = RONIC_impl`, `d = 0`. Sonst `RONIC = WACC` und `d` = der Rest von R_T, der
     über das Wachstumskapital bei RONIC = WACC hinausgeht (Dauer-Capex, wie in `_ronic_ops`).
   - g ≤ 0 oder R_T ≤ 0: RONIC = ∞ (c_T = 0), `d = cx_T − da_T`.
2. Start: c_1 so, dass der Jahr-1-FCFF bei Zentralwerten gleich bleibt, gegeben d. Ergibt sich c_1 < 0 oder ist
   ΔUmsatz_1 ≤ 0: c_1 = 0 bzw. c_T, und die Abweichung erscheint im Vergleichsbericht (Check 11 zeigt sie ohnehin).
   Danach Fade-Start c_1' aus c_1 zurückrechnen (wie `fade_pert`).
3. Bandbreite: c ist bei festen übrigen Werten linear in cx ⇒ cx-Verteilung (PERT/Dreieck/…) über dieselbe lineare
   Abbildung auf c übertragen. Die NWC-Bandbreite entfällt (bei Zentralwert fest). RONIC fest.
4. Szenario-Ops laufen auf dem State vor dem Laden ⇒ Shifts auf `cx`/`nwc` wirken weiter über die Übersetzung.
   `+ronic` auf TV-g: Gibt es `ronic` im State, ist `+ronic` = reines `+` auf TV-g (RONIC bleibt von selbst);
   sonst bisherige Logik.

Das Labor (`application/labor.py`) erzeugt alte Kürzel und läuft damit über dieselbe Übersetzung.

## Checks

- **Check 7** neu: RONIC < WACC ⇒ Warnung (Wachstum vernichtet Wert); RONIC > 3 × WACC bei Brutto-End-Capex
  ≥ 8 % ⇒ Warnung wie bisher; d < 0 bei g > 0 ⇒ bisherige Warnung „Capex ≤ D&A“.
- **Check 6/Kennzahlen** (`valuation_metrics.implied_roic`, `reinvestment_rate`, `economic_profit`) auf c und d
  umstellen; das bisherige Formelartefakt bei Reinvestition ≤ 0 bleibt als INFO.
- **Neuer Check (Branche)**: aus dem Panel je Sektor die Verteilung von `Σ(capex − da) / ΣΔUmsatz` über
  5-Jahres-Fenster wachsender Firmen (ΔUmsatz > 0). Das Panel kennt kein NWC und keine Zukäufe ⇒ der Panelwert ist
  eine **Untergrenze** des wahren Kapitalbedarfs. Deshalb einseitig: Warnung, wenn c_1 (Zentralwert) unter dem P25
  der Branche liegt. Meldung nennt Branche, P25/P50 und n.

## Prüfung und Vergleich

- Tests: Kette auf Hand gerechnet (ein Segment, konstantes Wachstum = geometrische Reihe mit
  `FCFF_1 = NOPAT_1 − c·ΔUmsatz_1`), Endwert = `NOPAT·(1 − g/RONIC)/(r − g)`, Übersetzung erhält Jahr-1- und End-FCFF
  bei Zentralwerten, Schock: höheres `g_shock` ⇒ höhere Reinvestition, Schrumpfen gibt Kapital frei, d bleibt.
- Vergleichsbericht (Skript außerhalb des Repos, `Documents/KALIBRIERUNG-2026-12/reinvestition/`): je Firma Median,
  P5, P95 je Aktie alt (Branch `fcff-korrekturen`) vs. neu, Bandbreite P95/P5, Anzahl Segmente mit Jahr-1-Abweichung
  aus Schritt 2, Branchen-Check-Treffer. Kein Schreiben in den Vault.
- Ganze Suite grün (bekannt wackelig: `test_doppeltes_absenden_bucht_einmal`).

## Ansätze (erwogen)

- A: Nur Abweichungen vom erwarteten Pfad kosten Kapital. Kleiner Eingriff, lässt großzügige Grundannahmen stehen.
- **B (gewählt)**: volle Kopplung über c und RONIC. In sich stimmig, lehrbuchnah; verlangt die Übersetzung.
- C: nur Branchen-Check. Ändert die Rechnung nicht. Als Check in B enthalten.
- Für den Bestand erwogen: Branchenwerte als Standard, Neubewertung je Firma. Gewählt (**meine Wahl**):
  Übersetzung beim Laden, Branchen-Check markiert Ausreißer fürs nächste Quartalsupdate.

## Folgearbeiten (nicht in diesem Bau)

- `labor_bewertungen.parquet` nach dem Merge neu rechnen (Nutzer entscheidet den Zeitpunkt).
- Panel um Umlaufvermögen/Zukäufe erweitern, dann Branchen-Check zweiseitig.

## Festlegungen nach der Builder-Prüfung (Calls von Claude, vom Nutzer prüfbar)

1. **Endwert-Gleichheit:** Der Gordon-Endwert rechnet wie `steady_state_fcff` mit den Endwerten (c_T, End-Marge,
   End-D&A, End-Steuer), nicht mit c im Jahr T. Daher bleibt der End-FCFF der Übersetzung exakt gleich; im Jahr T
   des Pfads bleibt der Fade-Rest wie bei allen anderen Treibern (Toleranz im Test nur für Jahr 1 und T+1).
2. **c_1 begrenzen:** Bei Jahr-1-Wachstum (Zentralwert) < 1 % gilt c_1 = c_T (sonst explodiert c_1). Obergrenze
   c_1 ≤ 3 (Sales-to-Capital ≥ 0,33). Betroffene Segmente stehen im Vergleichsbericht.
3. **RONIC absolut:** RONIC ist eine feste Rendite und folgt nicht dem gezogenen WACC. Das entspricht dem alten
   Verhalten (End-Capex in % fest ⇒ implizites RONIC fest) und der Telko-Regel, die mit dem Zentral-WACC rechnete.
4. **Endwert bei g ≤ 0:** TV-g ist nie negativ (Regel). Der Wachstumsteil der Reinvestition im Endwert wird bei 0
   gekappt (`max(g, 0)`): keine ewige Kapitalfreisetzung, nur `d` bleibt. RONIC < g ergibt einen negativen End-FCFF
   und ist erlaubt (Check 7 warnt, weil RONIC < WACC). RONIC = ∞ ⇒ c_T = 0.
5. **Branchen-Check:** Sektor wie bisher über `domain/base_rates.sektor_of` (SIC) aus `load_panel()`; die Firma
   bekommt ihren Sektor, wie `universe_simulation` ihn heute bekommt. Ohne Sektor oder n < 30 Fenster ⇒ INFO,
   keine Warnung.
6. **Merge-Kriterium:** kein automatisches Tor. Der Vergleichsbericht listet jede Abweichung > 1 % mit Ursache
   (Jahr-1-Rest aus Schritt 2, Kappung c_1, Schock-Kopplung, Endwert); der Nutzer liest ihn vor dem Merge.
7. **State und Szenarien:** Die Übersetzung schreibt nichts zurück; der State behält die alten Kürzel. `+ronic`
   prüft auf das neue Kürzel `ronic` im State. Korrelation: der cx-Slot wirkt auf c über die lineare Abbildung bei
   Zentralwerten (Näherung, `ponytail:`-Kommentar).
8. **Altfelder:** `capex_pct_revenue*` und `nwc_pct_delta_revenue*` verschwinden aus `domain/models.py`; Tests
   werden auf die neuen Felder umgeschrieben. Kein Adapter im Domain-Kern, nur die Übersetzung in `config_io`.

## Dem Builder überlassen

- Namen der Felder und Kürzel, Ort der Übersetzungsfunktion, Aufteilung der Tests.
- Wie die 7×7-Intra-Korrelation abgebildet wird (Vorschlag: cx-Slot → c, nwc-Slot ungenutzt).
- Welche Pult-Anzeigen Capex/NWC zeigen und wie sie auf Brutto-Capex/c umgestellt werden.
