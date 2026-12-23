# Labor näher an die Handbewertungen (Design)

Stand 23.12.2026 · Entwurf von Claude, Nutzer will das Labor „näher an unsere Bewertungen“ (23.12.2026). Noch nichts gerechnet:
Schnitte, Kennzahlen und Entscheidungsregeln stehen hier vor dem ersten Ergebnis (wie in der Live-k-Spec).

## 1. Ausgangslage

`k_vorsprung` (0,14) bestimmt, wie viel vom Modell-Vorsprung das Depot glaubt. Er stammt aus 6.800 mechanisch gebauten US-Bewertungen
(Stichtage 30.06.2014–2020, Ergebnis 3 und 5 Jahre später, `labor_bewertungen.parquet`), wird aber auf Handbewertungen angewendet.

Die eigenen Bewertungen reichen für eine direkte Messung nicht: 341 Dateien, 185 Firmen, früheste vom 21.02.2026, 95 % seit November 2026.
Der Rendite-Kanal von Live-k (Spec 14.12.) hat damit nur Monate an Kursen. Das Labor muss die Handbewertung nachbilden, nicht ersetzen.

### Unterschiede Labor ↔ Handbewertung (Code: `application/labor.py::light_config`)

| Baustein | Labor heute | Handbewertung |
|---|---|---|
| WACC | fest 8 % für alle | β_u der Branche, rf, Länderzuschlag, Spread (R-15, Kit `wacc`) |
| Wachstum Jahr 1 | Basisrate der Kohorte (Median, Band aus P5/P95) | Ausblick, Backlog, Segmente |
| Endmarge | Basisrate der Kohorte (Median-Änderung) | LTM-Niveau ohne Firmenziel (R-04) |
| Reinvestition | Capex % Umsatz, Endwert D&A + halbe Lücke, NWC 10 % | c aus Historie, RONIC 1,5–3 × WACC, d (R-05, R-05a/b) |
| Brücke | nur Nettoschulden | Leasing, Pensionen, Minderheiten, Mindestkasse, Sonstiges (R-21 bis R-27) |
| Steuer | 30 % bis 2017, danach 24 % | effektive Quote mit Band |
| Segmente | eines | SOTP |
| Preis | Börsenwert des Streubesitzes (Public Float) | Börsenkurs × ausstehende Aktien |
| Einmaleffekte | keine Bereinigung | R-07 |

Wachstum Jahr 1 und Segmentwissen lassen sich nicht ohne Urteil nachbilden. WACC, Reinvestition, Brücke und Endmargen-Regel schon.

## 2. Ziele, Nicht-Ziele, Anti-Ziele

**Ziele**
1. Messen, ob k für Titel wie die unseren (Großwerte, Handregeln) anders ausfällt als für das gesamte Labor.
2. Das Labor mit den mechanisierbaren Handregeln wiederholen und k gepaart (gleiche Fälle) vergleichen.
3. Jede Änderung von k auf eine Messung, einen Schnitt und eine Zahl zurückführen.

**Nicht-Ziele**
- Handbewertungen der Vergangenheit nachbauen (Abschnitt 5, Leck).
- σ_idio, Exponent und Sektor-σ neu schätzen (bleiben im Labor-Ablauf, `labor_monat`).

**Anti-Ziele** (Fehlschlag auch bei laufendem Code)
- Schnitte, Kennzahl oder Grenzen werden nach dem Blick auf Ergebnisse gewählt.
- k steigt, weil die Gewichte „zu klein wirken“.
- Mehrere Schnitte werden gerechnet und der günstigste berichtet (alle werden berichtet, auch die ungünstigen).

## 3. Stufe A: Teilstichproben (kein Neulauf, nur Auswertung)

Ausgangsdaten: `labor_faelle.parquet` (Fälle mit Ergebnis über 3 und 5 Jahre).

**Kennzahl:** k aus Median-Regression `Überrendite p. a. = a + k · Vorsprung p. a.` (`labor.lad`, wie `kalibriere`), 90-%-Intervall per Bootstrap,
nach `cik` geklumpt (eine Firma über mehrere Jahre zählt als ein Beleg), 2.000 Ziehungen, Horizont 5 Jahre (Hauptwert) und 3 Jahre (Gegenprobe).

**Schnitte (fest, vor dem ersten Lauf):**
1. Größe: Public Float ≥ 10 Mrd. $ („Großwerte“, nähert unsere S&P-100-/DAX-Auswahl an) gegen Rest.
2. Vorsprung: Quartile des Vorsprungs (prüft, ob k bei großem Vorsprung höher ist, also ob eine feste Schrumpfung falsch geformt ist).
3. Zeit: Lernjahre 2014–2017 gegen Prüfjahre 2018–2020.
4. Gruppe: Sektorgruppen mit mindestens 150 Fällen (Rest zusammengefasst).

**Lesart:** Ein Schnitt weicht nur ab, wenn sein 90-%-Intervall den Gesamtwert 0,14 nicht enthält. Es gibt vier Schnitte, also wird die Schwelle nicht
nachträglich verengt oder gelockert (keine Mehrfachtest-Korrektur, daher gilt jeder Treffer als Hinweis, nicht als Beleg).

## 4. Stufe B: Labor v2 mit den Handregeln

Neue Funktion `light_config_v2`, das alte Labor bleibt unverändert (Vergleich, Rückbau). Gleiche Fälle, gleiche Stichtage, gleiche Ergebnisse.

| Baustein | v2 |
|---|---|
| WACC | rf am Stichtag (vorhanden), β_u der Damodaran-Branche zum Januar des Jahres (Archiv), Hamada/Blume wie `wacc`, Spread aus Zinsdeckung (feste Tabelle), Länderzuschlag 0 |
| Endmarge | LTM-Marge des Vorjahres (R-04) statt Basisrate-Median; Band wie Labor |
| Reinvestition | `cpr` aus dreijährigem Mittel (Capex + Zukäufe − Abschreibung) / Δ Umsatz, ≥ 0; RONIC 2 × WACC; d = 0 |
| Brücke | Nettoschulden + Minderheiten + Pensionsdefizit aus XBRL (soweit tagbar), sonst 0 mit Flag |
| Steuer | wie Labor |
| Wachstum | wie Labor (kein Urteil nachbildbar) |

**Messung:** gepaart: k_v2 gegen k_alt auf identischen Fällen (Differenz mit Bootstrap), Abdeckung des P5–P95-Bandes, mittlerer CRPS, Anteil Fälle mit
Flag. Dazu die Stufe-A-Schnitte auf v2.

**Prüfpunkte vorab:** (a) Damodaran-Betas Januar 2014–2020 müssen abrufbar sein, sonst entfällt der WACC-Baustein und v2 läuft nur mit den
anderen. (b) Fälle ohne tagbare Brückenposten bleiben im Labor (Flag), werden nicht stillschweigend ausgelassen. (c) Rechenzeit: `labor_run` ist
abbruchfest und setzt fort; Sicherung der Datei vorher.

## 5. Stufe C: blinde Handbewertungen der Vergangenheit (nicht empfohlen)

Bewertungen von Firmen zu Stichtagen 2014–2020 mit Handregeln nachbauen, ohne das Ergebnis zu kennen. Problem: Claude (auch ein Subagent) kennt viele
Ausgänge. Anonymisierte Zahlenpakete (Name, Datum und Skala entfernt) mindern das Leck, aber Branche und Zahlenbild verraten die Firma oft. Ergebnis wäre
bestenfalls eine Plausibilitätsprobe, keine Kalibrierung. Nur auf ausdrücklichen Wunsch.

## 6. Stufe D: Vorwärtsmessung (läuft)

Live-k misst laufend. Jede Bewertung hat Stichtag und Kurs. Sobald je Firma ein Jahr Haltedauer liegt, trägt der Rendite-Kanal. Das Labor ist bis
dahin der Prior. Der Prognose-Kanal bleibt gesperrt, solange nicht belegt ist, dass Prognosegüte Überrendite vorhersagt.

## 7. Entscheidungsregel für k

k ändert sich nur, wenn alle drei gelten:
1. Der Unterschied zwischen Schnitt/v2 und dem Gesamtlabor ist im 90-%-Intervall von Null verschieden,
2. er bleibt in den Prüfjahren 2018–2020 bestehen (Lernjahre bestimmen die Richtung, Prüfjahre bestätigen),
3. er beträgt mindestens 0,05 in k.

Die Übernahme läuft über das Abweichungs-Log der Live-k-Spec (datiert, vor dem Blick auf Depotwirkung). Bleibt der Befund aus, bleibt k und die
Aussage lautet: Das Labor-k gilt auch für Großwerte und Handregeln.

## 8. Aufwand (Schätzung, nicht gemessen)

| Stufe | Inhalt | Aufwand |
|---|---|---|
| A | Skript `labor_schnitte.py`, Bericht | etwa ein halber Tag |
| B | `light_config_v2`, Damodaran-Archiv, XBRL-Brücke, Lauf, Vergleich | zwei bis drei Tage, davon Rechenzeit im Hintergrund |
| C | nur auf Wunsch | – |

## 9. Entscheidungen des Nutzers (23.12.2026)

1. Schwelle „Großwerte“: **10 Mrd. $ Public Float**.
2. **Stufe B erst nach dem Ergebnis von Stufe A entscheiden.**

## Abweichungs-Log

- 23.12.2026, vor dem ersten Lauf: Stufe A vergleicht jeden Schnitt mit dem Gesamt-k **desselben Horizonts** (5 J. ≈ 0,14, 3 J. Gegenprobe), Ausreißer-Begrenzung
  des Vorsprungs (1.–99. Perzentil) mit den Grenzen der Gesamtstichprobe, Fallauswahl wie `kalibriere` (`am_rand ≤ 0,05`, Ergebnis vorhanden).
  Skript `scripts/labor_schnitte.py`, Bericht `<SOTP_DATA>/labor_schnitte_2026-12-23.md`.
- 23.12.2026, nach dem ersten Lauf (offen als Korrektur gekennzeichnet): Die Quartils-Regressionen (Schnitt „Vorsprung“) sind methodisch ungeeignet. Auf einen abgeschnittenen
  Bereich der Erklärgröße gelegt, steigt die Steigung künstlich (Q1: k = 2,5). Ersatz: Median-Überrendite je Quartil gegen Median-Vorsprung (Bootstrap nach cik, 500 Ziehungen),
  gleiche Fälle, gleiche Quartilsgrenzen. Beide Darstellungen stehen im Bericht; die Regressionsquartile zählen nicht für die Entscheidungsregel.

## 10. Ergebnis Stufe A (23.12.2026)

Bericht: `<SOTP_DATA>/labor_schnitte_2026-12-23.md`. Gesamt-k hier 0,136 (Parameterdatei 0,1417: Fallauswahl wie `kalibriere`, aber anderer Bootstrap-/Rundungsstand, Abweichung klein).

| Schnitt | Befund (5 J.) | Regel erfüllt? |
|---|---|---|
| Großwerte (Float ≥ 10 Mrd. $, 1.579 Fälle) | k 0,22 (−0,03 bis 0,48) gegen Rest 0,16 | Nein: Intervall enthält 0,136 |
| Zeit | Lernjahre 0,114, Prüfjahre 0,148 | Stabil, kein Unterschied |
| Sektoren (13) | alle Intervalle enthalten 0,136 | Nein; bei 3 J. weicht Konsum/Dienste ab (0,70), ein Treffer aus 13 (bei 10 % wären ~1,3 zufällig) |
| Vorsprung (Medianvergleich 5 J.) | Median-Überrendite −11,2 / −8,2 / −6,4 / −7,3 % bei Median-Vorsprung −4,8 / −1,7 / +0,9 / +7,7 % | Konkav: steil von Q1 nach Q2, flach von Q3 nach Q4 |

Folgerung: **k bleibt**. Keiner der Schnitte erfüllt die Entscheidungsregel (Abschnitt 7). Nebenbefunde (keine Entscheidungsgrundlage):
- Die Beziehung ist konkav: Im oberen Vorsprungsbereich, in dem Handbewertungen meist liegen, bringt mehr Vorsprung im Labor keine zusätzliche Überrendite (Q3 → Q4 im Median −6,4 → −7,3 %).
- Die Median-Überrendite gegen den S&P 500 ist in allen Quartilen negativ (−6 bis −11 % p. a.): Der typische Fall blieb hinter dem kapitalgewichteten Index zurück. Das ist der Achsenabschnitt a, nicht k.
- k fällt mit dem Horizont (3 J.: 0,33, 5 J.: 0,14); das Depot rechnet mit 5-J.-k bei 10 Jahren Horizont (`horizon_years` 10 im Faktor-Modus).

Stufe B: Entscheidung nach diesem Ergebnis offen (Nutzer).

## 11. Stufe A2: Form der Beziehung, Horizont, Achsenabschnitt (23.12.2026, vor dem ersten Lauf)

Gleiche Daten wie A (`labor_faelle`, Fälle wie `kalibriere`), kein Neulauf der Bewertungen. Skript `scripts/labor_schnitte2.py`, 1.000 Bootstrap-Ziehungen nach `cik`
(weniger als in A, damit der Lauf unter einer Stunde bleibt), Bericht `<SOTP_DATA>/labor_schnitte2_2026-12-23.md`.

**Frage 1: Ist die Beziehung konkav?** Stückweise lineare Median-Regression mit Knick beim Gesamt-Median des Vorsprungs m₀:
`y = a + k_u · min(x − m₀, 0) + k_o · max(x − m₀, 0)`, x wie in A begrenzt (1.–99. Perzentil). Ausgewiesen: k_u, k_o, Differenz k_u − k_o, je mit 90-%-Intervall; auch getrennt für
Lernjahre 2014–2017 und Prüfjahre 2018–2020. *Konkav bestätigt*, wenn k_u − k_o im Gesamtlauf und in Lern- und Prüfjahren das Intervall ohne 0 hat.

**Frage 2: Wie hängt k vom Horizont ab?** k (lineare Median-Regression wie in A) für h = 1, 2, 3, 4, 5 Jahre auf **denselben Fällen** (Schnitt der Fälle mit Ergebnis in allen fünf Horizonten),
damit nur der Horizont variiert. Ein Horizont von 10 Jahren ist mit Stichtagen bis 2020 nicht messbar; es wird nichts extrapoliert.

**Frage 3: Wie groß ist der Achsenabschnitt a?** Aus denselben Regressionen, für h = 3 und 5, gesamt und Großwerte (Float ≥ 10 Mrd. $), mit Intervall. a ist die Median-Überrendite gegen den S&P 500 bei Vorsprung 0.

**Entscheidungsregeln:**
- k ändert sich nicht aufgrund von A2. Befunde gehen als Vorschlag an den Nutzer, jede Änderung über das Abweichungs-Log der Live-k-Spec.
- Ist *konkav bestätigt* und k_o im 5-J.-Lauf höchstens 0,14: Vorschlag, den Vorsprung stückweise statt linear zu schrumpfen (Entwurf mit Wirkung auf das Depot, vorher Probelauf mit `rebalance` alt/neu im selben Prozess).
- Fällt k mit dem Horizont (k(1) > k(5), Intervalle ohne Überlapp): Vorschlag, das Verhältnis Labor-Horizont (5 J.) zu Depot-Horizont (10 J.) zu klären, nicht k zu verändern.
- a nur berichten; Verwendung (z. B. `achse_vorsprung`) nur auf Nutzerwunsch.

### Abweichungs-Log (Fortsetzung)

- 23.12.2026, nach dem A2-Lauf (Zusatz, nicht vorab festgelegt, offen gekennzeichnet): Robustheit der Knick-Regression gegen die Behandlung von Abgängen (22 % der Fälle, im untersten Vorsprungs-Quartil 29 %).
  Varianten: Abgangswert „günstig“ statt „vorsichtig“ (Spec-Varianten in `labor_auswertung.VARIANTEN`) und Fälle ohne Abgänge, 500 Ziehungen. Ergebnis in Abschnitt 12; keine Entscheidungsregel hängt daran.

## 12. Ergebnis Stufe A2 (23.12.2026)

Bericht: `<SOTP_DATA>/labor_schnitte2_2026-12-23.md`.

| Frage | Befund |
|---|---|
| 1 Konkav? | Ja, in Gesamt, Lern- und Prüfjahren: k_u ≈ 1,08 (0,82–1,36), k_o ≈ 0,01 (−0,13–0,12), Differenz +1,07 (0,75–1,42) |
| 2 Horizont | k fällt von 0,61 (1 J.) über 0,53, 0,33, 0,18 auf 0,14 (5 J.) auf identischen Fällen; 1 J. und 5 J. ohne Überlapp der Intervalle |
| 3 Achsenabschnitt a | −6,6 % (3 J.) und −8,3 % (5 J.) gesamt; Großwerte −4,0 % und −5,7 %, alle Intervalle ohne 0 |

Robustheit (Zusatz, 5 J.):

| Variante | k_u | k_o |
|---|---|---|
| Abgänge „vorsichtig“ (Standard) | 1,08 (0,85–1,36) | 0,01 (−0,12–0,11) |
| Abgänge „günstig“ | 0,75 (0,43–1,01) | 0,005 (−0,07–0,10) |
| ohne Abgänge (5.219 Fälle) | 0,35 (−0,06–0,75) | 0,17 (0,07–0,36) |

Lesart: Die Konkavität kommt überwiegend aus der negativen Seite und der Behandlung von Abgängen (Insolvenz = Totalverlust). Ohne Abgänge bleibt k_u unter 1 und k_o steigt auf 0,17, ohne Konkavität.
Ohne Abgänge fehlen aber die Verlierer (Überlebensverzerrung in die Gegenrichtung); der wahre Wert liegt dazwischen. Für die Positiv-Seite, in der Handbewertungen meist liegen, gilt k_o ≈ 0 bis 0,17; 0,14 liegt am oberen Ende.
Folgerung nach den Regeln aus Abschnitt 11: k ändert sich nicht. Die Regel „konkav bestätigt und k_o ≤ 0,14“ ist **formal erfüllt** (k_o 0,01) und löst den Vorschlag
einer stückweisen Schrumpfung aus. Der Vorschlag steht unter Vorbehalt, weil die Konkavität an der Abgangsbehandlung hängt (ohne Abgänge keine Konkavität, k_o 0,17). Er ist nur mit
Probelauf (`rebalance` alt/neu im selben Prozess) und Nutzerentscheid umzusetzen. Horizontbefund: Differenz 5 J. (Labor) zu 10 J. (Depot) klären, k nicht verändern.

## 13. Probelauf stückweise Schrumpfung (23.12.2026, vor dem ersten Lauf)

Code: `Params.k_unten`, `Params.knick`, Funktion `geschrumpft` in `application/portfolio_service.py` (Standard aus, Wirkung nur im Probelauf). Skript `scripts/probe_knick.py` rechnet alle Varianten
**im selben Prozess mit denselben Kursen und derselben Simulation** (`rebalance` je Variante, κ 0,01, übrige Regler wie `depot_run`). Ausgabe nur auf die Konsole und ins Job-Verzeichnis (Depotwerte).

| Variante | k_unten | k_oben | Quelle |
|---|---|---|---|
| V0 linear (heute) | – | Labor-k aus `labor_parameter()` | Status quo |
| V1 stückweise Standard | 1,076 | 0,010 | A2, Gesamtlauf, Abgänge „vorsichtig“ |
| V2 stückweise ohne Abgänge | 0,350 | 0,168 | A2 Zusatz, Obergrenze für die Positiv-Seite |

Knick bei −0,0048 (Median des Labor-Vorsprungs). Beide Segmente gelten ohne Achsenabschnitt (wie das heutige Depot, `achse_vorsprung` 0).
Berichtet werden Ziel-Gewichte, Vorsprung p. a., Orders, Titel > 0,5 %, 10-J.-P5/P50 und Umschlag je Variante. Kein Ergebnis ändert Parameter im Depot. `kurs_trigger` bleibt linear (nicht Teil des Probelaufs).

## 14. Ergebnis Probelauf (23.12.2026, Zahlen nur qualitativ, Depotwerte stehen nicht im Repo)

Gleicher Prozess, gleiche Kurse, gleiche Simulation, κ 0,01, 30 Orders in allen Varianten.
- Die Ziel-Gewichte der Titel mit positivem Vorsprung ändern sich kaum, obwohl ihr Vorsprung in V1 auf etwa ein Zehntel fällt (k_oben 0,01 statt 0,14). Der Optimierer reagiert auf die Rangfolge und
  das Verhältnis Vorsprung zu Restrisiko, nicht auf die absolute Höhe. Die Stückelung ändert sich im Wesentlichen bei Titeln um den Knick: Sanofi und VINCI fallen in V1 unter den Knick (Vorsprung leicht negativ) und von
  etwa 4 % bzw. 3 % auf etwa 0,6 %, DHL, Vodafone, Brenntag, Fresenius SE steigen um 1 bis 2 Punkte. Titel > 0,5 %: 39 (V0), 42 (V1), 40 (V2).
- Der Umschlag ist in allen drei Varianten praktisch gleich.
- Die internen 10-J.-Vermögenswerte P5/P50 fallen in V1 um 3 bis 4 % gegenüber V0 und steigen in V2 um 2 %. Sie sind keine Prognosegüte, nur die Folge der niedrigeren bzw. höheren geglaubten Rendite.
- Folgerung: Die stückweise Schrumpfung würde das Depot nicht umbauen, sondern vor allem Titel mit kleinem oder leicht negativem Vorsprung härter behandeln. Der Nutzen hängt an der negativen Seite
  (k_unten 0,35 bis 1,08, je nach Abgangsbehandlung), also genau an der unsichersten Messung. Keine Umsetzung im Standardlauf. Entscheidung beim Nutzer.

## 15. Prüfung der Labor-Messung: Dividenden, fehlende Werte, Abgänge (23.12.2026, nach A2, ungeplant)

Anlass: Frage, ob das Labor Dividenden berücksichtigt. Messungen am bestehenden Datenstand (5-J.-Horizont, 6.689 Fälle), Skripte nur im Job-Verzeichnis, kein Code geändert, keine Entscheidungsregel berührt. Zahlen sind Befunde, keine Parameteränderung.

**Ausschüttungen.** Die Aktionärsrendite im Labor enthält Dividenden und Rückkäufe minus Kapitalerhöhungen (`labor.ergebnisse`), Vergleich mit S&P 500 TR. Näherungen:
- Keine Wiederanlage der Ausschüttungen. Gemessen an überlebenden Fällen: Median-Effekt +0,07 Punkte p. a. (P10/P90 −2,7/+2,2). Vernachlässigbar.
- Kalenderjahre der Ausschüttung gegen Stichtag 30.06.: nicht gemessen.
- Public Float statt Marktkapitalisierung, Insider- und Indexeffekte nicht bereinigt: nicht gemessen.

**Fehlende Werte** (`fillna(0)` im Panel): Dividenden fehlen in 38 % der Fall-Jahre (alle Jahre fehlend bei 38,5 % der Fälle, bei Großwerten 22 %), Rückkäufe 26 %, Emissionen 72 %. In 9,9 % der Fälle fehlen alle drei Felder, davon 75 % Abgänge. Anteil über die Stichtagsjahre konstant (37–40 %), nach Vorsprungs-Quartil 6–15 %. Nichtzahler und Datenlücke sind aus den SEC-Daten nicht zu trennen; Stichprobe gegen eine zweite Quelle offen.
Wirkung auf k und a (Auswahl nach Ergebnis, kein korrigierter Schätzwert): ohne Fälle mit allen drei Feldern fehlend k 0,188 / a −7,1 %; nur Fälle mit Dividendenwert k 0,179 / a −6,3 %; zusätzlich ohne Abgänge k 0,228 / a −5,0 %; nur Abgänge k −0,023 / a −15,2 %.

**Abgänge** (1.470 Fälle, 22 %: Übernahme 927, unbekannt 352, Insolvenz 191; gleichmäßig über Jahr 0 bis 4 verteilt):
- Fehler 1: 307 Übernahmen/Unbekannte mit Ende im Jahr 0 haben keinen späteren Float und zählen mit 0 % Rendite über 5 Jahre (≈ 0 % p. a. gegen etwa 10 % Index). Insolvenzen sind nicht betroffen.
- Fehler 2: Bei Abgang in Jahr 1–4 wird die Rendite bis zum Abgang auf 5 Jahre verteilt, der Erlös nicht angelegt.
- Übernahmeaufschlag fehlt im letzten Float (Variante „günstig“ 1,3 ist geschätzt).

| Variante (alle Fälle, 5 J.) | a | k |
|---|---|---|
| vorsichtig (Standard) | −8,3 % | 0,136 |
| unbekannt = 1,0 | −8,0 % | 0,133 |
| unbekannt = 0 | −8,5 % | 0,131 |
| günstig (Übernahme 1,3, unbekannt 1,0) | −6,6 % | 0,088 |
| vorsichtig, Erlös bis Jahr 5 im Index angelegt | −5,7 % | 0,112 |
| günstig, Erlös im Index angelegt | −4,2 % | 0,144 |

**Folgerungen.**
- k bleibt unverändert; über alle Varianten 0,09–0,14 (Gesamtintervall A: 0,03–0,23).
- Der Achsenabschnitt ist abgangsabhängig: etwa die Hälfte der −8,3 % kommt aus der Abgangsbehandlung, belastbar sind −4 bis −6 %. Das Depot nutzt ihn nicht (`achse_vorsprung` 0), keine Wirkung.
- Die Konkavität aus Abschnitt 12 hängt an derselben Behandlung (ohne Abgänge keine Konkavität) und steht unter diesem Vorbehalt; Abschnitt 14 (Probelauf) bleibt Entscheidungshilfe, nicht Empfehlung.

**Offene Punkte (kein Code geändert, Entscheidung beim Nutzer):**
1. Erlös bei Abgang bis Ende des Horizonts im Index anlegen statt auf 5 Jahre verteilen. Betrifft `labor_auswertung.faelle_mit_ergebnis` und die Live-k-Pipeline; Änderung nur über das Abweichungs-Log der Live-k-Spec, datiert und vor dem Blick auf Ergebnisse. Hier gemessen: k 0,136 → 0,112 (vorsichtig), a −8,3 → −5,7 %.
2. Stichprobe Dividenden (30–50 Fälle) gegen yfinance, um Nichtzahler von Lücken zu trennen.
3. Gründe der Abgänge „unbekannt“ (352) genauer klassifizieren (Going private, Fusion ohne Item 2.01, Delisting).

## 16. Arbeitsplan „k klarkriegen“ (23.12.2026, Nutzerentscheid, vor jedem weiteren Lauf)

Nutzerentscheid: k hat jetzt Vorrang vor weiteren Bewertungen. Entweder das Labor wird als Messinstrument sauber, oder k kommt nur noch aus den eigenen Daten. Zwei Spuren, die parallel laufen. k selbst ändert sich weiterhin nur über das Abweichungs-Log der Live-k-Spec.

**Ehrlicher Ausgangsstand.** Labor: 6.689 Fälle, k 0,136 (Intervall 0,03–0,23), über Abgangsvarianten 0,09–0,14, bekannte Messfehler (Abschnitt 15), Bewertung stark vereinfacht (Abschnitt 1). Eigene Daten: 341 Bewertungen, 185 Firmen, 95 % seit November 2026; `realisierungen.csv` 17 Zeilen; Live-k Rendite-Kanal n 104 bei mittlerem Horizont 0,03 Jahren, Prognose-Kanal n 13 und gesperrt. Eigene Daten tragen k heute nicht, sie tragen erst in Quartalen (Prognose) bzw. Jahren (Rendite). Das ist kein Argument gegen sie, nur gegen Erwartung schneller Antworten.

### Spur 1: Labor sauber machen (Zeitbox: bis Ende Januar 2027)

| Schritt | Inhalt | Ergebnis |
|---|---|---|
| L1 | Messfehler aus Abschnitt 15 beheben: Erlös bei Abgang bis Horizontende im Index anlegen; Abgänge im Jahr 0 nicht als 0 % zählen. Als neue Messvariante neben der alten, Standard bleibt bis zum Entscheid | k und a gepaart alt/neu auf denselben Fällen |
| L2 | Stichprobe Dividenden und Rückkäufe (50 Fälle, davon 25 Großwerte) gegen eine zweite Quelle; fehlende Werte als Nichtzahler oder Lücke klassifizieren; Lücken nachladen oder Fall markieren statt 0 | Quote echter Lücken |
| L3 | Abgang „unbekannt“ (352) klassifizieren (Going private, Fusion, Delisting) | Behandlung je Grund statt Pauschalfaktor 0,7 |
| L4 | Stufe B wie Abschnitt 4: `light_config_v2` mit Damodaran-Betas (Prüfpunkt (a) erfüllt: Archiv betaGlobal14–21.xls abrufbar), LTM-Endmarge, cpr/RONIC, erweiterte Brücke | k_v2 gegen k_alt gepaart |
| L5 | Stufe-A-Schnitte (Größe, Zeit, Sektor, Vorsprungsbereich) auf der bereinigten v2-Messung | k je Schnitt |

**Das Labor gilt als k-Quelle, wenn alle drei zutreffen** (vorab festgelegt):
1. k_v2 ist über die Abgangsvarianten stabil: Spanne höchstens 0,05.
2. Das 90-%-Intervall von k_v2 ist höchstens 0,15 breit, und Lernjahre (2014–2017) und Prüfjahre (2018–2020) weichen höchstens 0,05 voneinander ab.
3. Die Dividendenprüfung L2 findet bei Zahlern höchstens 5 % echte Lücken (sonst nachgeladen und neu gerechnet).

Trifft eine nicht zu, gilt Spur 2 allein: Das Labor bleibt nur Prior für die ersten Quartale, ohne Anspruch auf eine eigene k-Aussage. Entscheid dazu beim Nutzer, mit den Zahlen.

Hinweis zur Unabhängigkeit: Die Wiederanlage-Variante (k 0,112) wurde schon gesehen, bevor sie vorab festgelegt war. Sie zählt deshalb nicht als Beleg für eine Änderung von k, nur die gemeinsame Auswertung L1 bis L5 nach diesen Kriterien.

### Spur 2: Eigene Daten kleinteilig ausbauen (läuft sofort an)

Ziel: Für jede eigene Bewertung später sagen können, welcher Teil des Vorsprungs eintraf und warum. Zerlegung des Vorsprungs in vier Teile, die je einzeln messbar sind:
1. **Umsatz Jahr 1** (Ist gegen Annahme je Segment, pro Quartal), automatisiert aus SEC-Quartalen bei US-Firmen.
2. **Marge Jahr 1**, ebenso.
3. **Annahmen Brücke und WACC** (Nettoschulden, Aktienzahl): Ist gegen Annahme beim nächsten Quartal.
4. **Kursbewegung gegen P50** (Live-k Rendite-Kanal), pro Bewertung seit dem Bewertungstag, nicht erst nach Jahren.

Schritte:
- S1: Realisierungen je Quartal automatisch erzeugen (nicht von Hand): Ist-Umsatz und -Marge je Segment gegen `s*_rg` und `s*_em` der jüngsten Bewertung, in `realisierungen.csv` mit Prüfstatus. Start mit den 25 am längsten bewerteten US-Firmen.
- S2: Je Bewertung eine feste Zeile in der Historie: P50, Kurs, IRR, Vorsprung roh und geschrumpft, Datum (existiert teilweise in `annahmen_register.csv` und Journal).
- S3: Auswertung Prognose-Kanal ab n ≥ 60 Segmentquartalen (heute 13), Rendite-Kanal ab mittlerem Horizont ≥ 0,5 Jahre (heute 0,03). Die Sperre `PROGNOSE_KANAL_FREIGEGEBEN` bleibt, bis das Abweichungs-Log eine Freigabe datiert vorab festlegt.
- S4: Monatsstand Live-k bleibt unverändert (Bericht, kein Eingriff).

### Reihenfolge

1. Diese Spec (heute).
2. L1 und S1 zuerst (beide klein und unabhängig).
3. L2/L3 parallel, dann L4 (Hintergrundlauf), dann L5.
4. Entscheid zu Abschnitt 16 nach L5 oder spätestens Ende Januar 2027.

## 17. Erweiterung des Arbeitsplans: Übertragbarkeit statt Messfehler (23.12.2026, Nutzerentscheid „größer denken“)

Befund vor dem Plan (keine Entscheidungsregel berührt): Statistisch ist k im Labor stabil. 5 J.: k je einzelnes Stichtagsjahr −0,01 bis +0,27, Leave-one-Stichtag-out 0,115–0,143, je Stichtag zentriert 0,137, Block-Bootstrap über Stichtage 0,09–0,16. Das Problem ist nicht die Genauigkeit, sondern die Übertragbarkeit auf das Depot.

**Drei Übertragungslücken:** (1) Methode: ein Segment, fester WACC gegen Handregeln. (2) Universum und Zeit: US 2014–2020 gegen europalastiges Depot 2026. (3) Horizont: Labor 5 Jahre, Depot 10 Jahre.

**Horizontbefund (Hypothese H-Plateau, vorab ausformuliert, bevor sie am erweiterten Datensatz geprüft wird).** Auf identischen Fällen: k = 0,61 / 0,53 / 0,33 / 0,18 / 0,14 für 1–5 Jahre, also k × Horizont = 0,61 / 1,06 / 0,98 / 0,73 / 0,68. Der Vorsprung wird möglicherweise einmalig über ein bis zwei Jahre nachbewertet und nicht jährlich kassiert. Gilt das, wäre k bei 10 Jahren etwa 0,07–0,10, nicht 0,14. Die Intervalle sind breit (k(5) 0,03–0,23, also k × 5 = 0,17–1,17): nicht gesichert.

**Korrektur zu früheren Annahmen im Plan:**
- Stichtage vor 2014 sind **nicht** machbar: Die Basisraten (H_BASIS = 3, Panel bis t−1, ab 2009) tragen 2013 nur einen Startjahrgang, 2012 keinen. Das Panel beginnt 2009.
- Stichtag 2021 hat für 5 Jahre noch keinen Float 2026 (nur 409 Firmen, Rest meldet ab Frühjahr 2027). Fehlender Float würde als Abgang gezählt. Deshalb gilt für jeden Fall die Regel **t + h ≤ 2025** (letztes vollständiges Float-Jahr 2025: 5.261 Firmen).
- Machbar: Stichtage 2021 (h ≤ 4), 2022 (h ≤ 3), 2023 (h ≤ 2), 2024 (h ≤ 1). Neue Bewertungen liegen in `labor_bewertungen_ext.parquet`, damit `labor_bewertungen.parquet`, Live-k und `labor_monat` unberührt bleiben (`labor_run.py --datei`).

**Neue Reihenfolge:**
1. **D (Datenausweitung):** Stichtage 2021–2024 bewerten (3 min je Stichtag), Ergebnisse mit der Regel t + h ≤ 2025, k je Horizont h = 1–4 auf allen Stichtagen, die den Horizont tragen.
2. **H (Horizont):** Prüfung H-Plateau am erweiterten Datensatz (k × h gegen h, je Horizont mit Intervall). Ergebnis ist die Grundlage für einen möglichen Vorschlag k(h) im Depot; Änderung nur über das Abweichungs-Log.
3. **L1–L5 wie Abschnitt 16**, danach **Methodenprüfung** (Labor v2 gegen Labor v1 gepaart).
4. **E (Entscheidungstest):** Depot-Optimierer über die Labor-Stichtage mit k ∈ {0,05, 0,14, 0,30, 0,60}, tatsächliche Portfolio-Überrendite gegen Index. Schwach in der Statistik (7–11 Stichtage), zeigt aber die Wirkung auf das Ergebnis.
5. **S (Spur 2 wie Abschnitt 16, ausgeweitet):** Realisierungen für alle US-Firmen automatisch aus SEC-Quartalen; Europa bleibt Handarbeit in `fakten.csv` (XBRL-Automatik erst ab etwa 2021).

**Zusätzliche Kriterien zu Abschnitt 16 (vorab):**
- k(h) muss auf dem erweiterten Datensatz dasselbe Muster zeigen (k fällt mit h, k × h flach ab h = 2), sonst gilt H-Plateau als nicht bestätigt und k bleibt für 10 Jahre bei 0,14 ohne Horizontkorrektur.
- Die Methodenprüfung (Labor v2) darf k um höchstens 0,05 gegenüber v1 verschieben; sonst gilt v1 nicht als Maß für die Handbewertung.

## 18. Ergebnis Stufe D/H: erweiterte Stichtage und Horizont (23.12.2026)

Daten: Stichtage 2021–2024 neu bewertet (4.112 Fälle, `labor_bewertungen_ext.parquet`, Hauptdatei und Live-k unberührt), Regel t + h ≤ 2025. Skript `scripts/labor_horizont.py`, Bericht `<SOTP_DATA>/labor_horizont_2026-12-23.md`, 1.000 Ziehungen nach Firma, Vorsprung 1.–99. Perzentil.

| Horizont | k, alle Stichtage (Fälle) | k × h | k, gemeinsame Fälle 2014–2020 | k × h |
|---|---|---|---|---|
| 1 J. | 0,43 (10.912) | 0,43 | 0,57 | 0,57 |
| 2 J. | 0,33 (9.880) | 0,66 | 0,48 | 0,96 |
| 3 J. | 0,26 (8.825) | 0,78 | 0,30 | 0,90 |
| 4 J. | 0,19 (7.786) | 0,77 | 0,18 | 0,72 |
| 5 J. | 0,13 (6.800) | 0,67 | 0,13 | 0,67 |

Intervalle von k × h ab h = 2 überlappen vollständig (z. B. 5 J.: 0,31–1,12 bzw. 0,32–1,03).

**Prüfung der vorab festgelegten Kriterien (Abschnitt 17):** k fällt mit h (erfüllt, streng monoton in beiden Stichproben). k × h ist ab h = 2 flach: in der Stichprobe „alle Stichtage“ ja (0,66/0,78/0,77/0,67), in den gemeinsamen Fällen nur grob (0,96 → 0,67, leicht fallend). H-Plateau ist damit **teilweise bestätigt, nicht gesichert**. Gegen eine konstante jährliche Realisierung (k × h wüchse mit h) spricht, dass k × h von 3 auf 5 Jahre nicht steigt.
Zusatzbeobachtung: Die Stichtage 2021–2024 haben bei kurzen Horizonten niedrigere k als 2014–2020 (h = 1: 0,57 → 0,43 über alle Stichtage), der Befund trägt also nicht nur auf der alten Stichprobe.

**Folgerung für das Depot (Hypothese, keine Änderung):** Das Depot rechnet mit 10 Jahren Horizont und k = 0,14, das entspricht k × h = 1,4. Gemessen sind bis 5 Jahre 0,67–0,78. Gilt das Plateau weiter, wäre k bei 10 Jahren etwa 0,07–0,08. Über 5 Jahre hinaus ist nichts messbar; der Schritt bleibt Extrapolation.

**Nächster Schritt (offen, Nutzerentscheid):** Vorschlag für einen datierten Eintrag im Abweichungs-Log der Live-k-Spec, vor dem Blick auf Depotergebnisse: Probelauf `rebalance` alt/neu im selben Prozess mit k_depot = k5 × 5 / h_depot (h_depot = 10), wie in Abschnitt 13. Danach L1–L5 und die Methodenprüfung aus Abschnitt 16.

## 19. Probelauf Horizont-Skalierung (23.12.2026; Regeln vorab im Abweichungs-Log der Live-k-Spec)

`scripts/probe_knick.py --satz horizont`: `rebalance` im selben Prozess mit denselben Kursen und derselben Simulation (20.000 Läufe, κ 0,01). Varianten: V0 linear mit `labor_parameter()` (k = 0,1417), H1 k = 0,5 × V0 (≈ 0,071), H2 k = 0,031, H3 k = 0,112. Ohne Mindestorder, Gebühr und Band von `depot_run`; Absolutwerte (z. B. Zielgewichte einzelner Titel) weichen deshalb von `depot_run` ab, verglichen wird nur untereinander. Depotwerte stehen nicht im Repo.

| Kennzahl | V0 | H1 (k halbiert) | H2 (k 0,031) | H3 (k 0,112) |
|---|---|---|---|---|
| Titel > 0,5 % | 39 | 39 | 39 | 39 |
| Orders | 29 | 28 | 28 | 29 |
| Umschlag | Basis | −0,5 % | +0,3 % | 0,0 % |
| 10-J.-P50 des Depots (intern) | Basis | −2,0 % | −3,1 % | −0,8 % |
| 10-J.-P5 des Depots (intern) | Basis | −2,3 % | −4,2 % | −0,5 % |

- Die Gewichte der Titel mit positivem Vorsprung ändern sich nur im Zehntel-Punkt-Bereich (Adobe, Intuit, Porsche, BP, AB InBev): Der Optimierer arbeitet mit Rangfolge und Verhältnis Vorsprung zu Restrisiko, nicht mit der absoluten Höhe, wie schon beim Knick-Probelauf (Abschnitt 14).
- Größte Umschichtung bei H1: VINCI −2,4 Punkte (Vorsprung rutscht unter null), alle anderen höchstens 0,3 Punkte. Bei H2 fällt zusätzlich Sanofi unter die Grenze (4,2 → 0,6 %).
- Die Depotvermögen-Werte sinken um 1–4 %, weil weniger Vorsprung geglaubt wird; sie sind keine Prognose.

**Folgerung:** Die Frage k(10 J.) ≈ 0,07 statt 0,14 ist für das Depot praktisch folgenlos: gleiche Titelzahl, gleicher Umschlag, höchstens ein Titel wechselt die Seite. Die Horizontfrage verdient deshalb keine Eile im Depot. Sie ist wichtig für die Aussage, was der Vorsprung wert ist (Rendite-Erwartung, Berichte), nicht für die Gewichte. Kein Eintrag zur Änderung von `k_vorsprung`; Entscheidung beim Nutzer.

## 20. Festlegungen für L1–L5 (23.12.2026, vor dem ersten v2-Ergebnis)

Umsetzung von Abschnitt 4, 16 und 17. Alles Folgende steht vor dem ersten Lauf fest; Abweichungen kommen datiert ins Abweichungs-Log. `labor_bewertungen.parquet`,
`labor_faelle.parquet`, `labor_parameter.json` und `live_k.json` werden nicht verändert. `k_vorsprung` ändert sich durch keinen dieser Schritte.

**Zwei Befunde vor dem Bau:**
- Der WACC wirkt im Labor nur über RONIC = 2 × WACC. Die Rendite zum Kurs (`domain/irr.py`) löst nach dem Diskontsatz auf, der WACC kommt darin nicht vor.
  Deshalb β je Labor-Sektor (Mittel passender Damodaran-Branchen) statt Zuordnung aller 321 SIC-Codes. Gegenprobe: Variante mit RONIC fest 16 %.
- Damodarans Archivdatei `betaGlobal{JJ}.xls` hat den Datenstand Januar JJ+1 (Zelle „Date updated“). Für Stichtag 30.06.t gilt Datei t−1; Datei t wäre Vorausschau.

**L1 Messung (Variante „anlage“):** Bei Abgang mit letztem Float im Jahr e zählt (Float_e × Faktor + Ausschüttungen t…e−1), ab 30.06.e bis 30.06.t+h im S&P 500 TR
angelegt. Für e = t beginnt die Anlage am Stichtag. Fälle ohne Abgang unverändert.

**L2 Ausschüttungen:** Dividenden und Rückkäufe mit zusätzlichen XBRL-Tags (nur wo der bisherige Tag fehlt; Dividenden: weitere Zahlungs-Tags, zuletzt beschlossene Dividenden).
Stichprobe 50 überlebende Fälle mit Ticker (25 mit Float ≥ 10 Mrd. $, 25 darunter, Zufall mit festem Startwert) gegen Yahoo-Dividenden, Kalenderjahre t…t+4.
Echte Lücke = Yahoo zeigt Dividende, SEC-Wert fehlt oder ist 0. Quote = Lücken / Zahler-Jahre, vor und nach den Zusatz-Tags; Kriterium 3 gilt für „nachher“.
Rückkäufe sind so nicht prüfbar (Yahoo hat keine Historie bis 2014) und bleiben ungeprüft. Verschwundene Firmen fehlen in der Stichprobe.

**L3 Abgang „unbekannt“:** Klassen aus den Einreichungen der letzten 24 Monate, erste zutreffende gilt:
1. `meldet_weiter`: letztes 10-K/10-Q mehr als 18 Monate nach dem 30.06. des letzten Floats, also Float-Lücke statt Abgang. Faktor 1,0.
2. `uebernahme_form`: SC 13E3, DEFM14A, PREM14A, DEFM14C, SC TO-T, SC 14D9, S-4 oder 425. Faktor wie Übernahme.
3. `delisting`: 25, 25-NSE, 15-12B/G, 15-15D oder 8-K Item 3.01. Faktor wie unbekannt.
4. Rest `unbekannt`.

**L4 `light_config_v2`:**
| Baustein | Festlegung |
|---|---|
| Endmarge | PERT um LTM-Marge m₀; Abstände nach unten/oben wie bisher (P5 und P95 der Basisrate gegen ihren Median) |
| c | Σ(Capex + Zukäufe − D&A) / ΔUmsatz über GJ t−3…t−1, auf [0; 3] begrenzt, PERT ±25 %. ΔUmsatz ≤ 2 % des Umsatzes oder Daten fehlen: Sektormedian der übrigen Fälle desselben Stichtags, mit Flag |
| RONIC, d | 2 × WACC; d = 0 |
| WACC | rf am Stichtag, β je Sektor, ERP t−1, D/V aus Nettoschulden (≥ 0) und Float, Hamada/Blume wie `wacc`. Spread nach EBIT/Zinsaufwand: ≥ 8,5: 0,8; ≥ 4,25: 1,2; ≥ 2,5: 2,0; ≥ 1,5: 4,0; darunter 7,0; ohne Zinsangabe 1,5 (vereinfachte Tabelle, Annahme) |
| Brücke | Minderheiten zum Buchwert; Pensionsdefizit × (1 − Steuer), zählt auch in D/E; fehlend = 0 mit Flag |
| Wachstum, Steuer | wie v1 |

Zuordnung der Bausteine: neben „voll“ laufen „nur Marge“, „nur Reinvestition“, „nur Brücke“ und „voll mit RONIC 16 %“. Alle werden berichtet.

**L5 Auswertung:** Horizont 5 Jahre, gleiche Fälle in v1 und v2 (Rand-Anteil ≤ 5 % in beiden), Vorsprung je Version auf ihr 1.–99. Perzentil begrenzt,
Median-Regression, Bootstrap nach Firma, 2.000 Ziehungen, gepaart. Hauptmessung = L1 + L2 + L3 mit Faktoren „vorsichtig“; die alte Messung steht daneben.
Abgangsvarianten: vorsichtig (Übernahme 1,0; unbekannt 0,7), günstig (1,3; 1,0), unbekannt 0, unbekannt 1,0. Insolvenz immer 0. Dazu die Stufe-A-Schnitte
(Größe, Zeit, Sektor; Vorsprung nur als Mediane je Quartil) und k je Horizont 1–5 auf Stichtagen 2014–2020.

**Kriterien** (unverändert aus 16 und 17): 1. Spanne über die vier Varianten ≤ 0,05. 2. 90-%-Intervall höchstens 0,15 breit und Lern-/Prüfjahre höchstens 0,05
auseinander. 3. Dividendenlücken ≤ 5 %. 4. |k_v2 − k_v1| ≤ 0,05.
Erwartung vorab: Kriterium 2 ist das schwerste. v1 hat auf fast denselben Fällen eine Breite von 0,20, und v2 bringt keine neuen Firmen.

## 21. Ergebnis L1–L5 (23.12.2026)

6.650 gleiche Fälle, 1.526 Firmen, 5 Jahre, 2.000 Ziehungen nach Firma. Bericht `<SOTP_DATA>/labor_v2_2026-12-23.md`, Fälle `labor_v2_faelle.parquet`.
Kontrolle: v1 ohne Bausteine trifft die gespeicherten Bewertungen in allen 6.800 Fällen exakt.

| Kriterium (vorab) | Grenze | Wert | erfüllt |
|---|---|---|---|
| 1 Spanne über Abgangsvarianten | 0,05 | 0,046 | ja (knapp) |
| 2a Breite 90-%-Intervall | 0,15 | 0,154 (0,072 bis 0,225) | nein (knapp) |
| 2b Lern- gegen Prüfjahre | 0,05 | 0,070 (0,080 gegen 0,150) | nein |
| 3 Dividendenlücken bei Zahlern | 5 % | 1,2 % (vor den Zusatz-Tags 7,0 %) | ja |
| 4 k v2 gegen v1 | 0,05 | 0,014 (0,122 gegen 0,108) | ja |

**Entscheid nach Abschnitt 16: Kriterium 2 ist nicht erfüllt ⇒ Spur 2. Das Labor bleibt Prior ohne Anspruch auf eine eigene k-Aussage.** `k_vorsprung` bleibt unverändert.

- **Handregeln:** Kein Baustein verschiebt k erkennbar. Voll +0,014 [−0,022; +0,038], nur Marge +0,012, nur Reinvestition +0,001, nur Brücke +0,003.
  Eine Verzerrung durch die vereinfachte v1-Bewertung ist damit nicht belegt. Wachstum, Segmente und Einmaleffekte bildet auch v2 nicht nach.
- **Messung:** L1 bis L3 zusammen ändern k(v1) auf diesen Fällen von 0,125 auf 0,108 und k(v2) von 0,121 auf 0,122; das Intervall von v2 wird von 0,27 auf 0,15 schmaler.
- **Abgänge:** Von 349 „unbekannten“ Fällen sind 117 reine Float-Lücken, 84 Übernahmen, 32 Delistings, 116 bleiben offen. „Übernahme“ aus der alten Regel wurde nicht nachgeprüft.
- **Übernahmeprämie** ist die empfindlichste Annahme: mit Faktor 1,3 statt 1,0 steigt k(v2) auf 0,165.
- **Großwerte (≥ 10 Mrd. $):** k(v2) 0,038 [−0,273; +0,343], also keine Aussage. Gerade für Titel wie im Depot trägt das Labor am wenigsten.
- **Horizont 1–5 J.:** k(v2) 0,47 / 0,45 / 0,29 / 0,16 / 0,12, k × h 0,47 / 0,90 / 0,87 / 0,64 / 0,61. k fällt weiter mit h.
- **Quartile (v2):** Median-Überrendite −6,3 / −4,7 / −4,7 / −3,4 % p. a.: Rangfolge vorhanden, aber auch das beste Viertel liegt im Median unter dem Index.

**Einordnung:** 2a und 2b sind knapp bzw. innerhalb des Rauschens: Die Intervalle von Lern- und Prüfjahren überlappen weit (−0,016 bis 0,279 gegen 0,111 bis 0,309).
Gezeigt ist also nicht, dass k sich ändert, sondern dass die Daten es nicht genau genug bestimmen. Alle Punktwerte über alle Fälle liegen bei 0,10 bis 0,17, das heutige k passt dazu.

**Abweichungen und Hinweise:** (a) Gleiche Fälle heißt Rand-Anteil ≤ 5 % in allen sechs Varianten, nicht nur in v1 und voll. (b) In der Beta-Datei für 2014 heißen einige Branchen anders;
β dort aus weniger Branchen (Gesundheit nur Healthcare Products), wirkt nur über RONIC. (c) c ist in 39 % der Fälle der Sektormedian. (d) Vor dem Hauptlauf lief ein
Techniktest mit 80 Ziehungen; Startwert, Ziehungszahl und Regeln blieben danach unverändert. (e) `lad` gegen exakte lineare Optimierung geprüft: Punktwerte auf ≤ 0,002 gleich;
der Bootstrap mit 40 statt 100 Schritten streut je Ziehung bis 0,017, 2a kann deshalb um wenige Tausendstel falsch sein. Der Entscheid hängt daran nicht, weil 2b allein reicht.

**Nächster Schritt:** Spur 2, S1 (Realisierungen je Quartal automatisch aus SEC-Daten, `realisierungen.csv`).

## 22. Spur 2, S1: Realisierungen aus SEC-Daten (23.12.2026)

`scripts/realisierungen_sec.py` rechnet Umsatz und Marge je Quartal (Konzern) aus companyfacts, vergleicht mit der jüngsten Bewertung vor der Meldung und schreibt
`realisierungen_auto.csv` (Vorschläge, von der App nicht gelesen) und `realisierungen_definition.csv` (passt die SEC-Rechnung zur Bewertung?). `realisierungen.csv` bleibt unverändert.

**Ausgangslage:** 90 US- bzw. SEC-Firmen, älteste Bewertung November 2026. Seither sind 7 Firmen-Quartale gemeldet, 6 davon waren schon von Hand erfasst; neu ist nur Paychex.
Die Auswahl „25 am längsten bewertete Firmen“ entfällt deshalb, das Skript läuft über alle.

**Definitionsprüfung** (LTM zum Bilanzstichtag; Umsatz auf 2 %, Marge auf 1,5 Punkte gegen den Jahr-1-Median): 13 passen, 23 nur beim Umsatz, 8 nur bei der Marge, 15 bei beidem nicht,
31 ohne nutzbare Daten (IFRS-Melder, fehlende Tags oder Historie). Der Jahr-1-Median ist nur ein Ersatz für die LTM-Marge der Bewertung, die nirgends als Zahl gespeichert ist:
Eine Abweichung kann also auch eine bewusst andere Jahr-1-Marge sein.

**Gegenprobe an den Handwerten (Konzernmarge):** Micron 87,0 / 87,0, Marvell 30,3 / 30,3, NVIDIA 68,0 / 70,4, Salesforce 30,8 / 29,7, Oracle 53,5 / 56,0 (SEC / Hand).
Broadcom ist von Hand nur je Segment erfasst. NVIDIA hat trotz 2,4 Punkten Abweichung den Status „passt“: Der Status ist ein Filter, kein Beleg. Übernahme nach `realisierungen.csv` nur nach Prüfung.

**Grenzen:** keine Segmente (companyfacts kennt sie nicht; Weg wäre die XBRL-Instanz der Einreichung). Ein Quartal enthält Saison; die Notiz nennt den Abstand des Vorjahresquartals zur LTM-Marge.

**Offen (Nutzerentscheid):** LTM-Marge der Bewertung als Zahl in den Metadaten speichern. Dann ließe sich der Definitionsabstand abziehen, und die Marge wäre auch bei Firmen
mit eigener Definition automatisch vergleichbar.

## 23. Basismarge als Feld (23.12.2026, Nutzerentscheid zu Abschnitt 22)

`metadata.basis_marge` = gemessene Konzernmarge in der Definition der Analyse: `pct`, `quartale` (Zahl der belegten Quartale), `einmal_mio` (herausgerechnete Einmalposten),
`ende` (Bilanzstichtag), `quelle`. Gesetzt über `evaluate(…, basis_marge={…})`, das ohne passendes Feld warnt. Es gilt nur an seinem Bilanzstichtag, weil `update_config` alte Metadaten übernimmt.

Definitionsabstand = Basismarge − SEC-Marge desselben Zeitraums − Einmalposten / Umsatz. `realisierungen_sec.py` rechnet ihn in die Marge neuer Quartale ein, wenn er höchstens
5 Punkte beträgt (Grenze vor dem ersten Lauf festgelegt); darüber gilt er als ungeklärt ⇒ von Hand.

**Nachtrag** in den jüngsten Bewertungen der 23 Firmen, bei denen nur der Umsatz passte (nur dieses Feld, Rest geprüft unverändert; Skript und Sicherung `Documents/KALIBRIERUNG-2026-12/basis_marge/`):
18 passen jetzt, damit 31 statt 13 von 90. Bei Colgate, Coca-Cola, Meta und Sandisk ist der Abstand 0,0, die Einmalposten erklären dort den ganzen Unterschied.
Nicht: Broadcom (8,2, Aktienvergütung steht in `bridge_cc`), Johnson & Johnson (6,1), McDonald's (5,2), Pfizer (10,9), Kraft Heinz (30,4, Goodwill-Abschreibung nicht beziffert).
Nur neun Monate belegt: Bristol, DuPont, 3M, Pfizer; AbbVie nur Q3. Geschätzte Anteile: Colgate (Restrukturierung 250), Qualcomm (Einmalposten 632).

**Gegenprobe Oracle:** SEC 53,5 + Abstand 2,1 (aus der Folgebewertung) = 55,6 gegen 56,0 von Hand. Ein Fall, kein Beleg für die übrigen.

**Grenzen:** Der Abstand wird als konstant angenommen. Einmalposten im neuen Quartal selbst stecken weiter im SEC-Wert. Ältere Versionen haben das Feld nicht und liefern rohe Werte (gekennzeichnet).
