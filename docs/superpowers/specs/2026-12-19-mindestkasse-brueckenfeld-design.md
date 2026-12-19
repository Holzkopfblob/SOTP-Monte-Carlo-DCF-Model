# Mindestkasse als eigenes Brückenfeld (`bridge_mk`)

Stand 2026-12-19. Entscheid des Nutzers: Weg A (eigenes Brückenfeld), nicht B (Zahl in den Metadaten).

## 1. Anlass und Ziel

Viele Bewertungen schlagen auf die Nettoschulden eine Mindestkasse auf (`bridge_nd`), also Geld, das die Firma zum
Arbeiten braucht und nicht ausschütten kann. Für den **Wert** ist das richtig. `domain/irr.debt_like` liest aber
Median(Nettoschulden + Pensionen) als Fremdkapital zum Zins k_d und bildet daraus D/E für
r_E = r̄ + D/E·(r̄ − k_d). Gebundene Kasse ist kein Kredit. Sie aufzuschlagen, bläht den Hebel auf.

Befund vom 19.12. (nur gelesen): Stellantis mit D/E 3,13 und r_E 41,2 % hat 14 Mrd. Mindestliquidität in `bridge_nd`.
Ohne sie sind es D/E 1,22 und r_E 24,0 %. Der rohe Vorsprung sinkt überschlägig von +18,7 % auf ≈ +1,5 %.
32 Bewertungen haben eine Mindestkasse in `bridge_nd`.

**Ziel:** Der Wert (Eigenkapital je Aktie, alle Quantile) bleibt gleich. Der Hebel D/E ist ohne Mindestkasse und
damit auch alles, was davon abhängt: die EK-Rendite in `hold_returns`, der Zinsschock im Depot
(`−D/E·(1−t)·Δ`) und das Beta über D/(D+E) in `portfolio_service`.

Nebeneffekt: Die Labor-Fälle rechnen D/E aus SEC-Nettoschulden (Schulden − Kasse), ohne Mindestkasse. Danach sind
Depot und Labor (k = 0,136) in dieser Hinsicht gleich gerechnet.

## 2. Nicht-Ziele und Grenzen

- Keine Änderung an Wert, Brücke oder Verteilung einer bestehenden Bewertung. Die Migration muss Eigenkapital je
  Aktie (P5/P50/P95) pro Datei bitgleich erhalten.
- Keine neue Einschätzung der Mindestkassen-Höhen. Es werden die Werte übernommen, die heute im Quellentext stehen.
- Kein Eingriff in die Dateien mit offenen Änderungen der anderen Sitzung (`web/daten.py`, `web/static/*`,
  `web/templates/*`, `scripts/depot_run.py`, `tests/test_web*.py`). Was das Pult dort an Brückenposten zeigt, zieht
  nach, wenn diese Sitzung gemergt hat (Abschnitt 7).
- Labor-Daten und Labor-k werden nicht neu gerechnet (Mindestkasse dort 0).

## 3. Ansätze (entschieden)

| | A: eigenes Brückenfeld `bridge_mk` (**gewählt**) | B: `metadata.mindestkasse` |
|---|---|---|
| Wie | Mindestkasse als eigene Verteilung, die Brücke zieht sie ab, `debt_like` lässt sie weg | `bridge_nd` bleibt, `debt_like` zieht eine Zahl ab |
| Für | sauber getrennt, in der Brücke und im Wasserfall sichtbar, auch eine Spanne ist möglich | sehr klein |
| Gegen | Schema, Engine, Research-Prompt und 32 Dateien | Zahl und Quellentext können auseinanderlaufen |

## 4. Design

### 4.1 Modell und Schema
- `domain/models.CorporateBridgeConfig`: neues Feld `minimum_cash: float = 0.0` (Mio., ≥ 0) und
  `stochastic_minimum_cash: DistributionConfig | None = None`.
- `infrastructure/config_io`: Präfix `bridge_mk` in `_BRIDGE_FIELD_TO_PREFIX`, `_BRIDGE_STOCHASTIC_FIELD`, in
  `bridge_dists_from_state` bei den erweiterten Posten (aktiv nur mit `setup_ext_bridge`, Standard 0).
  Alte Dateien ohne `bridge_mk` laden unverändert mit 0.
- `scenario_service` erkennt das Präfix über `BRIDGE_PREFIXES` automatisch.

### 4.2 Engine und Rendite
- `monte_carlo_engine`: `mk` wie die übrigen erweiterten Posten ziehen und
  `equity = EV − Holding − (ND − outside_nd) − MK − MI − PN + NO + AS`. `bridge_samples["mindestkasse"]` dazu,
  Sensitivität „Bridge | Mindestkasse“, wenn stochastisch.
- `domain/irr`: Die Eigenkapital-Formel (Zeile ≈ 68) zieht `b["mindestkasse"]` ab (mit `.get(…, 0)`, für
  Ergebnisse ohne das Feld). `debt_like` bleibt **unverändert** (Nettoschulden + Pensionen) und lässt die
  Mindestkasse dadurch weg. Der Docstring nennt den Grund.
- `portfolio_service`: keine Änderung nötig. Zinsschock und Beta laufen über `d_e` aus `hold_returns`.
- `presentation/charts/allocation.py` und der Aufruf in `web/app.py` (sauber, nicht von der anderen Sitzung
  berührt): Balken „Mindestkasse“ im Wasserfall, wenn ≠ 0.
- `application/labor.py`: nichts, die Labor-Fälle haben kein `bridge_mk`, also 0.

### 4.3 Migration der 32 Bewertungen (einmalig)
- Skript `scripts/migration_mindestkasse.py`. Es enthält eine **von Hand geprüfte Tabelle** Firma → Mindestkasse in
  Mio. (der mittlere Wert, z. B. Stellantis 14.000, Volkswagen 20.000, Lufthansa 5.000, Mercedes und BMW die Mitte
  der Spanne 8–16 Mrd. = 12.000, Booking 3.000). Gelesen wird aus dem Quellentext `bridge_nd`, nicht automatisch
  geparst.
- Je Datei: `bridge_mk` = Fest (dieser Wert), alle Lageparameter von `bridge_nd` (fest bzw. lo/mo/hi bzw. die
  Parameter der jeweiligen Verteilung) um denselben Wert verschieben, `setup_ext_bridge` = True. Die Spanne der
  Mindestkasse bleibt damit in `bridge_nd`, und die Werte bleiben exakt gleich.
- Quellentexte: Der Mindestkassen-Teil wandert nach `quellen["bridge_mk"]`, `quellen["bridge_nd"]` bekommt den Zusatz
  „ohne Mindestkasse (→ bridge_mk, Migration 2026-12)“.
- **Abnahme je Datei:** vorher und nachher mit `research_kit.evaluate` (gleicher Seed) Eigenkapital je Aktie P5/P50/P95
  bitgleich. Weicht eine Datei ab, bricht das Skript für diese Datei ab und schreibt sie nicht. Typisches Risiko:
  `setup_ext_bridge` war aus, und auf `bridge_mi/pn/no/as` liegen Altwerte, die beim Einschalten wirksam würden.
- Geschrieben wird in den Vault-Dateien selbst (der Vault ist versioniert), danach ein Commit im Vault.
- Neue Bewertungen dürfen `bridge_mk` stochastisch führen (Spanne dort, `bridge_nd` dann ohne sie).

### 4.4 Research-Prompt und Prüfung
- `prompts/sotp_research_prompt.md`: neue Regel „Mindestkasse / Mindestliquidität gehört in `bridge_mk`, nicht in
  `bridge_nd`“ bei den Brückenregeln. Vorlagen (Zeile ≈ 309, 360) und Teil 7 um `bridge_mk` ergänzen.
- `scripts/daten_check.py`: WARNUNG, wenn `quellen["bridge_nd"]` „Mindestkasse“ oder „Mindestliquidität“ enthält
  und `bridge_mk` fehlt oder 0 ist.

### 4.5 Vergleichsbericht
- Nach der Migration ein Bericht je Depot-Titel: D/E, r_E und roher Vorsprung vorher und nachher, nach `|Δ r_E|`
  sortiert. Er liegt unter `~/Documents/KALIBRIERUNG-2026-12/mindestkasse/` (privat, nicht im öffentlichen Repo).
  Den Depotlauf startet der Nutzer selbst.

## 5. Tests (TDD)
- `config_io`: Ein Round-Trip mit `bridge_mk` behält es, eine alte Datei ohne `bridge_mk` ergibt 0.
- Engine: `bridge_mk` = X senkt das Eigenkapital um genau X (fest) und liefert `bridge_samples["mindestkasse"]`.
- Gleichwertigkeit: `bridge_nd` = N + X gegen `bridge_nd` = N, `bridge_mk` = X ergibt bitgleiches Eigenkapital.
- `irr.hold_returns`: Bei gleichem Wert ist D/E mit `bridge_mk` kleiner als bei aufgeschlagener Mindestkasse, und
  r_E fällt entsprechend.
- Migration: an einer synthetischen Datei (fest und PERT) bitgleich, sowie Abbruch bei aktivierbaren Altwerten.
- `daten_check`: Warnung bei Mindestkasse im Text ohne `bridge_mk`.

## 6. Was dem Bauenden bleibt
Die genaue Formulierung der Prompt-Regel und die Platzierung des Wasserfall-Balkens.

Entschieden bei der eigenen Prüfung (Calls des Planers, korrigierbar):
- **Verschieben je Verteilungstyp:** Bei Fest, Normal (Mittelwert), Dreieck, Gleich und PERT (alle Lage-/Grenzwerte)
  um den Wert verschieben. **Lognormal lässt sich nicht exakt verschieben.** Solche Dateien bricht das Skript ab und
  meldet sie, sie werden von Hand entschieden.
- **Bitgleichheit:** Ein festes `bridge_mk` zieht keine Zufallszahl (die Engine übergibt bei Fest keine Verteilung),
  deshalb bleibt die Zufallsfolge gleich. Die Abnahme prüft das trotzdem je Datei.
- **Mindestkassen-Wert in der Tabelle:** der mittlere Wert der Spanne im Quellentext. Bei „X/Y/Z“ der mittlere Wert
  Y, bei „A–B“ die Mitte, bei „≈ X“ X. Welcher Teil eine Mindestkasse ist und welcher etwas anderes (Restzahlungen,
  Hybride, Rückbau), legt die Tabelle je Firma von Hand fest.
- **Reihenfolge:** zuerst Code und Tests (Repo-Commit), danach die Migration (Vault-Commit), danach der Bericht.
  Die Migration startet erst nach Freigabe durch den Nutzer, weil sie 32 Vault-Dateien schreibt.

## 7. Nach der Pult-Sitzung
Zeigt `web/daten.py` oder ein Template Brückenposten einzeln, wird „Mindestkasse“ dort ergänzt, sobald die
offenen Änderungen der anderen Sitzung committet sind. Bis dahin taucht der Posten in dieser Anzeige nicht auf. Der
Wert stimmt trotzdem, weil er aus der Engine kommt.

## Abweichungs-Log
| Datum | Änderung | Grund |
|---|---|---|
| 2026-12-19 | Abnahme „gleich bis relativ 1e-9“ statt bitgleich | verschobene Grenzen und (a−(b−m))−m runden in der letzten Stelle anders; Zufallsfolge identisch |
| 2026-12-19 | Bei Spannen „A–B“ der Wert, der den Modus von bridge_nd erklärt (MBG/BMW 12.000, Porsche 3.000, Daimler Truck 4.100) | trifft die Annahme der Bewertung; ändert nur D/E |
| 2026-12-19 | Migration geschrieben (Nutzerfreigabe): 32/32 gleich, 0 Abbrüche. Kein Vault-Commit: `05_PRIVAT/` steht in der .gitignore des Vaults | Abschnitt 4.3 nahm einen versionierten Ordner an; Rückweg exakt (bridge_nd + bridge_mk) |
| 2026-12-19 | Vergleich: Stellantis r_E 41,4 → 24,0 %, Mercedes 16,6 → 10,8 %, BMW 17,3 → 12,2 %, VW 23,4 → 19,1 %, Lufthansa 16,3 → 13,5 %; übrige < 2 pp | Bericht in ~/Documents/KALIBRIERUNG-2026-12/mindestkasse/ |
| 2026-12-19 | R-24-Prüfung der Titel mit Nettokasse ohne Mindestkasse (nur gelesen): Tesla verstößt gegen R-24; Safran führt „Betriebsliquidität“ in bridge_nd (Wortlücke im Suchausdruck); Faustregel außerhalb Auto fehlt. Offene Punkte privat in ~/Documents/KALIBRIERUNG-2026-12/mindestkasse/stand_und_offene_punkte.md | Grundlage für die nächsten Konsistenzschritte |
