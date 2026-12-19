# Mindestkasse als Brückenfeld – Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Neues Brückenfeld `bridge_mk` (Mindestkasse), das den Wert mindert, aber nicht in den Hebel D/E eingeht. Die 32 betroffenen Bewertungen werden bitgleich migriert.

**Architecture:** Feld durch Modell → config_io → Engine → `bridge_samples["mindestkasse"]` → `irr.equity_at_rate`. `debt_like` bleibt unverändert und schließt die Mindestkasse dadurch aus. Die Migration ist ein einmaliges Skript mit einer von Hand geprüften Tabelle und einer Abnahme auf bitgleiche `price_per_share`.

**Tech Stack:** Python 3, numpy, pytest; `.venv\Scripts\python.exe -X utf8`.

**Spec:** `docs/superpowers/specs/2026-12-19-mindestkasse-brueckenfeld-design.md`

## Global Constraints

- Repo öffentlich: keine Stückzahlen, Beträge oder Depotwerte in Code, Doku oder Commits. Mindestkassen-Annahmen je Firma sind Bewertungsannahmen, keine Depotwerte, und dürfen in die Tabelle.
- Nicht anfassen oder stagen: `web/daten.py`, `web/static/*`, `web/templates/*`, `scripts/depot_run.py`, `tests/test_web*.py`, `docs/superpowers/specs/2026-12-19-pult-entscheidungsblatt-design.md`. Dateien einzeln stagen, nie `git add -A`, kein `git stash`.
- Präfix `bridge_mk`, Modellfeld `minimum_cash` / `stochastic_minimum_cash`, Sample-Schlüssel `"mindestkasse"`, Sensitivitäts-Name `"Bridge | Mindestkasse"`, Wasserfall-Beschriftung `"Mindestkasse"`.
- `bridge_mk` gehört zu den erweiterten Posten (aktiv nur mit `setup_ext_bridge`), Standard 0.
- Eine Bewertung ohne `bridge_mk` rechnet bitgleich wie vor der Änderung.
- Migration: `bridge_mk` = Fest (mittlerer Wert), `bridge_nd` um denselben Wert verschoben; Lognormal → abbrechen und melden; Abnahme = `price_per_share` bitgleich (`np.array_equal`), sonst Datei nicht schreiben.
- Die Migration schreibt erst nach ausdrücklicher Freigabe durch den Nutzer in den Vault (32 Dateien). Davor nur Trockenlauf.
- Pyright: nur neu entstandene Diagnosen beheben.
- Commits enden mit `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. Stochastisches `bridge_mk` darf die Zufallsfolge bestehender Posten nicht verschieben, also nach dem Tochter-Schulden-Block ziehen. Test in Task 1.
2. Eine Datei mit `setup_ext_bridge` aus und Altwerten auf `bridge_mi/pn/no/as`: Einschalten würde den Wert ändern, die Abnahme muss das fangen. Test in Task 3.
3. Ergebnisse ohne `"mindestkasse"` in `bridge_samples` (ältere Läufe, Labor) laufen in `irr` weiter. Test in Task 1.
4. PERT- bzw. Dreieck-Verschiebung muss alle Lage-/Grenzwerte treffen (lo/mo/hi), sonst ist das Ergebnis nicht bitgleich. Test in Task 3.
5. Szenario-Schritte (`shift`/`set_` in `research_kit`) mit Präfix `bridge_mk` werden als Verteilungsschlüssel erkannt (`scenario_service` über `BRIDGE_PREFIXES`). Test in Task 1.

---

### Task 1: Feld durch Modell, Schema, Engine und Rendite

**Files:**
- Modify: `domain/models.py` (`CorporateBridgeConfig` ≈ 205–225; Ergebnis-Basen ≈ 299)
- Modify: `infrastructure/config_io.py` (≈ 27–36, 540–567)
- Modify: `infrastructure/monte_carlo_engine.py` (`_compute_equity_bridge` ≈ 225–325, Ergebnis-Basen ≈ 97)
- Modify: `domain/irr.py` (`equity_at_rate` ≈ 68, Docstring von `debt_like`)
- Test: `tests/test_engine.py`, `tests/test_config_io.py`, `tests/test_irr.py`

**Interfaces:**
- Produces: `CorporateBridgeConfig.minimum_cash: float = 0.0`, `.stochastic_minimum_cash: DistributionConfig | None = None`; `BRIDGE_PREFIXES` enthält `"bridge_mk"`; `results.bridge_samples["mindestkasse"]: np.ndarray`; `results.base_minimum_cash: float` (Mittelwert, für den Wasserfall).

- [ ] **Step 1: Failing tests**

```python
# tests/test_engine.py  (Konfiguration aus den vorhandenen Fixtures/Helfern der Datei bauen)
def test_mindestkasse_fest_senkt_eigenkapital_um_genau_x(): ...
    # gleiche Config einmal ohne, einmal mit bridge_mk Fest 1000 (setup_ext_bridge True)
    assert np.allclose(ohne.equity_values - mit.equity_values, 1000.0)
    assert np.all(mit.bridge_samples["mindestkasse"] == 1000.0)

def test_mindestkasse_gleich_aufgeschlagenen_nettoschulden(): ...
    # A: bridge_nd Fest N+X ; B: bridge_nd Fest N, bridge_mk Fest X  → bitgleich
    assert np.array_equal(a.price_per_share, b.price_per_share)

def test_mindestkasse_stochastisch_verschiebt_zufallsfolge_nicht(): ...
    # bridge_nd PERT; einmal ohne, einmal mit bridge_mk PERT → bridge_samples["nettoschulden"] identisch
    assert np.array_equal(a.bridge_samples["nettoschulden"], b.bridge_samples["nettoschulden"])

# tests/test_config_io.py
def test_bridge_mk_roundtrip_und_altdatei_null(): ...
    assert "bridge_mk" in BRIDGE_PREFIXES
    # state mit bridge_mk Fest 500 + setup_ext_bridge → corporate_bridge.minimum_cash == 500
    # state ohne bridge_mk → minimum_cash == 0.0

# tests/test_irr.py
def test_debt_like_ohne_mindestkasse_und_eigenkapital_mit(): ...
    # Ergebnis aus test_mindestkasse_gleich…: B hat kleineres debt_like (um X) bei gleichem equity_at_rate
    assert debt_like(a) - debt_like(b) == pytest.approx(X)
    assert np.allclose(equity_at_rate(a, 0.08), equity_at_rate(b, 0.08))

def test_irr_ohne_mindestkasse_schluessel(): ...
    # bridge_samples ohne "mindestkasse" (pop) → equity_at_rate läuft, Ergebnis wie vorher
```

- [ ] **Step 2: Run** `.venv\Scripts\python.exe -X utf8 -m pytest -q tests/test_engine.py tests/test_config_io.py tests/test_irr.py -k "mindestkasse or bridge_mk"` → FAIL (unbekanntes Feld/Präfix).

- [ ] **Step 3: Implement**
  - Modell: die zwei Felder und `base_minimum_cash: float = 0.0` neben `base_non_operating_assets`.
  - config_io: `"minimum_cash": "bridge_mk"` in `_BRIDGE_FIELD_TO_PREFIX`, `"minimum_cash": "stochastic_minimum_cash"` in `_BRIDGE_STOCHASTIC_FIELD`, `bridge_mk` in die Schleife der erweiterten Posten von `bridge_dists_from_state`.
  - Engine: `mk_arr` **nach** dem Tochter-Schulden-Block ziehen; `equity_values … − mk_arr`; `bridge_samples["mindestkasse"] = mk_arr`; `input_samples["Bridge | Mindestkasse"]`, wenn stochastisch; `base_minimum_cash = mean(mk_arr)`.
  - irr: `− b.get("mindestkasse", 0.0)` in `equity_at_rate`; im Docstring von `debt_like` ergänzen: Mindestkasse ist gebundene Kasse und kein Kredit zum k_d.

- [ ] **Step 4: Run** dieselben Tests → PASS; dann die ganze Suite `.venv\Scripts\python.exe -X utf8 -m pytest -q` → alles grün.

- [ ] **Step 5: Commit** `git add domain/models.py infrastructure/config_io.py infrastructure/monte_carlo_engine.py domain/irr.py tests/test_engine.py tests/test_config_io.py tests/test_irr.py` – „Mindestkasse: Brückenfeld bridge_mk, nicht im Hebel“.

### Task 2: Anzeige, Prüfung, Research-Prompt

**Files:**
- Modify: `presentation/charts/allocation.py` (`waterfall_chart`), `web/app.py` (≈ 158–161, Aufruf)
- Modify: `scripts/daten_check.py` (Schleife je Depot-Position, nach dem Laden von `f`)
- Modify: `prompts/sotp_research_prompt.md` (Brückenregeln bei R-28 ff., Vorlage ≈ 309 und ≈ 360, Teil 7)
- Test: `tests/test_charts.py`, neuer Test für daten_check (bestehende Testdatei dafür suchen, sonst `tests/test_daten_check.py`)

**Interfaces:**
- Consumes: `results.base_minimum_cash` (Task 1).
- Produces: `waterfall_chart(..., minimum_cash: float = 0.0)`; daten_check-Hinweis-Text beginnt mit `"Bewertung {t}: Mindestkasse in bridge_nd"`.

- [ ] **Step 1: Failing tests**

```python
def test_wasserfall_zeigt_mindestkasse():
    fig = waterfall_chart({"A": 1000.0}, 0.0, 100.0, 850.0, minimum_cash=50.0)
    assert "Mindestkasse" in list(fig.data[0].x)

def test_daten_check_warnt_bei_mindestkasse_in_bridge_nd(tmp_path, ...):
    # Bewertung mit quellen["bridge_nd"] = "… + Mindestkasse 1 Mrd." und ohne bridge_mk
    fehler, hinweis = check(depot_pfad, today=...)
    assert any("Mindestkasse in bridge_nd" in h for h in hinweis)
    # dieselbe Datei mit bridge_mk Fest 1000 → kein solcher Hinweis
```

- [ ] **Step 2: Run** beide Tests → FAIL.

- [ ] **Step 3: Implement.** Wasserfall: Balken „Mindestkasse“ negativ direkt nach den Nettoschulden, nur wenn `abs(minimum_cash) > 0.01`. `web/app.py` übergibt `minimum_cash=r.base_minimum_cash`. daten_check: Regex `[Mm]indest(kasse|liquidit)` auf `quellen.bridge_nd`, `bridge_mk` aus dem flachen Zustand (`research_kit.state_of`) = fehlt oder 0 ⇒ Eintrag in `hinweis` (WARNUNG, kein FEHLER, damit `nach_analyse` nicht neu scheitert). Prompt: Regel „Mindestkasse/Mindestliquidität → `bridge_mk` (positiv, Mio.), nie in `bridge_nd`; Spanne dort erlaubt“, `bridge_mk` in beiden Vorlagen und als Prüfpunkt in Teil 7a/7b.

- [ ] **Step 4: Run** Tests → PASS; ganze Suite grün.

- [ ] **Step 5: Commit** die vier Dateien und die Tests – „Mindestkasse: Wasserfall, daten_check-Warnung, Research-Prompt“.

### Task 3: Migrationsskript (Trockenlauf, Schreiben erst nach Freigabe)

**Files:**
- Create: `scripts/migration_mindestkasse.py`
- Test: `tests/test_migration_mindestkasse.py`

**Interfaces:**
- Consumes: `build_simulation_config`, `MonteCarloEngine` (wie `research_kit.evaluate`, aber ohne `ergebnis` zu schreiben), `state_of`.
- Produces: `TABELLE: dict[str, float]` (Firma → Mindestkasse Mio.), `migriere(cfg: dict, mk: float) -> dict` (neue Config, Original unverändert), `pruefe_gleich(alt: dict, neu: dict) -> bool` (`np.array_equal` der `price_per_share`), CLI `python scripts/migration_mindestkasse.py [--schreiben]`.

- [ ] **Step 1: Failing tests** (synthetische Config aus `research_kit.build_config`/`segment`/`d`, ein Segment, kleine n)

```python
def test_migriere_fest_bitgleich():      # bridge_nd Fest 3000, mk 1000 → bridge_nd 2000, bridge_mk Fest 1000
    assert pruefe_gleich(cfg, migriere(cfg, 1000.0))
def test_migriere_pert_bitgleich():      # bridge_nd PERT 2000/3000/4500 → 1000/2000/3500
    neu = migriere(cfg, 1000.0); assert pruefe_gleich(cfg, neu)
def test_migriere_lognormal_bricht_ab():
    with pytest.raises(ValueError, match="Lognormal"): migriere(cfg_lognormal, 1000.0)
def test_altwerte_bei_ext_aus_fallen_auf():  # setup_ext_bridge False, bridge_no Fest 500 gespeichert
    assert not pruefe_gleich(cfg, migriere(cfg, 1000.0))
def test_quellen_aufgeteilt():
    neu = migriere(cfg, 1000.0)
    assert "bridge_mk" in neu["quellen"] and "→ bridge_mk, Migration 2026-12" in neu["quellen"]["bridge_nd"]
def test_original_unveraendert(): ...
```

- [ ] **Step 2: Run** → FAIL (Modul fehlt).

- [ ] **Step 3: Implement.** Verschiebung je Typ: Fest (`_fixed`), Normal (Mittelwert), Dreieck/Gleich/PERT (alle Lage-/Grenzschlüssel); Schlüsselnamen aus `config_io.dist_config_from_state` ablesen. `quellen["bridge_mk"]` = der Mindestkassen-Satz aus dem alten Text (die Tabelle führt dazu je Firma das Textstück), `quellen["bridge_nd"]` + Zusatz. `TABELLE` von Hand aus den 32 Quellentexten füllen: mittlerer Wert (X/Y/Z → Y, A–B → Mitte, ≈ X → X); nur den Mindestkassen-Teil, keine Restzahlungen, Hybride oder Rückbau. CLI ohne `--schreiben`: je Firma alt/neu `bridge_nd`, `bridge_mk`, gleich ja/nein, Abbrüche; mit `--schreiben` nur bitgleiche Dateien über `research_kit.save` bzw. Original-Pfad schreiben. Firmen aus `TABELLE`, die im Archiv fehlen, und Archivdateien mit Mindestkasse im Text ohne Tabelleneintrag werden gemeldet.

- [ ] **Step 4: Run** Tests → PASS; Suite grün; Trockenlauf `.venv\Scripts\python.exe -X utf8 scripts/migration_mindestkasse.py` → 32 Zeilen, Abbrüche einzeln begründet.

- [ ] **Step 5: Commit** Skript und Test – „Mindestkasse: Migrationsskript mit Trockenlauf“. **Dann anhalten:** Trockenlauf-Ergebnis dem Nutzer zeigen und die Freigabe für `--schreiben` erfragen. Nach der Freigabe schreiben und im Vault committen (nur die migrierten Bewertungsdateien einzeln).

### Task 4: Vergleichsbericht

**Files:**
- Create: `scripts/mindestkasse_vergleich.py`

**Interfaces:**
- Consumes: `hold_returns`, `debt_like`, `simulate_universe`, `kd_after_tax`, `Params` (wie die Hebelprüfung vom 19.12.).
- Produces: `~/Documents/KALIBRIERUNG-2026-12/mindestkasse/vergleich.md` und `.csv`.

- [ ] **Step 1:** Je Depot-Titel: D/E und r_E „vorher“ = mit `debt_like + median(mindestkasse)`, „nachher“ = wie `hold_returns`, dazu roher Vorsprung aus dem Journal (`vorsprung_pa / k`) und Δr_E; sortiert nach `|Δ r_E|`. Ohne eigenen Test (Lese-Skript); Rauchtest: Lauf ohne Fehler, Stellantis D/E ≈ 3,1 → ≈ 1,2.
- [ ] **Step 2: Commit** Skript im Repo; Bericht im Documents-Git. Den Depotlauf startet der Nutzer.

Abschluss: Abweichungs-Log der Spec mit Migrationsergebnis (Anzahl migriert / abgebrochen) und Eintrag in `CLAUDE.md` unter „Fallen“ („Mindestkasse nur in `bridge_mk`, nie in `bridge_nd`; `debt_like` zählt sie nicht“).
