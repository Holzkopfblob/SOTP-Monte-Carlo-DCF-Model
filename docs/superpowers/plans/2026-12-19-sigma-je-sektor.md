# σ_idio je Sektor Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** σ_idio je Sektor, zum globalen σ geschrumpft, mit einmaligem CRPS-Prüftest; das Depot nutzt es nur nach Freigabe.

**Architecture:** Schrumpfung und CRPS als reine Funktionen in `application/labor.py`; `kalibriere` liefert das Sektor-Dict mit; `labor_parameter()` reicht es nur bei `SIGMA_SEKTOR_FREIGEGEBEN` an `Params` weiter; `rebalance` wählt σ je Titel. Ein Skript führt den Prüftest aus (erst nach Nutzerfreigabe).

**Tech Stack:** Python 3.13, numpy, pandas, scipy (nur falls schon installiert; sonst `math.erf`), pytest.

**Spec:** `docs/superpowers/specs/2026-12-19-sigma-je-sektor-design.md`

## Global Constraints
- Repo öffentlich: keine Stückzahlen, Beträge, Depotwerte in Code, Doku, Commits.
- Arbeitsbaum von `main` enthält fremde uncommittete Pult-Änderungen (`web/`, `scripts/depot_run.py`, `tests/test_web*.py`): nie anfassen, nur eigene Dateien einzeln stagen, nie `git add -A`, kein `git stash`.
- Python: `.venv\Scripts\python.exe -X utf8`; Suite `-m pytest -q -p no:warnings`.
- Der Prüftest auf echten Daten läuft in diesem Plan **nicht**; nur nach Freigabe des Nutzers (Spec 4a Punkt 2).
- `SIGMA_SEKTOR_FREIGEGEBEN = False` bleibt bis zum bestandenen Test.
- Live-k nutzt weiter nur das globale `sigma_idio_5j`.
- Commits deutsch, Ende `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus
- Sektor mit σ̂ = 0 (Modellband deckt schon ≥ 90 %) ⇒ Untergrenze 0,05 vor log, kein −inf.
- Alle Sektoren gleich ⇒ τ² = 0 ⇒ σ̃_s = σ_global exakt.
- Titel ohne Sektor oder mit unbekanntem Sektor im Depot ⇒ globales σ plus Warnung.
- Freigabe aus ⇒ Depot rechnet bit-gleich wie vorher (gleiche Seeds).
- Unplausibles σ̃_s ⇒ nur das Sektor-Feld fällt weg, k/σ/Exponent werden trotzdem übernommen.

---

### Task 1: Schrumpfung, CRPS, Kalibrierung, Plausibilität

**Files:** Modify `application/labor.py`; Test `tests/test_labor.py`

**Interfaces (Produces):**
- `MIN_FIRMEN_SEKTOR = 30`, `SIGMA_UNTERGRENZE = 0.05`, `GRENZEN_SEKTOR = (0.05, 1.0)`, `SIGMA_SEKTOR_FREIGEGEBEN = False`
- `schrumpfe(sigma_roh: dict[str, float], n_firmen: dict[str, int], sigma_global: float) -> tuple[dict[str, float], dict[str, float], float]` ⇒ (σ̃_s, w_s, τ²). Nur Sektoren mit n ≥ 30 gehen in τ² ein und werden geschrumpft; andere bekommen σ_global, w 0.
- `sigma_je_sektor(d: pd.DataFrame, bias: float, sigma_global: float) -> dict` ⇒ `{"sigma_idio_sektor": {...}, "n_firmen_sektor": {...}, "w_sektor": {...}, "sigma_roh_sektor": {...}, "tau2": float}`; n = `d.groupby("sektor").cik.nunique()`; roh via `sigma_fuer`, vor log auf 0,05 begrenzt.
- `crps_zweiseitig(y, m, s_lo, s_hi) -> np.ndarray` (Quantil-Näherung, τ = 0,01…0,99, CRPS ≈ 2·Mittel Pinball).
- `vorhersage(d, sigma, bias) -> (m, s_lo, s_hi)` aus Spec 2.1; `sigma` Skalar oder Array je Fall.
- `kalibriere` liefert zusätzlich die Felder aus `sigma_je_sektor` (h = 5, globaler bias der 5-J.-Fälle).
- `plausibel_sektor(p) -> list[str]`; `plausibel` bleibt unverändert.

- [ ] Step 1: Tests schreiben
  - `test_schrumpfe_handwerte`: σ_roh {A: 0.1, B: 0.4}, n {A: 50, B: 50}, σ_global 0.2. ℓ = log; v = 1/100 je Sektor; Var(ℓ_A, ℓ_B) mit ddof=0 = (log 4 / 2)²; τ² = Var − 0,01; w = τ²/(τ²+0,01); erwartete σ̃ = exp(log 0.2 + w·(ℓ_s − log 0.2)). Vergleich mit `pytest.approx` (von Hand im Test hingeschrieben).
  - `test_schrumpfe_tau_null`: σ_roh beide 0.2 ⇒ τ² 0, σ̃ == σ_global.
  - `test_schrumpfe_kleiner_sektor`: n {A: 50, B: 50, C: 10} ⇒ C bekommt σ_global, w 0, und geht nicht in τ² ein (τ² wie im Handwert-Test).
  - `test_crps_normal_geschlossen`: s_lo = s_hi = 1, m 0, y ∈ {−1, 0, 2}: Näherung gegen geschlossene Form σ·(z(2Φ(z)−1) + 2φ(z) − 1/√π), rel. Abweichung < 1 %.
  - `test_plausibel_sektor`: {"sigma_idio_sektor": {"Energie": 1.2}} ⇒ Fehlermeldung; {…: 0.3} ⇒ leer.
  - `test_sigma_je_sektor_untergrenze`: DataFrame, in dem ein Sektor ein riesiges Modellband hat (σ_roh 0) ⇒ `sigma_roh_sektor` = 0,05.
  - Konvention ddof: Var über Sektoren mit ddof=0 (im Code dokumentieren).
- [ ] Step 2: Tests laufen lassen ⇒ FAIL (Namen fehlen)
- [ ] Step 3: Implementieren
- [ ] Step 4: `tests/test_labor.py` grün
- [ ] Step 5: Commit „σ je Sektor: Schrumpfung, CRPS, Kalibrierung (noch ohne Freigabe)“

### Task 2: Weitergabe ans Depot, Monatslauf, Historie

**Files:** Modify `application/labor.py` (`labor_parameter`), `application/portfolio_service.py`, `scripts/labor_monat.py`; Test `tests/test_labor.py`, `tests/test_portfolio_service.py`

**Interfaces:**
- Consumes Task 1.
- `labor_parameter()` gibt `sigma_idio_sektor` nur zurück, wenn `SIGMA_SEKTOR_FREIGEGEBEN` und das Feld in der Datei steht.
- `Params.sigma_idio_sektor: dict[str, float] | None = None`.
- `rebalance`: ist `p.sigma_idio_sektor` gesetzt, σ je Titel = Dict[Sektor aus `v["schock"]["sektor"]`], sonst/fehlt `p.sigma_idio_5j`; dann · (5/H)^Exponent wie heute; Seeds `idio|{name}` unverändert. Titel mit Sektor nicht im Dict ⇒ `warnings` „σ je Sektor: ohne Sektorwert, global: <Namen>.“
- `labor_monat`: schreibt `sigma_idio_sektor` (und n/w/τ²) nur, wenn `plausibel_sektor` leer ist; sonst Feld weglassen und Meldung drucken; k/σ/Exponent wie heute nach `plausibel`. Hängt je Sektor eine Zeile an `<SOTP_DATA>/labor_sigma_sektor_historie.csv` (stand; sektor; n_firmen; sigma_roh; w; sigma; uebernommen).

- [ ] Step 1: Tests
  - `test_labor_parameter_ohne_freigabe`: Datei mit `sigma_idio_sektor` ⇒ Rückgabe ohne Feld (monkeypatch `SOTP_DATA` auf tmp).
  - `test_labor_parameter_mit_freigabe`: monkeypatch `labor.SIGMA_SEKTOR_FREIGEGEBEN = True` ⇒ Feld enthalten.
  - `test_rebalance_sigma_sektor`: zwei Titel, Sektoren A/B, `sigma_idio_sektor` {A: 0.0, B: 0.3}, sonst Params wie `test_portfolio_service.py:243`. Titel A gleiche Halte-Renditen wie mit `sigma_idio_5j=0`, Titel B wie mit `sigma_idio_5j=0.3` (je Spalte vergleichen).
  - `test_rebalance_ohne_dict_bitgleich`: `sigma_idio_sektor=None` ⇒ identisches Ergebnis zu heute (gleiche Params).
  - `test_rebalance_unbekannter_sektor_warnt`: Sektor C nicht im Dict ⇒ globales σ und Warnung mit Namen.
- [ ] Step 2: FAIL
- [ ] Step 3: Implementieren (`labor_monat` ohne eigenen Test: kleine Funktion `sektor_zeilen(p, stand, uebernommen) -> pd.DataFrame` in `labor.py` mit einem Test, `labor_monat` ruft sie)
- [ ] Step 4: Ganze Suite grün
- [ ] Step 5: Commit „σ je Sektor: Weitergabe ans Depot hinter Freigabe, Monatslauf und Historie“

### Task 3: Prüftest-Skript und Regel im Log (Test läuft NICHT)

**Files:** Create `scripts/labor_sigma_sektor_test.py`; Modify Spec (Abweichungs-Log); Test `tests/test_labor.py`

**Interfaces:**
- `pruefe(d5: pd.DataFrame, lern=range(2014, 2018), pruef=range(2018, 2021), n_boot=2000, seed=0) -> dict` in `application/labor.py`: Filter wie `kalibriere`; bias_L, σ_global,L, `sigma_je_sektor` auf Lernfällen; CRPS je Prüffall für Basis und Sektor (Sektor fehlt/kleiner Sektor ⇒ σ_global,L); Δ, Bootstrap nach cik (2.000, Seed 0, 90 % Perzentil), `bestanden = delta < 0 and hi < 0`; mitberichtet: Abdeckung je Sektor (Basis/Sektor), Δ je Sektor, Δ mit ungeschrumpftem σ̂.
- Skript: lädt `faelle_mit_ergebnis(5)`, ruft `pruefe`, schreibt `~/Documents/KALIBRIERUNG-2026-12/sigma_sektor/pruefung.json` und `pruefung.md`, druckt Ergebnis. Ändert keine Konstante.

- [ ] Step 1: Test `test_pruefe_synthetisch`: synthetische Fälle, Sektor A wahre Fehlerstreuung 0.1, B 0.5, Modellband schmal, viele Firmen ⇒ `bestanden` True; gleiches mit beiden 0.3 ⇒ False (Δ ≈ 0). Seed fest.
- [ ] Step 2: FAIL; Step 3: implementieren; Step 4: Suite grün
- [ ] Step 5: Abweichungs-Log der Spec: Zeile „2026-12-19 | Prüfregel festgelegt (Abschnitt 3, Punkte 1–6, Festlegungen 4a) vor dem Lauf; Probe vom 19.12. (ungeschrumpft, Abdeckung) bekannt | Vorab-Festlegung“.
- [ ] Step 6: Commit „σ je Sektor: Prüftest-Skript, Regel vor dem Lauf festgelegt“ (Spec, Plan, Skript, Code, Tests).
- [ ] Step 7: Stand dem Nutzer zeigen, Teststart erfragen.
