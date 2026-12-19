# FCFF-Reinvestition (Weg B) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Nettoreinvestition an den Umsatzzuwachs koppeln (`FCFF = NOPAT − c·ΔUmsatz − d·Umsatz`, Endwert über RONIC), alte Eingaben beim Laden übersetzen, Branchen-Check aus dem SEC-Panel.

**Architecture:** Ein Rechenweg im Kern (`domain/valuation.py`); Capex/NWC verschwinden aus `SegmentConfig`. Alte State-Kürzel (`cx`, `nwc`, `*_term`) werden in `infrastructure/config_io.py` über die reine Funktion `domain/reinvestment.translate_legacy` in c, RONIC, d übersetzt, sodass Vault-JSONs, Labor und Szenarien unverändert laufen.

**Tech Stack:** Python 3.13, numpy, pandas, pytest.

**Spec:** `docs/superpowers/specs/2026-12-19-fcff-reinvestition-design.md` (mit Abschnitt „Festlegungen nach der Builder-Prüfung“)

## Global Constraints

- Arbeitsort: Worktree `C:\Users\westphal\Repos\Privat\SOTP-Monte-Carlo-DCF-Model\.claude\worktrees\fcff-reinvestition`, Branch `fcff-korrekturen`. Nie im Haupt-Arbeitsbaum arbeiten (dort liegen fremde, uncommittete Pult-Änderungen).
- Python immer: `C:\Users\westphal\Repos\Privat\SOTP-Monte-Carlo-DCF-Model\.venv\Scripts\python.exe -X utf8` (aus dem Worktree aufrufen, cwd = Worktree). Abkürzung unten: `PY`.
- Ganze Suite: `PY -m pytest -q -p no:warnings` (~30 s). Bekannt wackelig, kein Fehler dieses Baus: `tests/test_web_depot.py::test_doppeltes_absenden_bucht_einmal`.
- Keine Schreibzugriffe auf den Vault (`Documents\Holzkopf\…`). Repo ist öffentlich: keine Beträge, Stückzahlen, Depotwerte in Code, Doku, Commits.
- Kein Push. Commit-Nachrichten deutsch, enden mit `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Konstanten aus der Spec: `C_MAX = 3.0` (c ≤ 3), `G1_MIN = 0.01` (Jahr-1-Wachstum < 1 % ⇒ c_1 = c_T), `MIN_N_BRANCHE = 30`, Check-7-Grenzen bleiben `RONIC_WACC_WARN = 3.0`, `RONIC_CAPEX_MIN = 0.08`.
- Formeln (Anteile, nicht %):
  - `Reinv_t = c_t · (Umsatz_t − Umsatz_{t−1}) + d · Umsatz_t`, `FCFF_t = NOPAT_t − Reinv_t` (NOPAT inkl. Verlustvortrag wie heute).
  - `c_T = (1 + g_TV) · max(NOPAT-Marge_T, 0) / RONIC`, RONIC = ∞ ⇒ c_T = 0. RONIC fest, folgt nicht dem gezogenen WACC.
  - Gordon-Endwert immer über `steady_state_fcff` mit Endwerten; Wachstumsteil `c_T · max(ΔUmsatz_{T+1}, 0)`, d bleibt.
- Pyright: nur neu entstandene Diagnosen beheben.

## Review Focus

1. Segment mit Jahr-1-Wachstum knapp über 1 % ⇒ c_1 wird riesig: muss bei `C_MAX` gekappt werden, Bewertung bleibt endlich (Test in Task 1).
2. Alte Konfiguration ohne Parameter-Fade (keine `*_term`-Kürzel) ⇒ c konstant, `ronic_terminal = None`, Lauf ohne Fehler (Test in Task 1 und Task 3).
3. Exit-Multiple-Segment mit Parameter-Fade ⇒ lädt, rechnet, kein RONIC im Endwert (Test in Task 3).
4. cx als LogNormal ⇒ c wird fest auf dem übersetzten Zentralwert, kein Absturz (Test in Task 1).
5. Szenario-Shift `+` auf `s0_cx` in einem alten State ⇒ Wert sinkt weiterhin (Übersetzung reicht den Shift durch) (Test in Task 3).

---

### Vorbereitung (Controller, vor Task 1)

- [ ] `git worktree add .claude/worktrees/fcff-reinvestition fcff-korrekturen` im Haupt-Repo.
- [ ] Spec und diesen Plan aus dem Haupt-Arbeitsbaum in den Worktree kopieren, committen: `Spec und Plan: FCFF-Reinvestition (Weg B)`.
- [ ] `PY -m pytest -q -p no:warnings` im Worktree: Ausgangsstand grün (bis auf den wackeligen Test).

### Task 1: Übersetzung alter Eingaben (`domain/reinvestment.py`)

**Files:**
- Create: `domain/reinvestment.py`
- Test: `tests/test_reinvestment.py`

**Interfaces:**
- Consumes: `domain.models.DistributionConfig`, `DistributionType`; `DistributionConfig.representative_value()`.
- Produces:
  - `C_MAX: float = 3.0`, `G1_MIN: float = 0.01`
  - `@dataclass class Reinvestment: capital_per_revenue: DistributionConfig; ronic_terminal: DistributionConfig | None; maintenance_capex_pct: DistributionConfig; flags: tuple[str, ...]` (flags ⊆ {"c1_gekappt", "g1_klein", "verteilung_fest"} für den Vergleichsbericht)
  - `affine(d: DistributionConfig, a: float, b: float) -> DistributionConfig` (a > 0; FIXED/NORMAL/TRIANGULAR/UNIFORM/PERT exakt, LOGNORMAL ⇒ FIXED auf `a·rep + b`)
  - `terminal_capital_per_revenue(ronic, tvg, em_t, da_t, tx_t) -> np.ndarray` (Arrays oder Skalare; `(1+tvg)·max((em_t−da_t)(1−tx_t), 0)/ronic`, ∞ ⇒ 0)
  - `translate_legacy(*, cx, cx_term, nwc, nwc_term, em, em_term, da, da_term, tx, tx_term, revenue_growth, terminal_growth, wacc, fade_speed: float, growth_fade: bool, gordon: bool) -> Reinvestment` (alle Verteilungen `DistributionConfig`, `*_term` dürfen None sein)

- [ ] **Step 1: Write the failing tests** in `tests/test_reinvestment.py`. Hilfsfunktion `F(x) = DistributionConfig(fixed_value=x)`. Basisfall `B` (Parameter-Fade, Gordon): rg 0.10, tvg 0.025, λ 0.5, em 0.20→0.22, da 0.04→0.04, tx 0.25→0.25, cx 0.08→0.06, nwc 0.10→0.10, wacc 0.08.

```python
def test_endwert_reinvestition_bleibt_gleich():
    r = translate_legacy(**B)
    g, n_t = 0.025, (0.22 - 0.04) * 0.75
    alt = 0.06 - 0.04 + 0.10 * g / (1 + g)                 # R_T in % vom Umsatz T+1
    c_t = terminal_capital_per_revenue(r.ronic_terminal.fixed_value, g, 0.22, 0.04, 0.25)
    neu = c_t * g / (1 + g) + r.maintenance_capex_pct.fixed_value
    assert neu == pytest.approx(alt)
    assert r.ronic_terminal.fixed_value == pytest.approx(g * n_t / alt)   # ≥ WACC ⇒ d = 0
    assert r.maintenance_capex_pct.fixed_value == 0.0

def test_jahr1_reinvestition_bleibt_gleich():
    r = translate_legacy(**B)
    k = math.exp(-0.5); g1 = 0.025 + (0.10 - 0.025) * k
    cx1, nwc1 = 0.06 + (0.08 - 0.06) * k, 0.10
    c_t = terminal_capital_per_revenue(r.ronic_terminal.fixed_value, 0.025, 0.22, 0.04, 0.25)
    c1 = c_t + (r.capital_per_revenue.representative_value() - c_t) * k
    assert c1 * g1 / (1 + g1) == pytest.approx((cx1 - 0.04) + nwc1 * g1 / (1 + g1))

def test_ronic_unter_wacc_wird_dauer_capex():      # Telko-Regel
    r = translate_legacy(**(B | {"cx_term": F(0.12)}))
    assert r.ronic_terminal.fixed_value == pytest.approx(0.08)
    assert r.maintenance_capex_pct.fixed_value > 0

def test_keine_nettoinvestition_ronic_unendlich():
    r = translate_legacy(**(B | {"cx_term": F(0.03), "nwc_term": F(0.0)}))
    assert math.isinf(r.ronic_terminal.fixed_value)
    assert r.maintenance_capex_pct.fixed_value == pytest.approx(0.03 - 0.04)

def test_c1_wird_gekappt():                         # Review Focus 1
    r = translate_legacy(**(B | {"revenue_growth": F(0.012), "terminal_growth": F(0.012),
                                 "cx": F(0.30)}))   # g1 = 1,2 % knapp über G1_MIN, viel Capex ⇒ c1 ≈ 14
    k = math.exp(-0.5)
    c_t = terminal_capital_per_revenue(r.ronic_terminal.fixed_value, 0.012, 0.22, 0.04, 0.25)
    assert c_t + (r.capital_per_revenue.representative_value() - c_t) * k <= C_MAX + 1e-9
    assert "c1_gekappt" in r.flags

def test_kleines_wachstum_c1_gleich_ct():
    r = translate_legacy(**(B | {"revenue_growth": F(0.0), "terminal_growth": F(0.0)}))
    assert "g1_klein" in r.flags

def test_ohne_parameter_fade():                     # Review Focus 2
    r = translate_legacy(**(B | {k: None for k in ("cx_term", "nwc_term", "em_term", "da_term", "tx_term")}))
    assert r.ronic_terminal is None and r.capital_per_revenue.representative_value() >= 0

def test_cx_verteilung_wird_linear_uebertragen():
    pert = DistributionConfig(dist_type=DistributionType.PERT, low=0.07, mode=0.08, high=0.09)
    r = translate_legacy(**(B | {"cx": pert}))
    c = r.capital_per_revenue
    k = math.exp(-0.5); g1 = 0.025 + (0.10 - 0.025) * k
    assert c.dist_type == DistributionType.PERT
    assert (c.high - c.low) == pytest.approx(0.02 * (1 + g1) / g1)

def test_lognormal_wird_fest():                     # Review Focus 4
    ln = DistributionConfig(dist_type=DistributionType.LOGNORMAL, ln_mu=math.log(0.08), ln_sigma=0.1)
    r = translate_legacy(**(B | {"cx": ln}))
    assert r.capital_per_revenue.dist_type == DistributionType.FIXED and "verteilung_fest" in r.flags
```

- [ ] **Step 2: Run** `PY -m pytest -q tests/test_reinvestment.py` — Expected: FAIL (ModuleNotFoundError).

- [ ] **Step 3: Implement `domain/reinvestment.py`.** Algorithmus (Zentralwerte = `representative_value()`, Endwerte = `*_term` sonst Start):

```
k  = e^(−λ) wenn Parameter-Fade (cx_term nicht None) sonst 1
v1 = v_T + (v_0 − v_T)·k  für em, da, tx, cx, nwc   (ohne Fade: v1 = v_0)
g1 = tvg + (rg − tvg)·e^(−λ) wenn growth_fade sonst rg
g  = tvg wenn (gordon oder growth_fade) sonst rg            # wie Check 7 (g_long)
R_T = cx_T − da_T + nwc_T·g/(1+g);  N_T = (em_T − da_T)(1 − tx_T)
wenn g ≤ 0 oder R_T ≤ 0 oder N_T ≤ 0:  ronic = ∞, d = R_T
sonst: r = g·N_T/R_T;  r ≥ wacc ⇒ ronic = r, d = 0;  sonst ronic = wacc, d = R_T − g·N_T/wacc
c_T = terminal_capital_per_revenue(ronic, g, em_T, da_T, tx_T)   (ohne Fade: kein c_T, ronic_terminal = None)
g1 < G1_MIN:  c1 = c_T (ohne Fade: 0), Flag g1_klein, c fest
sonst:        c1 = (cx1 − da1 − d)(1+g1)/g1 + nwc1;  außerhalb [0, C_MAX] ⇒ kappen, Flag c1_gekappt, c fest
c_start = c_T + (c1 − c_T)/k
Verteilung: cx nicht FIXED und c nicht fest ⇒ affine(cx, a=(1+g1)/g1, b=c_start − a·cx_0)  (Steigung hängt nicht von k ab)
ronic_terminal = F(ronic), maintenance_capex_pct = F(d)
```

Modul-Docstring deutsch, mit `# ponytail:` zur Korrelation (cx-Slot wirkt auf c nur über die lineare Abbildung bei Zentralwerten).

- [ ] **Step 4: Run** `PY -m pytest -q tests/test_reinvestment.py` — Expected: alle PASS.
- [ ] **Step 5: Commit** `git add domain/reinvestment.py tests/test_reinvestment.py` — `FCFF-B: Übersetzung alter Capex/NWC-Eingaben in c, RONIC, d`.

### Task 2: Rechenkette und Kennzahlen auf c und d

**Files:**
- Modify: `domain/valuation.py` (`compute_fcff_vectors`, `STEADY_STATE_KEYS`, `steady_state_fcff`, `compute_segment_ev`)
- Modify: `domain/valuation_metrics.py` (`_reinvest_margin`, `implied_roic`, `reinvestment_rate`, `economic_profit`)
- Test: `tests/test_valuation.py`, `tests/test_fcff_korrekturen.py`, die Tests von `valuation_metrics` (per `grep -l valuation_metrics tests`)

**Interfaces:**
- Produces (Positionen ersetzen die alten Capex/NWC-Parameter an derselben Stelle):
  - `compute_fcff_vectors(base_revenue, forecast_years, revenue_growth, ebitda_margin, da_pct_revenue, tax_rate, capital_per_revenue, maintenance_capex_pct, *, growth_mode, terminal_growth, fade_speed, g_shock, m_shock) -> (fcff, ebitda, revenue)`
  - `STEADY_STATE_KEYS = ("ebitda_margin", "da_pct_revenue", "tax_rate", "capital_per_revenue", "maintenance_capex_pct")`
  - `steady_state_fcff(revenue_last, terminal_growth, params)`: Reinvestition `c·max(rev_next − rev_last, 0) + d·rev_next`
  - `compute_segment_ev(..., capital_per_revenue, maintenance_capex_pct, wacc, ...)`; Gordon **immer** über `steady_state_fcff` (fehlende `terminal_params`-Schlüssel = Wert im Jahr T); der bisherige Gordon-Zweig über `fcff_t·(1+g)` entfällt, Exit-Multiple bleibt wie heute (inkl. `tv_cut`).
  - Kennzahlen: Parameter `capex_pct_revenue` → `capital_per_revenue`, `nwc_pct_delta_revenue` → `maintenance_capex_pct`; Reinvestitionsmarge `c·g/(1+g) + d`.

- [ ] **Step 1: Tests anpassen und ergänzen.** Bestehende Aufrufe auf die neuen Namen umstellen (Werte: wo früher `capex 0.05, nwc 0.10, da 0.03` stand, `c 0.5, d 0.0` nehmen und erwartete Zahlen neu von Hand rechnen, nicht aus dem Code abschreiben). Neu in `tests/test_fcff_korrekturen.py`:

```python
def test_reinvestition_folgt_dem_umsatzzuwachs():
    fcff, _, rev = compute_fcff_vectors(1000.0, 2, _a(0.10), _a(0.20), _a(0.0), _a(0.0), _a(0.5), _a(0.01),
                                        growth_mode=RevenueGrowthMode.CONSTANT)
    np.testing.assert_allclose(fcff[0], [220 - 0.5 * 100 - 11, 242 - 0.5 * 110 - 12.1])

def test_schock_kostet_kapital_schrumpfen_gibt_frei_d_bleibt():
    up = np.full((1, 2), 0.05); down = -up
    base, _, _ = compute_fcff_vectors(1000.0, 2, _a(0.0), _a(0.2), _a(0.0), _a(0.0), _a(1.0), _a(0.02))
    hi, _, _ = compute_fcff_vectors(1000.0, 2, _a(0.0), _a(0.2), _a(0.0), _a(0.0), _a(1.0), _a(0.02), g_shock=up)
    lo, _, _ = compute_fcff_vectors(1000.0, 2, _a(0.0), _a(0.2), _a(0.0), _a(0.0), _a(1.0), _a(0.02), g_shock=down)
    assert hi[0, 0] < base[0, 0] < lo[0, 0]          # Mehrwachstum kostet, Schrumpfen setzt frei
    np.testing.assert_allclose(base[0], [200 - 20, 200 - 20])   # ΔUmsatz 0 ⇒ nur d

def test_gordon_endwert_ist_nopat_mal_eins_minus_g_durch_ronic():
    ronic, g = 0.12, 0.02
    n_m = (0.15 - 0.04) * 0.75
    c_t = (1 + g) * n_m / ronic
    d = compute_segment_ev(1000.0, 5, _a(g), _a(0.15), _a(0.04), _a(0.25), _a(c_t), _a(0.0), _a(0.08),
                           TerminalValueMethod.GORDON_GROWTH, _a(g), _a(10.0), decompose=True,
                           terminal_params={"capital_per_revenue": _a(c_t)})
    nopat_t1 = d.revenue[0, -1] * (1 + g) * n_m
    np.testing.assert_allclose(d.tv_num, nopat_t1 * (1 - g / ronic))

def test_endwert_setzt_bei_negativem_g_kein_kapital_frei():
    d = compute_segment_ev(1000.0, 5, _a(0.0), _a(0.15), _a(0.04), _a(0.25), _a(2.0), _a(0.01), _a(0.08),
                           TerminalValueMethod.GORDON_GROWTH, _a(-0.01), _a(10.0), decompose=True)
    rev_t1 = d.revenue[0, -1] * 0.99
    np.testing.assert_allclose(d.tv_num, rev_t1 * (0.11 * 0.75 - 0.01))
```

`test_mid_year_gilt_auch_fuer_den_gordon_endwert` und `test_vortrag_wird_nicht_im_endwert_verewigt` behalten ihre Aussage, nur die Parameter wechseln (c 0, d 0 für die geometrische Reihe).

- [ ] **Step 2: Run** `PY -m pytest -q tests/test_fcff_korrekturen.py tests/test_valuation.py` — Expected: FAIL (TypeError / falsche Werte).
- [ ] **Step 3: Implement** die Signaturen aus Interfaces in `domain/valuation.py` und `domain/valuation_metrics.py`. Loss-Shield-Logik aus 68fd84d bleibt unverändert.
- [ ] **Step 4: Run** `PY -m pytest -q tests/test_fcff_korrekturen.py tests/test_valuation.py <metrics-Testdateien>` — Expected: PASS. Der Rest der Suite darf bis Task 3 rot sein.
- [ ] **Step 5: Commit** — `FCFF-B: Rechenkette mit Kapital je Mehrumsatz und Dauer-Capex`.

### Task 3: Modell, Engine, Laden, Check 7 verdrahten

**Files:**
- Modify: `domain/models.py` (SegmentConfig, `INTRA_PARAM_LABELS`)
- Modify: `infrastructure/monte_carlo_engine.py` (Parameterliste ~381, `_sample_segment` Fade-Terminals ~403–431, Aufruf ~155, Kennzahlen ~186–210)
- Modify: `infrastructure/config_io.py` (`DIST_PARAMS`, `segment_config_from_state`)
- Modify: `domain/checks.py` (`_year1_params`, `year1_fcff`, `roic_is_artifact`, Check 7 in `config_checks`)
- Modify: `scripts/ki_kette.py:72` (Aufruf von `compute_fcff_vectors`)
- Test: `tests/conftest.py` und alle Testdateien mit Capex/NWC-Feldern (`grep -lE "capex_pct_revenue|nwc_pct_delta_revenue" tests`), neu `tests/test_reinvestition_laden.py`

**Interfaces:**
- Consumes: Task 1 `translate_legacy`, `terminal_capital_per_revenue`, `C_MAX`; Task 2 Signaturen.
- Produces:
  - `SegmentConfig.capital_per_revenue: DistributionConfig = DistributionConfig(fixed_value=0.5)`, `ronic_terminal: DistributionConfig | None = None`, `maintenance_capex_pct: DistributionConfig = DistributionConfig(fixed_value=0.0)`; Felder `capex_pct_revenue*`, `nwc_pct_delta_revenue*` entfernt.
  - `INTRA_PARAM_LABELS[4] = "Kapital je Mehrumsatz"`, `[5] = "Dauer-Capex (% Umsatz)"` (Engine-Sample-Namen identisch; Korrelationsslots bleiben 7×7).
  - State-Kürzel: `DIST_PARAMS += ["cpr", "ronic", "dcx"]`; `s{i}_cpr` ohne %-Umrechnung, `s{i}_ronic` und `s{i}_dcx` in %.
  - `segment_config_from_state`: `s{i}_cpr_dtype` im State ⇒ neue Kürzel (`ronic` nur mit Parameter-Fade, sonst None); sonst `translate_legacy(...)` aus den alten Kürzeln. Flags landen nicht in der Config (der Vergleichsbericht ruft `translate_legacy` selbst).
  - Engine: c-Samples auf `[0, C_MAX]` kappen; mit `ronic_terminal` je Sample `c_T = terminal_capital_per_revenue(ronic, tvg, em_T, da_T, tx_T)` (End-Samples von em/da/tx, sonst Startwerte) und Fade von c dorthin; `terminals["capital_per_revenue"] = c_T`, `terminals["maintenance_capex_pct"] = d`.
  - Check 7 (`config_checks`), je Segment mit Gordon oder Fade: RONIC < WACC ⇒ WARN „Wachstum vernichtet Wert“; RONIC > `RONIC_WACC_WARN`·WACC und Brutto-End-Capex (`da_T + c_T·g/(1+g) + d`) ≥ `RONIC_CAPEX_MIN` ⇒ WARN wie bisher; d < 0 bei g > 0 ⇒ WARN „Capex ≤ D&A“; sonst OK. Ohne RONIC: implizites RONIC aus c (`(1+g)·N_T/c`), c = 0 ⇒ OK-Hinweis „kein Wachstumskapital“.

- [ ] **Step 1: Write the failing tests** in `tests/test_reinvestition_laden.py` mit dem alten State aus Task 1 (Basisfall B in %-Einheiten, gebaut über `application.research_kit.segment(0, "Seg", 1000, 5, 0.5, ...)` mit `(FEST, x)`-Tupeln):

```python
def test_alter_state_behaelt_jahr1_fcff():
    seg = segment_config_from_state(STATE_B, 0)
    k = math.exp(-0.5); g1 = 0.025 + 0.075 * k; rev1 = 1000 * (1 + g1)
    em1, cx1 = 0.22 + (0.20 - 0.22) * k, 0.06 + 0.02 * k
    alt = (em1 - 0.04) * rev1 * 0.75 + 0.04 * rev1 - cx1 * rev1 - 0.10 * (rev1 - 1000)
    assert year1_fcff(seg) == pytest.approx(alt, rel=1e-9)

def test_neue_kuerzel_werden_direkt_gelesen():
    st = STATE_B_NEU   # s0_cpr 0.8 (fest), s0_ronic 12 (fest), s0_dcx 1 (fest), keine cx/nwc-Kürzel
    seg = segment_config_from_state(st, 0)
    assert seg.capital_per_revenue.fixed_value == 0.8
    assert seg.ronic_terminal.fixed_value == pytest.approx(0.12)
    assert seg.maintenance_capex_pct.fixed_value == pytest.approx(0.01)

def test_alter_state_ohne_parameter_fade_laeuft():          # Review Focus 2
    r = MonteCarloEngine(build_simulation_config(cfg_ohne_param_fade()), diagnostics=False).run()
    assert np.isfinite(r.price_per_share).all()

def test_exit_multiple_mit_fade_laeuft():                    # Review Focus 3
    r = MonteCarloEngine(build_simulation_config(cfg_exit_multiple()), diagnostics=False).run()
    assert np.isfinite(r.price_per_share).all()

def test_cx_shift_wirkt_weiter():                            # Review Focus 5
    base = _p50(CFG_B); hoch = _p50(apply_ops(CFG_B_STATE, [{"muster": "s0_cx", "op": "+", "wert": 2.0}])[0])
    assert hoch < base

def test_check7_ronic_unter_wacc_warnt():
    seg = SegmentConfig(..., ronic_terminal=DistributionConfig(fixed_value=0.05), wacc=DistributionConfig(fixed_value=0.08), ...)
    assert any(c.id == "7" and c.status == WARN for c in config_checks([seg]))
```

Hilfsfunktionen (`STATE_B`, `cfg_ohne_param_fade`, `cfg_exit_multiple`, `_p50`) baut der Implementer mit `research_kit.segment`/`build_config`; `_p50` mit `n_simulations = 2000`, fester Seed.

- [ ] **Step 2: Run** `PY -m pytest -q tests/test_reinvestition_laden.py` — Expected: FAIL.
- [ ] **Step 3: Implement** Modell, Engine, Laden, Checks, `ki_kette.py` gemäß Interfaces; Fixtures in `tests/conftest.py` und betroffene Tests auf die neuen Felder umstellen (Erwartungswerte von Hand neu rechnen, Aussage des Tests erhalten).
- [ ] **Step 4: Run** `PY -m pytest -q -p no:warnings` — Expected: alles grün bis auf den bekannt wackeligen Test.
- [ ] **Step 5: Commit** — `FCFF-B: Modell, Engine, Laden und Check 7 auf c, RONIC, d`.

### Task 4: Branchen-Check (Check 13)

**Files:**
- Create: `application/reinvest_benchmark.py`
- Modify: `domain/checks.py` (neue Funktion `branch_check`), `application/research_kit.py` (`evaluate`, bei ~249 nach `result_checks`)
- Test: `tests/test_reinvest_benchmark.py`

**Interfaces:**
- Consumes: `infrastructure.sec_xbrl.load_panel()` (Spalten `cik, jahr, capex, da, ebit, umsatz, sic`), `domain.base_rates.sektor_of` (SIC → Sektor, wie `factor_model.common_sd`); Task 3 SegmentConfig.
- Produces:
  - `sector_capital_per_revenue(panel: pd.DataFrame, window: int = 5) -> dict[str, np.ndarray]`: je Firma lückenlose Jahre, Fenster t…t+window: `Σ_{t+1..t+window}(capex − da) / (umsatz_{t+window} − umsatz_t)`, nur ΔUmsatz > 0, umsatz_t ≥ 50e6, capex und da vollständig, Sektor ≠ "Finanz".
  - `benchmark() -> dict[str, np.ndarray]` mit `@lru_cache(maxsize=1)` über `load_panel()`.
  - `MIN_N_BRANCHE = 30`; `branch_check(segments, sektor: str | None, bench: dict[str, np.ndarray]) -> list[Check]`: je Segment Check id "13", Name `f"Kapitalbedarf vs. Branche · {seg.name}"`; c_1 = Jahr-1-Wert von c bei Zentralwerten; WARN wenn c_1 < P25 der Branche, Detail nennt Sektor, c_1, P25, P50, n und den Satz „Panel ohne NWC und Zukäufe: Untergrenze des Kapitalbedarfs“; ohne Sektor oder n < 30 ⇒ INFO; sonst OK.
  - `evaluate` druckt Check 13 mit; fehlt das Panel (Exception beim Laden), eine INFO-Zeile statt Abbruch.

- [ ] **Step 1: Write the failing tests**:

```python
def test_fenster_kapital_je_mehrumsatz():
    p = pd.DataFrame({"cik": 1, "jahr": range(2010, 2016), "umsatz": [100e6, 110e6, 120e6, 130e6, 140e6, 150e6],
                      "capex": 12e6, "da": 2e6, "ebit": 1e6, "sic": 3570})
    out = sector_capital_per_revenue(p)
    np.testing.assert_allclose(out[sektor_of(3570)], [5 * 10e6 / 50e6])

def test_fenster_mit_luecke_oder_schrumpfen_faellt_raus(): ...   # Jahr fehlt bzw. umsatz_{t+5} ≤ umsatz_t ⇒ leer

def test_branch_check_warnt_unter_p25():
    bench = {"Tech": np.linspace(0.2, 1.0, 40)}
    seg = SegmentConfig(name="S", capital_per_revenue=DistributionConfig(fixed_value=0.1))
    (c,) = branch_check([seg], "Tech", bench)
    assert c.id == "13" and c.status == WARN and "Untergrenze" in c.detail

def test_branch_check_info_bei_kleinem_n_oder_ohne_sektor():
    assert branch_check([SegmentConfig(name="S")], None, {})[0].status == INFO
    assert branch_check([SegmentConfig(name="S")], "Tech", {"Tech": np.ones(10)})[0].status == INFO
```

- [ ] **Step 2: Run** `PY -m pytest -q tests/test_reinvest_benchmark.py` — Expected: FAIL.
- [ ] **Step 3: Implement** gemäß Interfaces.
- [ ] **Step 4: Run** ganze Suite — Expected: grün (bis auf den wackeligen Test).
- [ ] **Step 5: Commit** — `FCFF-B: Branchen-Check Kapitalbedarf je Mehrumsatz (Check 13)`.

### Task 5: Szenarien, Research-Kit, Research-Prompt

**Files:**
- Modify: `application/scenario_service.py` (`_ronic_ops`)
- Modify: `application/research_kit.py` (`segment`)
- Modify: `prompts/sotp_research_prompt.md` (Formelteil Z. ~44–60, R-05, Telko-/Konzessionsregel, Miet-/Flottenregel, Check-Tabelle Zeilen 7A/11A, neuer Check 13, Teil 7)
- Test: `tests/test_scenarios.py` (oder die Datei, die `_ronic_ops` testet), `tests/test_research_kit.py` (falls vorhanden, sonst neue `tests/test_research_kit_reinvest.py`)

**Interfaces:**
- Produces:
  - `_ronic_ops`: Steht `s{i}_ronic_dtype` im State, liefert es nur das `+`-Op auf TV-g (RONIC bleibt von selbst); sonst bisherige Logik unverändert.
  - `segment(i, name, rev, yrs, lam, rg, em, em_t, da, da_t, tx, tx_t, cx, cx_t, nwc, nwc_t, wacc_, tvg, *, cpr=None, ronic=None, dcx=None) -> dict`: mit `cpr` müssen `cx, cx_t, nwc, nwc_t` None sein (sonst `ValueError`); geschrieben werden `s{i}_cpr`, `s{i}_ronic` (falls gegeben), `s{i}_dcx` (Standard `(FEST, 0.0)`), keine cx/nwc-Kürzel. Alte Aufrufe ohne `cpr` bleiben gültig.

- [ ] **Step 1: Write the failing tests**:

```python
def test_ronic_op_mit_neuem_kuerzel_verschiebt_nur_tvg():
    ops = _ronic_ops(STATE_NEU, "s0_tvg", -1.0)
    assert ops == [{"muster": "s0_tvg", "op": "+", "wert": -1.0}]

def test_segment_schreibt_neue_kuerzel():
    s = segment(0, "S", 1000, 5, 0.5, (FEST, 5), (FEST, 20), (FEST, 20), (FEST, 4), (FEST, 4), (FEST, 25), (FEST, 25),
                None, None, None, None, (FEST, 8), (FEST, 2), cpr=(FEST, 0.8), ronic=(FEST, 12))
    assert "s0_cpr_dtype" in s and "s0_ronic_dtype" in s and "s0_dcx_dtype" in s and "s0_cx_dtype" not in s

def test_segment_mischform_ist_fehler():
    with pytest.raises(ValueError): segment(..., (FEST, 6), ..., cpr=(FEST, 0.8))
```

- [ ] **Step 2: Run** die beiden Testdateien — Expected: FAIL.
- [ ] **Step 3: Implement** `_ronic_ops`, `segment`.
- [ ] **Step 4: Research-Prompt auf v5 (19.12.2026) umschreiben.** Alle 16 Stellen mit Capex/NWC/cx/nwc prüfen; Pflichtinhalte:
  - Formelteil: `Reinv = c·ΔUmsatz + d·Umsatz`, `FCFF = NOPAT − Reinv`, `c_T = (1+g)·NOPAT-Marge/RONIC`, Endwert `NOPAT·(1 − g/RONIC) − d·Umsatz`, Verlustvortrag, Kürzel `cpr`/`ronic`/`dcx` mit Einheiten (cpr als Verhältnis, ronic/dcx in %).
  - Herleitung c (neue Regel, ersetzt R-05 und R-10): aus 3–5 Jahren Historie `Σ(Capex − D&A + ΔNWC) / Σ ΔUmsatz`, Zukäufe als Capex mitzählen, wenn das Wachstum aus ihnen stammt; Band ±25 % relativ als Startpunkt; Gegenprobe Check 13. Anzahlungen/Vertragsverbindlichkeiten (alte R-10) senken c.
  - RONIC (neue Regel): Standard 1,5–3 × WACC je nach Burggraben, begründen; Telko und regulierte Netze/Konzessionen RONIC = WACC; Check 7 warnt unter WACC.
  - d (neue Regel): Frequenzen als Dauer-Capex (US-Mobilfunk 2 %, AT&T 1,5 %, Europa/Afrika 1 %), Erhaltungsüberhang über D&A, Miet-/Leasingflotte (Erneuerung ≈ D&A·(1+g) − D&A), Pharma-BD/Einlizenzierung (Grundsatzfrage offen, bis dahin in d).
  - Branchenregeln umformulieren, die heute End-Capex-Formeln nennen (Telko-Formel `cx_term = D&A + g/(x·WACC)·…`, Medtech ohne Akquisitions-Capex, Speicher, Flotte, Rohstoffe/Energie falls betroffen).
  - Check-Tabelle: 7A neu (RONIC vs. WACC, d < 0), neue Zeile 13 (Kapitalbedarf vs. Branche, einseitig).
  - Teil 7a: neue Kürzel über `segment(..., cpr=, ronic=, dcx=)`; Check 13 im Bericht nennen; c, RONIC, d ins Annahmen-Register.
  - Teil 7b (Quartals-Update): Firma beim Update auf die neuen Kürzel umstellen; Startwerte aus `translate_legacy` (Flags nennen), dann gegen Historie und Check 13 prüfen.
  - Szenarien: „TV-g −1 pp (RONIC gleich)“ ist mit neuen Kürzeln ein reiner TV-g-Shift; Szenario „Kapitalbedarf +25 %“ als neues Standard-Szenario in `standard_szenarien` (`*` auf `s*_cpr`).
- [ ] **Step 5: Annahmen-Register prüfen:** `annahmen_register.py` im Vault nur **lesen**; erfasst es die Kürzel generisch, nichts tun; sonst die nötige Änderung dem Controller melden (Vault ist tabu für Subagents).
- [ ] **Step 6: Run** ganze Suite — Expected: grün (bis auf den wackeligen Test).
- [ ] **Step 7: Commit** — `FCFF-B: Szenario +ronic, research_kit.segment und Research-Prompt v5`.

### Task 6: Vergleichsbericht alt gegen neu (außerhalb des Repos)

**Files:**
- Create: `C:\Users\westphal\Documents\KALIBRIERUNG-2026-12\reinvestition\vergleich.py`
- Output: `…\reinvestition\vergleich.json`, `…\reinvestition\vergleich.md`

**Interfaces:**
- Consumes: `application.portfolio_service.find_valuations`, `build_simulation_config`, `MonteCarloEngine`, `checks.year1_fcff`, Task 1 `translate_legacy` (nur im neuen Stand).
- Produces: Skript `vergleich.py --alt <repo-dir> --neu <repo-dir> --bewertungen <dir>`; startet sich je Repo-Stand als Unterprozess (`PY vergleich.py --snapshot <repo-dir>` mit cwd = Repo-Dir, `sys.path` = Repo-Dir) und vergleicht.

- [ ] **Step 1: Alten Stand bereitstellen:** `git archive 68fd84d` des Haupt-Repos in `C:\Users\westphal\AppData\Local\Temp\claude\s\698893950034\scratchpad\alt-68fd84d` entpacken.
- [ ] **Step 2: Implement** Snapshot je Firma (jüngste Datei aus `find_valuations`, `n_simulations = 2000`, Seed aus der Datei): P5/P50/P95 je Aktie, je Segment Jahr-1-FCFF (`year1_fcff`); im neuen Stand zusätzlich die Flags aus `translate_legacy` je Segment. Vergleich: Δ Median in %, Bandbreite P95/P5 alt und neu, Jahr-1-FCFF-Abweichung je Segment, Flags. `vergleich.md`: Kopf (Anzahl Firmen, Median/P10/P90 der Δ, Zahl |Δ| > 1 %), dann Tabelle aller Firmen mit |Δ Median| > 1 % mit Ursache (Spalten: Firma, alt, neu, Δ, Breite alt/neu, Flags, Jahr-1-Abweichung). Keine Beträge aus dem Depot, nur Werte je Aktie.
- [ ] **Step 3: Run** `PY vergleich.py --alt <alt-68fd84d> --neu <Worktree> --bewertungen "C:\Users\westphal\Documents\Holzkopf\05_PRIVAT\Finanzen\SOTP-Monte-Carlo-DCF_Bewertungen"` — Expected: Bericht für alle Firmen (Stand 19.12.: 140), keine Ausnahmen; Fehler einzelner Firmen stehen im Bericht statt Abbruch.
- [ ] **Step 4: Commit** im Git von `~/Documents` (nur der Ordner `KALIBRIERUNG-2026-12/reinvestition/`; prüfen, dass `.gitignore` ihn zulässt) — `Vergleich FCFF-Reinvestition alt/neu`.

### Abschluss (Controller)

- [ ] Ganze Suite im Worktree, Ergebnis notieren.
- [ ] Review des ganzen Branches gegen Spec und Plan.
- [ ] Repo-`CLAUDE.md` (Abschnitt Bewerten/Fallen) und Memory `sotp-modell` (Bewertungskonventionen: Telko-/Flotten-/Frequenzregel auf RONIC und d) nachziehen.
- [ ] Dem Nutzer `vergleich.md` und das Review vorlegen. Merge nach `main` erst nach seiner Freigabe; `labor_bewertungen.parquet` neu rechnen entscheidet er.
