"""
Plausibility checks for a valuation (Checks 4, 5, 6, 7, 9, 11 of the research prompt).

Pure functions on ``SimulationConfig`` (+ optional results and metadata), so the
app and headless scripts show the same verdicts. Thresholds are module constants.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from domain.fade import build_fade_curve
from domain.models import RevenueGrowthMode, TerminalValueMethod
from domain.reinvestment import C_MAX, G1_MIN, terminal_capital_per_revenue
from domain.valuation import compute_fcff_vectors

OK, WARN, FAIL, INFO = "✅", "⚠️", "❌", "ℹ️"

MIN_WACC_TVG_SPREAD = 0.02      # Check 4: WACC − TV-g below 2 pp → warning
TV_EV_WARN = 0.70               # Check 5: same red line as the TV/EV section
FCFF_TOL_OK, FCFF_TOL_WARN = 0.10, 0.25   # Check 11: |model/ist − 1|
FAIR_VALUE_GAP_WARN = 0.50      # Check 9: |P50/Kurs − 1| above 50 % → explain the gap
RONIC_WACC_WARN = 3.0           # Check 7: implied return on new capital g × NOPAT / reinvestment > 3 × WACC (Telko-Diagnose 12/2026)
RONIC_CAPEX_MIN = 0.08          # … only for capital-heavy segments: asset-light growth (software, brands) may earn that


@dataclass
class Check:
    id: str
    name: str
    status: str
    detail: str


def _rep(d):
    return None if d is None else float(d.representative_value())


def _terminal_g(seg) -> float:
    """Long-run growth the engine uses for the terminal state (Gordon or fade: TV-g, else initial g)."""
    if (seg.terminal_method == TerminalValueMethod.GORDON_GROWTH
            or seg.revenue_growth_mode == RevenueGrowthMode.FADE):
        return float(seg.terminal_growth_rate.representative_value())
    return float(seg.revenue_growth.representative_value())


def _terminal_c(seg) -> float | None:
    """c_T at representative values (None without RONIC target); clipped as in the engine."""
    if seg.ronic_terminal is None:
        return None
    c_t = terminal_capital_per_revenue(
        _rep(seg.ronic_terminal), _terminal_g(seg),
        _terminal(seg, seg.ebitda_margin, seg.ebitda_margin_terminal),
        _terminal(seg, seg.da_pct_revenue, seg.da_pct_revenue_terminal),
        _terminal(seg, seg.tax_rate, seg.tax_rate_terminal))
    return max(float(c_t), 0.0)   # nach oben nicht gekappt (Endwert-Identität NOPAT·(1 − g/RONIC))


def _year1_params(seg) -> dict[str, np.ndarray]:
    """Year-1 values as the engine uses them (parameter fade already applied, c clipped to [0, max(C_MAX, c_T)])."""
    out = {}
    for p, init, term in [
        ("em", seg.ebitda_margin, seg.ebitda_margin_terminal),
        ("da", seg.da_pct_revenue, seg.da_pct_revenue_terminal),
        ("tx", seg.tax_rate, seg.tax_rate_terminal),
    ]:
        v = np.array([_rep(init)])
        if term is not None and seg.revenue_growth_mode == RevenueGrowthMode.FADE:
            v = build_fade_curve(v, np.array([_rep(term)]), seg.forecast_years, seg.fade_speed)
        out[p] = v
    c = np.array([_rep(seg.capital_per_revenue)])
    c_t = _terminal_c(seg)
    if c_t is not None and seg.revenue_growth_mode == RevenueGrowthMode.FADE:
        c = build_fade_curve(c, np.array([c_t]), seg.forecast_years, seg.fade_speed)
    out["cpr"] = np.clip(c, 0.0, max(C_MAX, c_t or 0.0))
    d = np.array([_rep(seg.maintenance_capex_pct)])
    if (seg.maintenance_capex_pct_terminal is not None and seg.ronic_terminal is not None
            and seg.revenue_growth_mode == RevenueGrowthMode.FADE):   # ohne RONIC bleibt d konstant
        d = build_fade_curve(d, np.array([_rep(seg.maintenance_capex_pct_terminal)]),
                             seg.forecast_years, seg.fade_speed)
    out["dcx"] = d
    return out


def year1_fcff(seg) -> float:
    """Deterministic year-1 FCFF from representative values (same chain as the engine)."""
    p = _year1_params(seg)
    fcff, _, _ = compute_fcff_vectors(
        seg.base_revenue, seg.forecast_years, np.array([_rep(seg.revenue_growth)]),
        p["em"], p["da"], p["tx"], p["cpr"], p["dcx"],
        growth_mode=seg.revenue_growth_mode,
        terminal_growth=np.array([_rep(seg.terminal_growth_rate)]),
        fade_speed=seg.fade_speed,
    )
    return float(fcff[0, 0])


def roic_is_artifact(seg) -> bool:
    """Implied ROIC = g × NOPAT / reinvestment is meaningless for g ≤ 0 or reinvestment ≤ 0.

    The engine computes it from the initial growth and year-1 parameters, so the
    rule uses the same inputs (representative values, year-1 c).
    """
    g = _rep(seg.revenue_growth)
    c1 = float(np.atleast_2d(_year1_params(seg)["cpr"])[0, 0])
    d1 = float(np.atleast_2d(_year1_params(seg)["dcx"])[0, 0])
    reinvest = c1 * g / (1.0 + g) + d1
    return g <= 0.0 or reinvest <= 0.0


MIN_N_BRANCHE = 30              # Check 13: fewer comparable firms in the sector → only INFO


def branch_check(segments, sektor: str | None, bench: dict[str, np.ndarray]) -> list[Check]:
    """Check 13: year-1 capital per unit of revenue growth vs. the sector's P25 (SEC panel, lower bound)."""
    out = []
    ref = bench.get(sektor) if sektor else None
    for seg in segments:
        name = f"Kapitalbedarf vs. Branche · {seg.name}"
        if ref is None or len(ref) < MIN_N_BRANCHE:
            why = "kein Sektor" if not sektor else f"Branche {sektor}: zu wenige Vergleichswerte (n < {MIN_N_BRANCHE})"
            out.append(Check("13", name, INFO, why))
            continue
        p = _year1_params(seg)
        c1 = float(np.atleast_2d(p["cpr"])[0, 0])
        d1 = float(np.atleast_2d(p["dcx"])[0, 0])
        g1 = _rep(seg.revenue_growth)
        if seg.revenue_growth_mode == RevenueGrowthMode.FADE:
            g1 = float(build_fade_curve(np.array([g1]), np.array([_rep(seg.terminal_growth_rate)]),
                                        seg.forecast_years, seg.fade_speed)[0, 0])
        if g1 < G1_MIN:
            out.append(Check("13", name, INFO, f"Wachstum im Jahr 1 {g1:.1%} < {G1_MIN:.0%}: Vergleich mit dem Panel nicht aussagekräftig"))
            continue
        c_eff = c1 + d1 * (1.0 + g1) / g1     # Panel: (Capex − D&A)/ΔUmsatz enthält auch den Dauer-Capex
        p25, p50 = np.percentile(ref, [25, 50])
        if p25 <= 0:
            out.append(Check("13", name, INFO, f"Branchenwert nicht aussagekräftig (P25 ≤ 0; Panel-D&A enthält "
                             f"Abschreibung auf Zukäufe): {sektor}, P25 {p25:.2f}, P50 {p50:.2f}, n {len(ref)}"))
            continue
        detail = (f"{sektor}: c_1 + d-Anteil {c_eff:.2f} (c_1 {c1:.2f}) vs. Branche P25 {p25:.2f} / P50 {p50:.2f} (n {len(ref)}). "
                  "Panel ohne NWC und Zukäufe: Untergrenze des Kapitalbedarfs")
        out.append(Check("13", name, WARN if c_eff < p25 else OK, detail))
    return out


def _terminal(seg, base, term):
    return _rep(term) if term is not None else _rep(base)


def config_checks(segments) -> list[Check]:
    """Checks that need only the segment inputs (also usable before a run)."""
    out = []
    for seg in segments:
        wacc = _rep(seg.wacc)
        g = _rep(seg.terminal_growth_rate)
        if seg.terminal_method == TerminalValueMethod.GORDON_GROWTH:
            spread = wacc - g
            st = FAIL if spread <= 0 else (WARN if spread < MIN_WACC_TVG_SPREAD else OK)
            out.append(Check("4", f"TV-g ≪ WACC · {seg.name}", st,
                             f"TV-g {g:.1%} vs. WACC {wacc:.1%} (Abstand {spread * 100:.1f} pp, "
                             f"Warnung unter {MIN_WACC_TVG_SPREAD * 100:.0f} pp)"))
        name = f"Capex > D&A im Endwert · {seg.name}"
        da = _terminal(seg, seg.da_pct_revenue, seg.da_pct_revenue_terminal)
        d = _terminal(seg, seg.maintenance_capex_pct, seg.maintenance_capex_pct_terminal)
        g_long = _terminal_g(seg)
        nopat = ((_terminal(seg, seg.ebitda_margin, seg.ebitda_margin_terminal) - da)
                 * (1.0 - _terminal(seg, seg.tax_rate, seg.tax_rate_terminal)))
        c_t = _terminal_c(seg)
        if c_t is not None:
            ronic = _rep(seg.ronic_terminal)
        else:
            c_t = min(max(float(seg.capital_per_revenue.representative_value()), 0.0), C_MAX)
            ronic = (1.0 + g_long) * nopat / c_t if c_t > 0 and nopat > 0 else None
        capex = da + c_t * g_long / (1.0 + g_long) + d     # brutto, % Umsatz
        if g_long <= 0:
            out.append(Check("7", name, OK, f"Kein Wachstum im Endwert (g {g_long:.1%})"))
        elif ronic is not None and ronic < wacc:
            out.append(Check("7", name, WARN,
                             f"Wachstum vernichtet Wert: RONIC {ronic:.1%} < WACC {wacc:.1%} bei g {g_long:.1%}. "
                             f"Der Endwert wächst nur, wenn neues Kapital mindestens den WACC verdient"))
        elif ronic is not None and not math.isinf(ronic) and ronic > RONIC_WACC_WARN * wacc and capex >= RONIC_CAPEX_MIN:
            out.append(Check("7", name, WARN,
                             f"Brutto-Capex {capex:.1%} vs. D&A {da:.1%} bei g {g_long:.1%}: Wachstum verdient "
                             f"{ronic:.0%} auf neues Kapital (RONIC > {RONIC_WACC_WARN:g} × WACC {wacc:.1%}) trotz "
                             f"kapitalintensivem Geschäft. Begründen oder RONIC senken (Telko-Regel: RONIC = WACC)"))
        elif d < 0:
            out.append(Check("7", name, WARN,
                             f"Capex ≤ D&A: Dauer-Capex {d:.1%} < 0 bei g {g_long:.1%}: dauerhaftes Wachstum "
                             f"ohne Nettoinvestition. Dauer-Capex nicht unter 0 setzen"))
        elif ronic is None and c_t == 0:
            out.append(Check("7", name, OK, f"Hinweis: kein Wachstumskapital (c = 0), Brutto-Capex {capex:.1%} vs. D&A {da:.1%}"))
        else:
            r = f", RONIC {ronic:.1%}" if ronic is not None else ""
            out.append(Check("7", name, OK, f"Brutto-Capex {capex:.1%} vs. D&A {da:.1%}{r}"))
    return out


def result_checks(config, results, metadata: dict | None = None,
                  ist_fcff: float | None = None) -> list[Check]:
    """All checks, including those that need simulation results or actuals."""
    out = config_checks(config.segments)
    by_name = {s.name: s for s in config.segments}
    for name, tv in results.segment_tv_ev_ratios.items():
        m = float(np.median(tv))
        out.append(Check("5", f"TV/EV · {name}", WARN if m >= TV_EV_WARN else OK,
                         f"Median {m:.0%} (Warnung ab {TV_EV_WARN:.0%}; Kennzahl ist auf 100 % gekappt)"))
    for name, p in results.segment_prob_value_destruction.items():
        seg = by_name.get(name)
        if p > 0.5 and seg is not None and roic_is_artifact(seg):  # only where a warning would fire
            out.append(Check("6", f"ROIC vs. WACC · {name}", INFO,
                             f"P(ROIC < WACC) {p:.0%} ist ein Formelartefakt: Wachstum oder "
                             f"Reinvestition ≤ 0, Implied ROIC = g × NOPAT / Reinvestition ist dann nicht aussagekräftig"))
        else:
            out.append(Check("6", f"ROIC vs. WACC · {name}", WARN if p > 0.5 else OK,
                             f"P(ROIC < WACC) {p:.0%}"))

    kurs = (metadata or {}).get("kurs_bei_recherche")
    if kurs:
        p50 = float(np.median(results.price_per_share))
        gap = p50 / float(kurs) - 1.0
        out.append(Check("9", "Fair Value vs. Kurs", WARN if abs(gap) > FAIR_VALUE_GAP_WARN else OK,
                         f"P50 {p50:,.2f} vs. Kurs {float(kurs):,.2f} ({gap:+.0%}). "
                         + ("Lücke erklären (Reverse DCF, Annahmen gegen Evidenz)" if abs(gap) > FAIR_VALUE_GAP_WARN else "")))

    model = (sum(year1_fcff(s) * s.ownership_share for s in config.segments)
             - config.corporate_bridge.annual_corporate_costs)
    if ist_fcff:
        dev = model / ist_fcff - 1.0
        st = OK if abs(dev) <= FCFF_TOL_OK else (WARN if abs(dev) <= FCFF_TOL_WARN else FAIL)
        out.append(Check("11", "Jahr-1-FCFF vs. Ist", st,
                         f"Modell {model:,.0f} vs. Ist {ist_fcff:,.0f} ({dev:+.0%})"))
    else:
        out.append(Check("11", "Jahr-1-FCFF vs. Ist", INFO,
                         f"Modell {model:,.0f} (Segmente anteilig − Holdingkosten). Ist-Wert eintragen, um zu vergleichen"))
    return out


# ── Check 12 (v3): Innensicht gegen Außensicht (Basisraten) ──────────────────────────────────
BASE_PCTL_WARN = (0.10, 0.90)   # Modell-Median außerhalb ⇒ nur wenige ähnliche Firmen haben das geschafft
BASE_WIDTH_WARN = 3.0           # Basisrate > 3× breiter als das Modell ⇒ Bänder zu eng


def base_rate_checks(cmp: dict) -> list[Check]:
    """Check 12 aus application.base_rate_service.compare(): Lage und Breite gegen die Basisrate."""
    out = []
    for key, label in (("wachstum_5j", "Umsatz-CAGR 5 J."), ("marge_4j", "Margenänderung J1→J5")):
        c = cmp.get(key)
        if not c:
            continue
        p, w = c["perzentil_modell_median"], c["breite_basis_zu_modell"]
        lo, hi = BASE_PCTL_WARN
        bed = ", ".join(f"{k}={v}" for k, v in c["bedingungen"].items()) or "ohne Bedingung"
        out.append(Check("12", f"Basisrate Lage · {label}", OK if lo <= p <= hi else WARN,
                         f"Modell-Median auf Perzentil {p:.0%} der Basisrate (n {c['basis']['n']}, {bed})"
                         + ("" if lo <= p <= hi else "; nur wenige ähnliche Firmen haben das erreicht ⇒ begründen")))
        out.append(Check("12", f"Basisrate Breite · {label}", OK if w <= BASE_WIDTH_WARN else WARN,
                         f"Basisrate P5–P95 {w:.1f}× so breit wie das Modell"
                         + ("" if w <= BASE_WIDTH_WARN else " ⇒ Bänder zu eng (ehrliche Unsicherheit, v3 Phase 3)")))
    return out
