"""
Core Financial Valuation Logic – Vectorised FCFF-based DCF.

Every function operates on **numpy arrays** so that the entire
Monte-Carlo simulation runs without Python-level loops.
"""
from __future__ import annotations

import numpy as np

from domain.models import RevenueGrowthMode, TerminalValueMethod


# ═══════════════════════════════════════════════════════════════════════════
# FCFF schedule
# ═══════════════════════════════════════════════════════════════════════════

def compute_fcff_vectors(
    base_revenue: float,
    forecast_years: int,
    revenue_growth: np.ndarray,          # (n,)
    ebitda_margin: np.ndarray,           # (n,) or (n, T)
    da_pct_revenue: np.ndarray,          # (n,) or (n, T)
    tax_rate: np.ndarray,                # (n,) or (n, T)
    capex_pct_revenue: np.ndarray,       # (n,) or (n, T)
    nwc_pct_delta_revenue: np.ndarray,   # (n,) or (n, T)
    *,
    growth_mode: RevenueGrowthMode = RevenueGrowthMode.CONSTANT,
    terminal_growth: np.ndarray | None = None,
    fade_speed: float = 0.5,
    g_shock: np.ndarray | None = None,
    m_shock: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute the full FCFF schedule for a single segment.

    Parameters
    ----------
    base_revenue : float
        Year-0 revenue (the starting point).
    forecast_years : int
        Number of explicit forecast years (T).
    revenue_growth : (n,) array
        One sampled value per simulation (initial when fade active).
    ebitda_margin … nwc_pct_delta_revenue : (n,) or (n, T) arrays
        One sampled value per simulation OR a full time-varying path
        when the parameter fade model is active (Phase 3).
    growth_mode : RevenueGrowthMode
        CONSTANT – same g every year (original behaviour).
        FADE     – g decays exponentially from initial to terminal growth:
                   g_t = g_terminal + (g_initial - g_terminal) * exp(-λ * t)
    terminal_growth : (n,) array, optional
        Terminal growth rate – used as the long-run target in FADE mode.
    fade_speed : float
        λ parameter controlling how fast g converges (higher = faster).
    g_shock, m_shock : (n, T) arrays, optional
        Cash-flow shocks of the factor model (domain/factor_model.py): log-growth shocks
        (revenue_t ×= exp(Σ_{k≤t} s_k)) and additive EBITDA-margin shocks.  None = unchanged.

    Returns
    -------
    fcff    : (n, T) – Free Cash Flow to Firm per year
    ebitda  : (n, T) – EBITDA per year
    revenue : (n, T) – Revenue per year
    """
    n = revenue_growth.shape[0]
    years = np.arange(1, forecast_years + 1, dtype=np.float64)  # [1 … T]

    # ── Helper: broadcast (n,) → (n, T) or keep (n, T) as-is ─────────
    def _bcast(arr: np.ndarray) -> np.ndarray:
        if arr.ndim == 1:
            return arr[:, None] * np.ones((1, forecast_years))
        return arr

    if growth_mode == RevenueGrowthMode.FADE and terminal_growth is not None:
        # Fade model: g_t = g_term + (g_init - g_term) * exp(-λ * t)
        # revenue_growth = initial growth (g_0), terminal_growth = long-run g
        g_init = revenue_growth[:, None]                     # (n, 1)
        g_term = terminal_growth[:, None]                    # (n, 1)
        decay = np.exp(-fade_speed * years[None, :])         # (1, T)
        g_t = g_term + (g_init - g_term) * decay             # (n, T)

        # Build revenue year by year using compounding with varying g
        revenue = np.empty((n, forecast_years), dtype=np.float64)
        revenue[:, 0] = base_revenue * (1.0 + g_t[:, 0])
        for t in range(1, forecast_years):
            revenue[:, t] = revenue[:, t - 1] * (1.0 + g_t[:, t])
    else:
        # Original constant-growth model
        revenue = base_revenue * np.power(
            (1.0 + revenue_growth)[:, None],
            years[None, :],
        )

    if g_shock is not None:
        revenue = revenue * np.exp(np.cumsum(g_shock, axis=1))

    # Broadcast each margin / ratio parameter (supports 1-D and 2-D)
    em   = _bcast(ebitda_margin)          # (n, T)
    if m_shock is not None:
        em = em + m_shock
    da_r = _bcast(da_pct_revenue)         # (n, T)
    tx_r = _bcast(tax_rate)               # (n, T)
    cx_r = _bcast(capex_pct_revenue)      # (n, T)
    nw_r = _bcast(nwc_pct_delta_revenue)  # (n, T)

    ebitda = revenue * em
    da     = revenue * da_r
    ebit   = ebitda - da

    # Taxes only on positive EBIT
    taxes  = np.maximum(ebit, 0.0) * tx_r
    nopat  = ebit - taxes

    capex  = revenue * cx_r

    # Change in net working capital
    prev_rev = np.empty_like(revenue)
    prev_rev[:, 0]  = base_revenue
    prev_rev[:, 1:] = revenue[:, :-1]
    delta_nwc = (revenue - prev_rev) * nw_r

    # FCFF = NOPAT + D&A − CAPEX − ΔNWC
    fcff = nopat + da - capex - delta_nwc

    return fcff, ebitda, revenue


# ═══════════════════════════════════════════════════════════════════════════
# Terminal value
# ═══════════════════════════════════════════════════════════════════════════

def compute_terminal_value(
    method: TerminalValueMethod,
    fcff_last: np.ndarray,      # (n,)
    ebitda_last: np.ndarray,    # (n,)
    wacc: np.ndarray,           # (n,)
    terminal_growth: np.ndarray,  # (n,)
    exit_multiple: np.ndarray,    # (n,)
) -> np.ndarray:
    """
    Terminal value vector (n,).

    Gordon Growth:  TV = FCFF_T × (1 + g) / (WACC − g)
    Exit Multiple:  TV = EBITDA_T × Multiple
    """
    if method == TerminalValueMethod.GORDON_GROWTH:
        denom = np.maximum(wacc - terminal_growth, 1e-4)
        return fcff_last * (1.0 + terminal_growth) / denom
    else:
        return ebitda_last * exit_multiple


def gordon_tv(num: np.ndarray, g: np.ndarray, r: np.ndarray,
              nopat: np.ndarray | None = None, f: float = 1.0) -> np.ndarray:
    """Gordon-Endwert num / (r − g); mit *f* < 1 Richtung wachstumsneutral gezogen (Baustein 7 B):
    TV = NOPAT/r + f · (num/(r − g) − NOPAT/r). f = 0: Wachstum erzeugt keinen Wert (Rendite auf neues
    Kapital = r), wirkt also auch, wenn der Endwert durch Investitionen unter r Wert vernichtet."""
    tv = num / np.maximum(r - g, 1e-4)
    if f == 1.0 or nopat is None:
        return tv
    neutral = nopat / np.maximum(r, 1e-4)
    return neutral + f * (tv - neutral)


# Keys of the faded value drivers, as used by ``terminal_params``.
STEADY_STATE_KEYS = (
    "ebitda_margin", "da_pct_revenue", "tax_rate",
    "capex_pct_revenue", "nwc_pct_delta_revenue",
)


def steady_state_fcff(
    revenue_last: np.ndarray,      # (n,) revenue in year T
    terminal_growth: np.ndarray,   # (n,)
    params: dict[str, np.ndarray],  # STEADY_STATE_KEYS → (n,)
) -> np.ndarray:
    """FCFF of year T+1 at steady-state parameters.

    Uses the same FCFF chain as ``compute_fcff_vectors`` with revenue
    growing at the terminal rate, so the terminal value reflects the
    long-run targets instead of whatever the fade path reached in year T.
    """
    rev_next = revenue_last * (1.0 + terminal_growth)
    ebit = rev_next * (params["ebitda_margin"] - params["da_pct_revenue"])
    nopat = ebit - np.maximum(ebit, 0.0) * params["tax_rate"]
    capex = rev_next * params["capex_pct_revenue"]
    delta_nwc = (rev_next - revenue_last) * params["nwc_pct_delta_revenue"]
    return nopat + rev_next * params["da_pct_revenue"] - capex - delta_nwc


# ═══════════════════════════════════════════════════════════════════════════
# Segment enterprise value
# ═══════════════════════════════════════════════════════════════════════════

def compute_segment_ev(
    base_revenue: float,
    forecast_years: int,
    revenue_growth: np.ndarray,
    ebitda_margin: np.ndarray,
    da_pct_revenue: np.ndarray,
    tax_rate: np.ndarray,
    capex_pct_revenue: np.ndarray,
    nwc_pct_delta_revenue: np.ndarray,
    wacc: np.ndarray,
    terminal_method: TerminalValueMethod,
    terminal_growth: np.ndarray,
    exit_multiple: np.ndarray,
    *,
    growth_mode: RevenueGrowthMode = RevenueGrowthMode.CONSTANT,
    fade_speed: float = 0.5,
    mid_year_convention: bool = True,
    decompose: bool = False,
    terminal_params: dict[str, np.ndarray] | None = None,
    g_shock: np.ndarray | None = None,
    m_shock: np.ndarray | None = None,
    m_phi: float = 1.0,
    tv_f: float = 1.0,
) -> "np.ndarray | SegmentEVDetail":
    """
    Full DCF valuation for a single segment.

    Parameters
    ----------
    terminal_params : dict, optional
        Sampled long-run targets of the parameter fade (subset of
        ``STEADY_STATE_KEYS`` → (n,)).  When given and the method is
        Gordon Growth, TV = FCFF_{T+1} / (WACC − g) with FCFF_{T+1} at
        these targets (missing keys use the year-T value).  Without it
        the TV is FCFF_T · (1 + g) / (WACC − g) as before.
    tv_f : float
        Share of the growth value kept in a Gordon TV (``gordon_tv``); 1 = plain Gordon.
    mid_year_convention : bool
        If True, FCFFs are discounted at t−0.5 (cash flows assumed at
        mid-year).  The terminal value is always discounted at end of
        year T regardless of this setting.
    decompose : bool
        If True, return a :class:`SegmentEVDetail` with ``pv_fcff`` and
        ``pv_tv`` split out.  Default False keeps backward compatibility.
    g_shock, m_shock, m_phi :
        Factor-model shocks (see ``compute_fcff_vectors``).  The margin shock of year T decays
        with persistence *m_phi* after the forecast; the TV carries its PV-equivalent constant share
        φ·r'/(1 + r' − φ) with r' = WACC − g (φ = 1 ⇒ fully, φ = 0 ⇒ not at all).

    Returns
    -------
    ev : (n,) array  OR  :class:`SegmentEVDetail`  (when *decompose=True*).
    """
    from domain.models import SegmentEVDetail  # avoid circular at module level

    fcff, ebitda, revenue = compute_fcff_vectors(
        base_revenue, forecast_years,
        revenue_growth, ebitda_margin, da_pct_revenue,
        tax_rate, capex_pct_revenue, nwc_pct_delta_revenue,
        growth_mode=growth_mode,
        terminal_growth=terminal_growth,
        fade_speed=fade_speed,
        g_shock=g_shock,
        m_shock=m_shock,
    )

    # Share of the year-T margin shock that is NOT carried into the terminal value
    tv_cut = 0.0
    if m_shock is not None:
        r_ = np.maximum(wacc - terminal_growth, 1e-4)
        tv_cut = (1.0 - m_phi * r_ / (1.0 + r_ - m_phi)) * m_shock[:, -1]   # (n,) margin points

    years = np.arange(1, forecast_years + 1, dtype=np.float64)
    # Mid-year convention: discount FCFFs at t−0.5 (standard practice)
    discount_exp = years - 0.5 if mid_year_convention else years
    discount = 1.0 / np.power(
        (1.0 + wacc)[:, None],
        discount_exp[None, :],
    )

    pv_fcff = np.sum(fcff * discount, axis=1)           # (n,)

    if terminal_params and terminal_method == TerminalValueMethod.GORDON_GROWTH:
        def _last(arr: np.ndarray) -> np.ndarray:
            return arr[:, -1] if arr.ndim == 2 else arr

        year_t = dict(zip(STEADY_STATE_KEYS, (
            ebitda_margin, da_pct_revenue, tax_rate,
            capex_pct_revenue, nwc_pct_delta_revenue,
        )))
        params = {k: terminal_params.get(k, _last(v)) for k, v in year_t.items()}
        if m_shock is not None:
            params["ebitda_margin"] = params["ebitda_margin"] + m_shock[:, -1] - tv_cut
        fcff_next = steady_state_fcff(revenue[:, -1], terminal_growth, params)
        ebit_n = revenue[:, -1] * (1.0 + terminal_growth) * (params["ebitda_margin"] - params["da_pct_revenue"])
        nopat_next = ebit_n - np.maximum(ebit_n, 0.0) * params["tax_rate"]
        tv = gordon_tv(fcff_next, terminal_growth, wacc, nopat_next, tv_f)
        tv_num, tv_abs = fcff_next, None
    else:
        cut = tv_cut * revenue[:, -1]                                      # EBITDA not carried
        tax_t = tax_rate[:, -1] if tax_rate.ndim == 2 else tax_rate
        fcff_t = fcff[:, -1] - cut * (1.0 - tax_t)
        tv = compute_terminal_value(
            terminal_method,
            fcff_t,
            ebitda[:, -1] - cut,
            wacc,
            terminal_growth,
            exit_multiple,
        )
        gordon = terminal_method == TerminalValueMethod.GORDON_GROWTH
        tv_num = fcff_t * (1.0 + terminal_growth) if gordon else None
        tv_abs = None if gordon else tv
        nopat_next = None
        if gordon and tv_f != 1.0:
            da_t = da_pct_revenue[:, -1] if da_pct_revenue.ndim == 2 else da_pct_revenue
            ebit_t = ebitda[:, -1] - cut - revenue[:, -1] * da_t
            nopat_next = (ebit_t - np.maximum(ebit_t, 0.0) * tax_t) * (1.0 + terminal_growth)
            tv = gordon_tv(tv_num, terminal_growth, wacc, nopat_next, tv_f)
    # Terminal value is always discounted at end of year T
    pv_tv = tv / np.power(1.0 + wacc, float(forecast_years))   # (n,)

    if decompose:
        return SegmentEVDetail(
            ev=pv_fcff + pv_tv,
            pv_fcff=pv_fcff,
            pv_tv=pv_tv,
            fcff=fcff,
            revenue=revenue,
            ebitda=ebitda,
            tv_num=tv_num,
            tv_g=np.broadcast_to(terminal_growth, pv_fcff.shape) if tv_num is not None else None,
            tv_abs=tv_abs,
            tv_nopat=nopat_next,
            tv_f=tv_f,
            forecast_years=forecast_years,
            mid_year=mid_year_convention,
            base_revenue=float(base_revenue),
        )
    return pv_fcff + pv_tv


# ═══════════════════════════════════════════════════════════════════════════
# Corporate costs present value  (perpetuity approach)
# ═══════════════════════════════════════════════════════════════════════════

def compute_corporate_costs_pv(
    annual_costs: np.ndarray | float,
    discount_rate: np.ndarray,   # (n,)
) -> np.ndarray:
    """PV of perpetual corporate holding costs:  annual_costs / r.

    ``annual_costs`` may be a scalar (backward-compatible) or an (n,) array
    when modelled stochastically.
    """
    safe_rate = np.maximum(discount_rate, 1e-4)
    return np.asarray(annual_costs) / safe_rate
