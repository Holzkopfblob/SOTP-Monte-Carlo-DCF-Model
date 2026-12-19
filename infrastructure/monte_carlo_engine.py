"""
Vectorised Monte-Carlo Simulation Engine.

Orchestrates sampling of stochastic parameters and segment-level
DCF calculations.  The entire hot-path is **numpy-vectorised** –
no Python-level iteration over simulations.
"""
from __future__ import annotations


import numpy as np
from scipy import stats as sp_stats
from scipy.stats import qmc

from domain.distributions import create_distribution
from domain.fade import build_fade_curve
from domain.reinvestment import C_MAX, RONIC_MIN, terminal_capital_per_revenue
from domain.models import (
    DistributionType,
    RevenueGrowthMode,
    SamplingMethod,
    SegmentConfig,
    SimulationConfig,
    SimulationResults,
    TerminalValueMethod,
)
from domain.valuation import compute_corporate_costs_pv, compute_segment_ev
from domain.valuation_metrics import (
    economic_profit,
    implied_roic,
    prob_value_destruction,
    reinvestment_rate,
    tv_ev_ratio,
    valuation_quality_score,
)


class MonteCarloEngine:
    """Runs the full SOTP Monte-Carlo DCF simulation."""

    def __init__(self, config: SimulationConfig, shocks: dict | None = None, diagnostics: bool = True) -> None:
        """*shocks*: optional cash-flow shocks of the factor model for the whole firm
        ({"g", "m": (n, T_max), "m_phi": float}, domain/factor_model.draw_shocks), applied to every
        segment (sliced to its forecast years).  Drawn outside, so ``self.rng`` streams stay unchanged."""
        self.config = config
        self.rng = np.random.default_rng(config.random_seed)
        self.shocks = shocks
        self.diagnostics = diagnostics   # False: Qualitätskennzahl und Konvergenz auslassen (Portfolio, ~⅓ der Laufzeit)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self) -> SimulationResults:
        """Execute the simulation and return structured results."""
        n = self.config.n_simulations
        self._cashflows, self._bridge_samples = {}, {}

        # Phase 1: Sample & compute segment EVs
        segment_evs, segment_tv_ev, segment_roic, segment_reinvest, \
            segment_ep, segment_pvd, input_samples = self._compute_segment_evs(n)

        # Phase 2: Equity bridge aggregation
        total_ev, equity_values, price_per_share, base_seg, bridge_bases = \
            self._compute_equity_bridge(segment_evs, input_samples, n)

        if self.diagnostics:
            # Phase 3: Quality metrics
            q_score, weighted_tv_ev, ci_width_pct, sensitivities = \
                self._compute_quality_metrics(
                    segment_tv_ev, segment_evs, total_ev, equity_values, input_samples,
                )

            # Phase 4: Convergence diagnostics (mean + percentiles)
            conv_idx, conv_mean, conv_lo, conv_hi, conv_p5, conv_p50, conv_p95 = \
                self._compute_convergence_full(equity_values)
        else:
            q_score = 0.0
            conv_idx, conv_mean, conv_lo, conv_hi, conv_p5, conv_p50, conv_p95 = (np.array([]),) * 7

        # Phase 5: Tail risk
        from domain.statistics import compute_tail_risk
        tail = compute_tail_risk(equity_values)

        return SimulationResults(
            equity_values=equity_values,
            total_ev=total_ev,
            segment_evs=segment_evs,
            pv_corporate_costs=bridge_bases["pv_corp"],
            input_samples=input_samples,
            base_segment_evs=base_seg,
            base_corporate_costs_pv=bridge_bases["base_corporate_costs_pv"],
            base_net_debt=bridge_bases["base_net_debt"],
            base_equity_value=bridge_bases["base_equity_value"],
            base_minority_interests=bridge_bases["base_minority_interests"],
            base_pension_liabilities=bridge_bases["base_pension_liabilities"],
            base_non_operating_assets=bridge_bases["base_non_operating_assets"],
            base_associate_investments=bridge_bases["base_associate_investments"],
            base_minimum_cash=bridge_bases["base_minimum_cash"],
            base_subsidiary_minorities=bridge_bases["base_subsidiary_minorities"],
            segment_ownership=bridge_bases["segment_ownership"],
            price_per_share=price_per_share,
            segment_cashflows=self._cashflows,
            bridge_samples=self._bridge_samples,
            n_simulations=n,
            convergence_indices=conv_idx,
            convergence_means=conv_mean,
            convergence_ci_low=conv_lo,
            convergence_ci_high=conv_hi,
            convergence_p5=conv_p5,
            convergence_p50=conv_p50,
            convergence_p95=conv_p95,
            segment_tv_ev_ratios=segment_tv_ev,
            segment_implied_roic=segment_roic,
            segment_reinvest_rates=segment_reinvest,
            segment_economic_profit=segment_ep,
            segment_prob_value_destruction=segment_pvd,
            quality_score=q_score,
            equity_var_5=tail["var"],
            equity_cvar_5=tail["cvar"],
            equity_tail_ratio=tail["tail_ratio"],
        )

    # ------------------------------------------------------------------
    # Sub-methods (split from run() for readability)
    # ------------------------------------------------------------------

    def _compute_segment_evs(self, n: int):
        """Sample parameters and compute per-segment EVs."""
        segment_evs: dict[str, np.ndarray] = {}
        segment_tv_ev: dict[str, np.ndarray] = {}
        segment_roic: dict[str, np.ndarray] = {}
        segment_reinvest: dict[str, np.ndarray] = {}
        segment_ep: dict[str, np.ndarray] = {}
        segment_pvd: dict[str, float] = {}
        input_samples: dict[str, np.ndarray] = {}

        corr = self.config.segment_correlation
        if corr is not None and len(self.config.segments) > 1:
            corr_mat = np.asarray(corr, dtype=np.float64)
            all_samples = self._sample_all_segments_correlated(
                self.config.segments, corr_mat, n,
            )
        else:
            all_samples = [
                self._sample_segment(seg, n) for seg in self.config.segments
            ]

        for seg, samples in zip(self.config.segments, all_samples):
            terminals = samples.pop(self._TERMINALS_KEY, {})
            for pname, arr in samples.items():
                if arr.ndim == 2:
                    input_samples[f"{seg.name} | {pname}"] = arr[:, 0]
                else:
                    input_samples[f"{seg.name} | {pname}"] = arr

            detail = compute_segment_ev(
                base_revenue=seg.base_revenue,
                forecast_years=seg.forecast_years,
                revenue_growth=samples["Umsatzwachstum"],
                ebitda_margin=samples["EBITDA-Marge"],
                da_pct_revenue=samples["D&A (% Umsatz)"],
                tax_rate=samples["Steuersatz"],
                capital_per_revenue=samples["Kapital je Mehrumsatz"],
                maintenance_capex_pct=samples["Dauer-Capex (% Umsatz)"],
                wacc=samples["WACC"],
                terminal_method=seg.terminal_method,
                terminal_growth=samples.get("TV-Wachstum", np.zeros(n)),
                exit_multiple=samples.get("Exit-Multiple", np.ones(n)),
                growth_mode=seg.revenue_growth_mode,
                fade_speed=seg.fade_speed,
                mid_year_convention=self.config.mid_year_convention,
                decompose=True,
                terminal_params=terminals or None,
                **self._segment_shocks(seg.forecast_years, n),
            )
            segment_evs[seg.name] = detail.ev
            self._cashflows[seg.name] = detail
            segment_tv_ev[seg.name] = tv_ev_ratio(detail.pv_tv, detail.ev)

            # Year-1 values for steady-state approximation
            def _y1(arr: np.ndarray) -> np.ndarray:
                return arr[:, 0] if arr.ndim == 2 else arr

            seg_ebitda  = _y1(samples["EBITDA-Marge"])
            seg_da      = _y1(samples["D&A (% Umsatz)"])
            seg_tax     = _y1(samples["Steuersatz"])
            seg_c       = _y1(samples["Kapital je Mehrumsatz"])
            seg_d       = _y1(samples["Dauer-Capex (% Umsatz)"])
            seg_growth  = _y1(samples["Umsatzwachstum"])
            seg_wacc    = samples["WACC"]

            seg_roic = implied_roic(
                ebitda_margin=seg_ebitda, da_pct_revenue=seg_da,
                tax_rate=seg_tax, capital_per_revenue=seg_c,
                maintenance_capex_pct=seg_d, revenue_growth=seg_growth,
            )
            segment_roic[seg.name] = seg_roic
            segment_reinvest[seg.name] = reinvestment_rate(
                capital_per_revenue=seg_c, da_pct_revenue=seg_da,
                maintenance_capex_pct=seg_d, revenue_growth=seg_growth,
                ebitda_margin=seg_ebitda, tax_rate=seg_tax,
            )

            # Economic Profit
            rev_y1 = seg.base_revenue * (1.0 + seg_growth)
            segment_ep[seg.name] = economic_profit(
                revenue=rev_y1, ebitda_margin=seg_ebitda,
                da_pct_revenue=seg_da, tax_rate=seg_tax,
                capital_per_revenue=seg_c,
                maintenance_capex_pct=seg_d,
                revenue_growth=seg_growth, wacc=seg_wacc,
            )
            segment_pvd[seg.name] = prob_value_destruction(seg_roic, seg_wacc)

        return (segment_evs, segment_tv_ev, segment_roic, segment_reinvest,
                segment_ep, segment_pvd, input_samples)

    def _segment_shocks(self, T: int, n: int) -> dict:
        if self.shocks is None:
            return {}
        g, m = self.shocks["g"], self.shocks["m"]
        if g.shape[0] != n or g.shape[1] < T:
            raise ValueError(f"Schocks {g.shape} passen nicht zu n = {n}, T = {T}")
        return {"g_shock": g[:, :T], "m_shock": m[:, :T], "m_phi": self.shocks["m_phi"]}

    def _compute_equity_bridge(self, segment_evs, input_samples, n):
        """Aggregate segment EVs through the corporate bridge to equity."""
        segs = {s.name: s for s in self.config.segments}
        share = {k: float(segs[k].ownership_share) if k in segs else 1.0 for k in segment_evs}
        # Attributable EV: q · EV (q = 1.0 leaves the array bit-identical)
        total_ev = np.sum(
            np.column_stack([share[k] * v for k, v in segment_evs.items()]), axis=1
        )

        bridge = self.config.corporate_bridge

        corp_costs_arr = self._sample_bridge_param(
            bridge.stochastic_corporate_costs, bridge.annual_corporate_costs, n)
        corp_disc_arr = self._sample_bridge_param(
            bridge.stochastic_corporate_cost_discount_rate,
            bridge.corporate_cost_discount_rate, n)
        net_debt_arr = self._sample_bridge_param(
            bridge.stochastic_net_debt, bridge.net_debt, n)
        shares_arr = self._sample_bridge_param(
            bridge.stochastic_shares, bridge.shares_outstanding, n)
        shares_arr = np.maximum(shares_arr, 1e-6)

        minority_arr = self._sample_bridge_param(
            bridge.stochastic_minority_interests, bridge.minority_interests, n)
        pension_arr = self._sample_bridge_param(
            bridge.stochastic_pension_liabilities, bridge.pension_liabilities, n)
        non_op_arr = self._sample_bridge_param(
            bridge.stochastic_non_operating_assets, bridge.non_operating_assets, n)
        associates_arr = self._sample_bridge_param(
            bridge.stochastic_associate_investments, bridge.associate_investments, n)

        # Subsidiary net debt – drawn after all bridge items, fixed values use no
        # random numbers, so configs without subsidiaries keep their stream.
        outside_nd = np.zeros(n)
        outside_equity = np.zeros(n)
        for k, ev in segment_evs.items():
            seg = segs.get(k)
            if seg is None or share[k] == 1.0:
                continue
            d = seg.subsidiary_net_debt
            nd = self._sample_bridge_param(None if d.dist_type == DistributionType.FIXED else d,
                                           d.fixed_value, n)
            if d.dist_type != DistributionType.FIXED:
                input_samples[f"{k} | Nettoschulden Tochter"] = nd
            outside_nd += (1.0 - share[k]) * nd
            outside_equity += (1.0 - share[k]) * (ev - nd)

        # Mindestkasse zuletzt ziehen: ein neues Feld verschiebt die Zufallsfolge der übrigen Posten nicht
        mk_arr = self._sample_bridge_param(bridge.stochastic_minimum_cash, bridge.minimum_cash, n)

        # Track stochastic bridge inputs for sensitivity
        if bridge.stochastic_corporate_costs is not None:
            input_samples["Bridge | Holdingkosten"] = corp_costs_arr
        if bridge.stochastic_corporate_cost_discount_rate is not None:
            input_samples["Bridge | Diskontierung Holding"] = corp_disc_arr
        if bridge.stochastic_net_debt is not None:
            input_samples["Bridge | Nettoverschuldung"] = net_debt_arr
        if bridge.stochastic_shares is not None:
            input_samples["Bridge | Aktien"] = shares_arr
        if bridge.stochastic_minority_interests is not None:
            input_samples["Bridge | Minderheitsanteile"] = minority_arr
        if bridge.stochastic_pension_liabilities is not None:
            input_samples["Bridge | Pensionsrückstellungen"] = pension_arr
        if bridge.stochastic_non_operating_assets is not None:
            input_samples["Bridge | Nicht-operative Assets"] = non_op_arr
        if bridge.stochastic_associate_investments is not None:
            input_samples["Bridge | Beteiligungen"] = associates_arr
        if bridge.stochastic_minimum_cash is not None:
            input_samples["Bridge | Mindestkasse"] = mk_arr

        # holding costs grow with the business: revenue-weighted TV-g of the segments
        holding_g = np.average([d.tv_g if d.tv_g is not None else np.zeros(n)
                                for d in self._cashflows.values()], axis=0,
                               weights=[d.base_revenue for d in self._cashflows.values()])
        pv_corp = compute_corporate_costs_pv(corp_costs_arr, corp_disc_arr, holding_g,
                                             self.config.mid_year_convention)

        equity_values = (
            total_ev - pv_corp - (net_debt_arr - outside_nd) - mk_arr - minority_arr - pension_arr
            + non_op_arr + associates_arr
        )
        price_per_share = equity_values / shares_arr
        self._bridge_samples = {
            "holdingkosten": np.broadcast_to(corp_costs_arr, (n,)),
            "nettoschulden": net_debt_arr - outside_nd, "minderheiten": minority_arr, "pensionen": pension_arr,
            "nicht_operativ": non_op_arr, "beteiligungen": associates_arr, "aktien": shares_arr,
            "mindestkasse": np.broadcast_to(mk_arr, (n,)),
            "diskont_holding": np.broadcast_to(corp_disc_arr, (n,)),
            "holding_g": holding_g, "mid_year": self.config.mid_year_convention,
        }

        base_seg = {k: float(np.mean(v)) for k, v in segment_evs.items()}

        bridge_bases = {
            "pv_corp": pv_corp,
            "base_corporate_costs_pv": float(np.mean(pv_corp)),
            "base_net_debt": float(np.mean(net_debt_arr)),
            "base_equity_value": float(np.mean(equity_values)),
            "base_minority_interests": float(np.mean(minority_arr)),
            "base_pension_liabilities": float(np.mean(pension_arr)),
            "base_non_operating_assets": float(np.mean(non_op_arr)),
            "base_associate_investments": float(np.mean(associates_arr)),
            "base_minimum_cash": float(np.mean(mk_arr)),
            "base_subsidiary_minorities": float(np.mean(outside_equity)),
            "segment_ownership": share,
        }

        return total_ev, equity_values, price_per_share, base_seg, bridge_bases

    def _compute_quality_metrics(self, segment_tv_ev, segment_evs,
                                  total_ev, equity_values, input_samples):
        """Compute composite quality score."""
        total_mean_ev = float(np.mean(total_ev))
        if total_mean_ev > 1e-6:
            weighted_tv_ev = sum(
                float(np.mean(segment_tv_ev[s])) * float(np.mean(segment_evs[s]))
                for s in segment_evs
            ) / total_mean_ev
        else:
            weighted_tv_ev = 0.0

        # Quick convergence CI for quality score
        n = len(equity_values)
        m = float(np.mean(equity_values))
        s = float(np.std(equity_values))
        ci_width = 2 * 1.96 * s / np.sqrt(max(n, 1))
        ci_width_pct = (ci_width / abs(m) * 100) if abs(m) > 0 else 0.0

        from domain.statistics import compute_sensitivity as _compute_sens
        sensitivities = _compute_sens(equity_values, input_samples)

        q_score = valuation_quality_score(
            mean_tv_ev=weighted_tv_ev,
            ci_width_pct=ci_width_pct,
            correlations=sensitivities,
            equity_mean=m,
            equity_std=s,
        )
        return q_score, weighted_tv_ev, ci_width_pct, sensitivities

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _sample_bridge_param(
        self,
        dist_config,
        scalar_fallback: float,
        n: int,
    ) -> np.ndarray:
        """Sample a corporate bridge parameter – stochastic or deterministic."""
        if dist_config is not None:
            return create_distribution(dist_config).sample(n, self.rng)
        return np.full(n, scalar_fallback, dtype=np.float64)

    # ── Shared segment output builder (DRY) ───────────────────────────

    # Constant maps – defined once, reused by every code path.
    _LABEL_MAP = {
        "revenue_growth":        "Umsatzwachstum",
        "ebitda_margin":         "EBITDA-Marge",
        "da_pct_revenue":        "D&A (% Umsatz)",
        "tax_rate":              "Steuersatz",
        "capital_per_revenue":   "Kapital je Mehrumsatz",
        "maintenance_capex_pct": "Dauer-Capex (% Umsatz)",
        "wacc":                  "WACC",
    }

    # Internal key under which _build_segment_output passes the sampled
    # fade targets; popped before samples are used as inputs/sensitivities.
    _TERMINALS_KEY = "__terminals__"

    _FADE_KEYS = ["ebitda_margin", "da_pct_revenue", "tax_rate", "maintenance_capex_pct"]

    def _build_segment_output(
        self,
        raw: dict[str, np.ndarray],
        seg: SegmentConfig,
        n: int,
    ) -> dict[str, np.ndarray]:
        """Map raw parameter draws → labelled output dict.

        Applies parameter fade, domain guards, and terminal-value sampling.
        Shared by both ``_sample_segment`` and ``_sample_all_segments_correlated``
        to avoid duplicating ~30 lines of post-processing logic.
        """
        fade_terminals = {
            "ebitda_margin":         seg.ebitda_margin_terminal,
            "da_pct_revenue":        seg.da_pct_revenue_terminal,
            "tax_rate":              seg.tax_rate_terminal,
            "maintenance_capex_pct": seg.maintenance_capex_pct_terminal,
        }

        s: dict[str, np.ndarray] = {}
        s["Umsatzwachstum"] = raw["revenue_growth"]

        # Terminal draws are kept for the steady-state terminal value.
        # Sampling order is unchanged (one draw per faded parameter).
        terminals: dict[str, np.ndarray] = {}
        for pkey in self._FADE_KEYS:
            term_cfg = fade_terminals[pkey]
            if term_cfg is None:
                s[self._LABEL_MAP[pkey]] = raw[pkey]  # (n,) – constant across years
                continue
            terminal = create_distribution(term_cfg).sample(n, self.rng)
            terminals[pkey] = terminal
            if pkey == "maintenance_capex_pct" and seg.ronic_terminal is None:
                s[self._LABEL_MAP[pkey]] = raw[pkey]   # ohne Parameter-Fade: d konstant, d_T nur im Endwert
                continue
            s[self._LABEL_MAP[pkey]] = build_fade_curve(
                raw[pkey], terminal, seg.forecast_years, seg.fade_speed,
            )  # (n, T)
        s[self._TERMINALS_KEY] = terminals

        s["WACC"] = np.maximum(raw["wacc"], 0.005)

        if seg.terminal_method == TerminalValueMethod.GORDON_GROWTH:
            s["TV-Wachstum"] = create_distribution(
                seg.terminal_growth_rate
            ).sample(n, self.rng)
            s["TV-Wachstum"] = np.minimum(s["TV-Wachstum"], s["WACC"] - 0.005)
        else:
            s["Exit-Multiple"] = create_distribution(
                seg.exit_multiple
            ).sample(n, self.rng)
            s["Exit-Multiple"] = np.maximum(s["Exit-Multiple"], 0.1)

        # Reinvestition: c fadet (mit RONIC) auf c_T = (1+g)·NOPAT/RONIC; d fadet wie em/da/tx (nicht gekappt).
        # c ist ein Fade-Startwert und darf außerhalb [0, C_MAX] liegen (Jahr 1 trifft sonst
        # nicht), also wird erst der Jahrespfad gekappt, nicht die Startwerte.
        c0 = raw["capital_per_revenue"]
        if seg.ronic_terminal is not None:
            ronic = np.maximum(create_distribution(seg.ronic_terminal).sample(n, self.rng), RONIC_MIN)
            if "TV-Wachstum" in s:
                g_t = s["TV-Wachstum"]
            else:   # Exit-Multiple: nur der Fade-Pfad von c braucht g
                g_t = create_distribution(seg.terminal_growth_rate).sample(n, self.rng)
            c_t = np.maximum(terminal_capital_per_revenue(
                ronic, g_t,
                terminals.get("ebitda_margin", raw["ebitda_margin"]),
                terminals.get("da_pct_revenue", raw["da_pct_revenue"]),
                terminals.get("tax_rate", raw["tax_rate"]),
            ), 0.0)   # c_T nach oben nicht gekappt (TV-Identität)
            terminals["capital_per_revenue"] = c_t
            c_path = build_fade_curve(c0, c_t, seg.forecast_years, seg.fade_speed)
            c_cap = np.maximum(C_MAX, c_t)[:, None]   # je Pfad: [0, max(C_MAX, c_T)]
        else:
            c_path, c_cap = c0, C_MAX
        s[self._LABEL_MAP["capital_per_revenue"]] = np.clip(c_path, 0.0, c_cap)
        terminals.setdefault("maintenance_capex_pct", raw["maintenance_capex_pct"])

        return s

    # ── Segment sampling ──────────────────────────────────────────────

    # Order of the 7 core value-driver parameters used by the
    # intra-segment Gaussian copula.  Must match the 7×7 matrix layout
    # in ``SegmentConfig.intra_param_correlation``.
    _INTRA_PARAM_ORDER = [
        "revenue_growth", "ebitda_margin", "da_pct_revenue",
        "tax_rate", "capital_per_revenue", "maintenance_capex_pct", "wacc",
    ]

    # ── Variance-reduction helpers ────────────────────────────────────

    def _uniform_samples(self, d: int, n: int) -> np.ndarray:
        """Generate (d, n) uniform [0, 1] samples.

        Respects ``self.config.sampling_method``:
        - PSEUDO_RANDOM: standard RNG draws
        - SOBOL: quasi-random low-discrepancy Sobol sequence
        """
        method = self.config.sampling_method

        if method == SamplingMethod.SOBOL:
            sampler = qmc.Sobol(d=d, scramble=True, seed=self.config.random_seed)
            # Sobol needs power-of-2 sample count
            m = int(np.ceil(np.log2(max(n, 2))))
            u_all = sampler.random_base2(m=m)  # (2^m, d)
            return u_all[:n].T  # (d, n)

        # Default: PSEUDO_RANDOM
        return self.rng.random(size=(d, n))

    def _sample_segment(
        self, seg: SegmentConfig, n: int
    ) -> dict[str, np.ndarray]:
        """
        Sample all stochastic parameters for a segment and apply
        domain-specific guards (e.g. WACC floor, TV-growth ceiling).
        When a terminal DistributionConfig is set for a param, the
        parameter fades from sampling-initial → terminal over *T* years.

        When ``seg.intra_param_correlation`` is set, a Gaussian copula
        ensures that the 7 core value drivers share a joint dependency
        structure **within** the segment, while each marginal distribution
        is preserved exactly.
        """
        # ── Build distributions for the 7 core params ─────────────────
        dist_map = {
            "revenue_growth":        seg.revenue_growth,
            "ebitda_margin":         seg.ebitda_margin,
            "da_pct_revenue":        seg.da_pct_revenue,
            "tax_rate":              seg.tax_rate,
            "capital_per_revenue":   seg.capital_per_revenue,
            "maintenance_capex_pct": seg.maintenance_capex_pct,
            "wacc":                  seg.wacc,
        }
        distributions = {k: create_distribution(v) for k, v in dist_map.items()}

        # ── Draw initial samples ──────────────────────────────────────
        if seg.intra_param_correlation is not None:
            # Gaussian copula across the 7 params
            corr_mat = np.asarray(seg.intra_param_correlation, dtype=np.float64)
            L = np.linalg.cholesky(corr_mat)
            z_indep = self.rng.standard_normal(size=(7, n))
            z_corr = L @ z_indep            # (7, n)
            u_corr = sp_stats.norm.cdf(z_corr)  # (7, n) uniform marginals

            raw: dict[str, np.ndarray] = {}
            for idx, pname in enumerate(self._INTRA_PARAM_ORDER):
                raw[pname] = distributions[pname].ppf(u_corr[idx])
        else:
            # Independent sampling – with optional variance reduction
            u = self._uniform_samples(7, n)  # (7, n)
            raw = {}
            for idx, pname in enumerate(self._INTRA_PARAM_ORDER):
                raw[pname] = distributions[pname].ppf(u[idx])

        return self._build_segment_output(raw, seg, n)

    # ── Gaussian copula for cross-segment correlation (Phase 3) ───────

    def _sample_all_segments_correlated(
        self,
        segments: list[SegmentConfig],
        corr_matrix: np.ndarray,
        n: int,
    ) -> list[dict[str, np.ndarray]]:
        """Sample every segment using a Gaussian copula.

        Instead of sampling each segment independently, we:
        1. Draw *m* correlated standard normals via Cholesky (one per segment).
        2. Transform to uniform marginals via Φ.
        3. Use the inverse CDF (ppf) of each parameter's distribution to
           map the uniform draws back to the desired marginal.

        When a segment also has ``intra_param_correlation`` set, the
        inter-segment uniform is used as the *shared factor* and the
        intra-segment copula adds within-segment dependency across the
        7 value drivers.  This means cross-segment correlation is
        maintained **and** intra-segment parameter dependencies are
        captured simultaneously.
        """
        m = len(segments)
        L = np.linalg.cholesky(corr_matrix)   # (m, m)

        # Draw independent standard normals  →  (m, n)
        z_indep = self.rng.standard_normal(size=(m, n))
        # Apply Cholesky to correlate  →  (m, n)
        z_corr = L @ z_indep
        # Map to uniform [0, 1] via Φ
        u_corr = sp_stats.norm.cdf(z_corr)    # (m, n)

        all_samples: list[dict[str, np.ndarray]] = []

        for idx, seg in enumerate(segments):
            u_base = u_corr[idx]  # (n,) uniform marginals for this segment

            dist_map = {
                "revenue_growth":        seg.revenue_growth,
                "ebitda_margin":         seg.ebitda_margin,
                "da_pct_revenue":        seg.da_pct_revenue,
                "tax_rate":              seg.tax_rate,
                "capital_per_revenue":   seg.capital_per_revenue,
                "maintenance_capex_pct": seg.maintenance_capex_pct,
                "wacc":                  seg.wacc,
            }
            distributions = {k: create_distribution(v) for k, v in dist_map.items()}

            if seg.intra_param_correlation is not None:
                # Combine inter-segment + intra-segment copula:
                # Use the inter-segment z as a shared factor, then build
                # 7 correlated normals around it via the intra-segment matrix.
                intra_corr = np.asarray(seg.intra_param_correlation, dtype=np.float64)
                L_intra = np.linalg.cholesky(intra_corr)
                z_inner_indep = self.rng.standard_normal(size=(7, n))
                z_inner_corr = L_intra @ z_inner_indep  # (7, n)
                u_inner = sp_stats.norm.cdf(z_inner_corr)  # (7, n)

                raw: dict[str, np.ndarray] = {}
                for pidx, pname in enumerate(self._INTRA_PARAM_ORDER):
                    raw[pname] = distributions[pname].ppf(u_inner[pidx])
            else:
                # Legacy: single uniform drives all params (perfect intra correlation)
                raw = {}
                for pname in self._INTRA_PARAM_ORDER:
                    raw[pname] = distributions[pname].ppf(u_base)

            all_samples.append(self._build_segment_output(raw, seg, n))

        return all_samples

    @staticmethod
    def _compute_convergence(
        equity_values: np.ndarray,
        n_checkpoints: int = 200,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute running mean + 95 % CI at evenly spaced checkpoints.

        Returns (indices, running_means, ci_low, ci_high) – all (n_checkpoints,).
        """
        n = len(equity_values)
        if n < 20:
            idx = np.array([n])
            return idx, np.array([np.mean(equity_values)]), np.array([0.0]), np.array([0.0])

        checkpoints = np.unique(
            np.linspace(10, n, min(n_checkpoints, n), dtype=int)
        )

        means = np.empty(len(checkpoints))
        ci_lo = np.empty(len(checkpoints))
        ci_hi = np.empty(len(checkpoints))

        cumsum = np.cumsum(equity_values)
        cumsum_sq = np.cumsum(equity_values ** 2)

        for i, k in enumerate(checkpoints):
            m = cumsum[k - 1] / k
            var = cumsum_sq[k - 1] / k - m ** 2
            se = np.sqrt(max(var, 0.0) / k) * 1.96
            means[i] = m
            ci_lo[i] = m - se
            ci_hi[i] = m + se

        return checkpoints, means, ci_lo, ci_hi

    def _compute_convergence_full(
        self,
        equity_values: np.ndarray,
        n_checkpoints: int = 200,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray,
               np.ndarray, np.ndarray, np.ndarray]:
        """Enhanced convergence: running mean + CI + running P5/P50/P95.

        Returns (indices, means, ci_lo, ci_hi, p5, p50, p95).
        """
        idx, means, ci_lo, ci_hi = self._compute_convergence(
            equity_values, n_checkpoints
        )

        # Compute running percentiles at the same checkpoints
        p5  = np.empty(len(idx))
        p50 = np.empty(len(idx))
        p95 = np.empty(len(idx))

        for i, k in enumerate(idx):
            subset = equity_values[:k]
            p5[i]  = np.percentile(subset, 5)
            p50[i] = np.percentile(subset, 50)
            p95[i] = np.percentile(subset, 95)

        return idx, means, ci_lo, ci_hi, p5, p50, p95
