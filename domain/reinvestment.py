"""Übersetzung alter Capex-/NWC-Eingaben in das neue Reinvestitionsmodell.

Alt: Capex in % vom Umsatz, NWC in % der Umsatzänderung (je mit Endwert).
Neu: c (Kapital je Umsatzzuwachs), RONIC im Endwert und d (Dauer-Capex
netto der Abschreibung, falls RONIC < WACC). Alle Werte sind Anteile (0.08 = 8 %).
Die Übersetzung erhält die Reinvestition im Jahr 1 und im Endwert bei
Zentralwerten.

# ponytail: Die Korrelation des cx-Slots wirkt auf c nur über die lineare
# Abbildung (affine) bei Zentralwerten; LOGNORMAL wird fest. Genauer erst,
# wenn Verteilungen von c direkt erfasst werden.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import ArrayLike

from domain.models import DistributionConfig, DistributionType

C_MAX: float = 3.0
G1_MIN: float = 0.01
RONIC_MIN: float = 0.01   # Engine: RONIC-Samples nach unten auf 1 % begrenzt (kein inf/NaN)


@dataclass
class Reinvestment:
    # Fade-Startwert; Grenzen [0, C_MAX] gelten für die Jahreswerte, die Engine kappt den Pfad.
    capital_per_revenue: DistributionConfig
    ronic_terminal: DistributionConfig | None
    maintenance_capex_pct: DistributionConfig   # Fade-Startwert (ohne Endwert: konstant)
    maintenance_capex_pct_terminal: DistributionConfig | None
    flags: tuple[str, ...]


def _fixed(x: float) -> DistributionConfig:
    return DistributionConfig(dist_type=DistributionType.FIXED, fixed_value=x)


def affine(d: DistributionConfig, a: float, b: float) -> DistributionConfig:
    """a·X + b (a > 0). LOGNORMAL wird FIXED auf a·rep + b."""
    t = d.dist_type
    if t == DistributionType.NORMAL:
        return replace(d, mean=a * d.mean + b, std=a * d.std)
    if t in (DistributionType.TRIANGULAR, DistributionType.PERT):
        return replace(d, low=a * d.low + b, mode=a * d.mode + b, high=a * d.high + b)
    if t == DistributionType.UNIFORM:
        return replace(d, low=a * d.low + b, high=a * d.high + b)
    return _fixed(a * d.representative_value() + b)


def ronic_lower_bound(d: DistributionConfig) -> float:
    """Untere Grenze einer RONIC-Verteilung (FEST: Wert, PERT/TRI/UNI: Minimum, NORMAL: Mittel − 3σ; LOGNORMAL: keine)."""
    t = d.dist_type
    if t == DistributionType.FIXED:
        return d.fixed_value
    if t == DistributionType.NORMAL:
        return d.mean - 3 * d.std
    if t in (DistributionType.TRIANGULAR, DistributionType.PERT, DistributionType.UNIFORM):
        return d.low
    return math.inf


def terminal_capital_per_revenue(ronic: ArrayLike, tvg: ArrayLike, em_t: ArrayLike,
                                 da_t: ArrayLike, tx_t: ArrayLike) -> np.ndarray:
    """(1+g)·max((em−da)(1−tx), 0)/RONIC; RONIC = ∞ ⇒ 0."""
    ronic = np.asarray(ronic, dtype=float)
    if np.any(ronic <= 0):
        raise ValueError("RONIC muss > 0 sein")
    nopat = np.maximum((np.asarray(em_t) - np.asarray(da_t)) * (1 - np.asarray(tx_t)), 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = (1 + np.asarray(tvg)) * nopat / ronic
    return np.where(np.isinf(ronic), 0.0, out)


def translate_legacy(*, cx, cx_term, nwc, nwc_term, em, em_term, da, da_term,
                     tx, tx_term, revenue_growth, terminal_growth, wacc,
                     fade_speed: float, growth_fade: bool, gordon: bool) -> Reinvestment:
    """c ist Fade-Startwert; Jahreswerte liegen in [0, max(C_MAX, c_T)], die Engine kappt den Pfad."""
    def rv(d: DistributionConfig) -> float:
        return d.representative_value()

    fade = cx_term is not None
    k = math.exp(-fade_speed) if fade else 1.0

    def pair(d0, dt):
        v0 = rv(d0)
        vt = rv(dt) if dt is not None else v0
        return v0, vt, vt + (v0 - vt) * k

    cx0, cx_t, cx1 = pair(cx, cx_term)
    nwc0, nwc_t, nwc1 = pair(nwc, nwc_term)
    em0, em_t, em1 = pair(em, em_term)
    da0, da_t, da1 = pair(da, da_term)
    tx0, tx_t, tx1 = pair(tx, tx_term)

    rg, tvg = rv(revenue_growth), rv(terminal_growth)
    g1 = tvg + (rg - tvg) * math.exp(-fade_speed) if growth_fade else rg
    g = tvg if (gordon or growth_fade) else rg

    r_t = cx_t - da_t + nwc_t * g / (1 + g)
    n_t = (em_t - da_t) * (1 - tx_t)
    if g <= 0 or r_t <= 0 or n_t <= 0:
        ronic, d = math.inf, r_t
    else:
        r = g * n_t / r_t
        if r >= wacc:
            ronic, d = r, 0.0
        else:
            ronic, d = wacc, r_t - g * n_t / wacc

    c_t = float(terminal_capital_per_revenue(ronic, g, em_t, da_t, tx_t)) if fade else 0.0
    flags: list[str] = []
    fest = False
    if g1 < G1_MIN:
        c1, fest = c_t, True
        flags.append("g1_klein")
    else:
        c1 = (cx1 - da1 - d) * (1 + g1) / g1 + nwc1
        c_cap = max(C_MAX, c_t)   # c_T wird nicht gekappt, der Jahrespfad liegt in [0, max(C_MAX, c_T)]
        if not 0.0 <= c1 <= c_cap:
            c1, fest = min(max(c1, 0.0), c_cap), True
            flags.append("c1_gekappt")
    c_start = c_t + (c1 - c_t) / k
    # d fadet wie alle Treiber und nimmt den Rest der alten Jahr-1-Nettoinvestition auf (Ruling 6)
    r_1 = (cx1 - da1) + nwc1 * g1 / (1 + g1)
    d1 = r_1 - c1 * g1 / (1 + g1)
    d_start = d + (d1 - d) / k

    if fest or cx.dist_type == DistributionType.FIXED:
        c = _fixed(c_start)
    else:
        a = (1 + g1) / g1
        c = affine(cx, a, c_start - a * cx0)
        if c.dist_type == DistributionType.FIXED:
            flags.append("verteilung_fest")

    if fade:
        return Reinvestment(c, _fixed(ronic), _fixed(d_start), _fixed(d), tuple(flags))
    # Ohne Fade bleibt d über die Jahre d1; nur der Endwert nutzt d_T mit c1·g/(1+g) + d_T = R_T
    d_t = r_t - c1 * max(g, 0.0) / (1 + g)
    return Reinvestment(c, None, _fixed(d1), _fixed(d_t), tuple(flags))
