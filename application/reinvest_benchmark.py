"""Branchen-Benchmark für den Kapitalbedarf je Mehrumsatz (Check 13), aus dem SEC-Panel."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from domain.base_rates import sektor as sektor_of

MIN_WACHSTUM_FENSTER = 0.10     # nur Fenster mit ≥ 10 % kumuliertem Umsatzwachstum (sonst explodiert der Quotient)


def sector_capital_per_revenue(panel: pd.DataFrame, window: int = 5) -> dict[str, np.ndarray]:
    """Je Firma und Startjahr t (lückenlos t…t+window): Σ_{t+1..t+window}(capex − da) / (umsatz_{t+window} − umsatz_t).

    Nur ΔUmsatz ≥ 10 % von umsatz_t, umsatz_t ≥ 50 Mio, capex und da vollständig, Sektor ≠ "Finanz". Gruppiert nach Sektor.
    """
    p = panel.sort_values(["cik", "jahr"]).reset_index(drop=True)
    x = p.capex - p.da
    p["x"] = x.fillna(0.0)
    p["bad"] = x.isna().astype(int)
    g = p.groupby("cik")
    cum_x, cum_bad = g.x.cumsum(), g.bad.cumsum()
    lead = lambda s: s.groupby(p.cik).shift(-window)  # noqa: E731
    p["kapital"] = lead(cum_x) - cum_x
    p["dumsatz"] = lead(p.umsatz) - p.umsatz
    p["ok"] = (lead(p.jahr) == p.jahr + window) & (lead(cum_bad) == cum_bad)
    p["sektor"] = p.sic.map(sektor_of)
    p = p[p.ok & (p.dumsatz >= MIN_WACHSTUM_FENSTER * p.umsatz) & (p.umsatz >= 50e6) & (p.sektor != "Finanz")]
    c = p.kapital / p.dumsatz
    return {k: v.to_numpy() for k, v in c.groupby(p.sektor)}


@lru_cache(maxsize=1)
def benchmark() -> dict[str, np.ndarray]:
    from infrastructure.sec_xbrl import load_panel
    return sector_capital_per_revenue(load_panel())
