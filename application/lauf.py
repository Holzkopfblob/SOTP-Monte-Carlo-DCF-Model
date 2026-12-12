"""Orders-Rechnung ohne Oberfläche: Standard-Regler, Marktdaten mit Rückfallwerten, ein ganzer Lauf bis ins Journal.

Die Streamlit-Portfolio-Seite liest STANDARD und die Rückfallwerte von hier; das Pult (web/) ruft rechne() auf.
So rechnen beide Oberflächen mit denselben Werten.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Callable

from application.labor import labor_parameter
from application.portfolio_service import (
    Params, find_valuations, journal_append, journal_path, load_depot, rebalance, simulate_valuation,
)
from application.universe_simulation import simulate_universe
from infrastructure.market_data import fetch_bund, fetch_closes, fetch_damodaran_erp, fetch_jgb, fetch_treasury

# Standardwerte der Regler an einer Stelle: Regler der Portfolio-Seite lesen daraus, die Kopfzeile meldet Abweichungen.
STANDARD = {"fraction": 0.5, "max_w": 0.35, "group_cap": 0.20, "kappa": 0.01, "min_order": 100.0,
            "gebuehr": Params.gebuehr_eur, "spar_m": 6, "min_cash": 0.0, "band": Params.band_abbau,
            "faktor": True, "p_market": 0.3, "rho": 0.4, "shrink": 0.0, "short": False}

# Zuletzt geprüfte Werte, wenn die Quelle nicht erreichbar ist (offline / API geändert).
FALLBACK_BUND = (0.0331, "Fallback 04.12.2026")
FALLBACK_TREASURY = (0.0507, "Fallback 02.12.2026")
FALLBACK_JGB = (0.0281, "Fallback 03.12.2026")


def _mit_fallback(fetch, fallback: tuple[float, str]) -> tuple[float, str]:
    try:
        return fetch()
    except Exception:  # offline / API geändert → letzter geprüfter Wert
        return fallback


def bund() -> tuple[float, str]:
    return _mit_fallback(fetch_bund, FALLBACK_BUND)


def treasury() -> tuple[float, str]:
    return _mit_fallback(fetch_treasury, FALLBACK_TREASURY)


def jgb() -> tuple[float, str]:
    return _mit_fallback(fetch_jgb, FALLBACK_JGB)


def marktdaten() -> dict[str, tuple[float, str]]:
    """Zinsen 10 J. und Damodaran-ERP, je (Wert, Stand)."""
    erp, stand, _ = fetch_damodaran_erp()      # fällt selbst auf den letzten gespeicherten Wert zurück
    return {"rf": bund(), "rf_usd": treasury(), "rf_jpy": jgb(), "erp": (erp, stand)}


def standard_params(markt: dict, cash_zins: float) -> Params:
    """Params wie die Portfolio-Seite mit unberührten Reglern."""
    S = STANDARD
    faktor = S["faktor"]
    p_market, factor_shrink, rho_world = (0.0, 0.0, 0.4) if faktor else (S["p_market"], S["shrink"], S["rho"])
    return Params(kappa=S["kappa"], sparplan_monate=int(S["spar_m"]), fraction=S["fraction"], max_w=S["max_w"],
                  min_cash=S["min_cash"], min_order_eur=S["min_order"], gebuehr_eur=S["gebuehr"],
                  band_abbau=S["band"], allow_short=S["short"], rf=markt["rf"][0], cash_zins=cash_zins,
                  p_market=p_market, erp=markt["erp"][0], group_cap=S["group_cap"], rho_world=rho_world,
                  factor_shrink=factor_shrink, faktor_szenarien=faktor, horizon_years=10 if faktor else 3,
                  rf_usd=markt["rf_usd"][0], rf_jpy=markt["rf_jpy"][0], **labor_parameter())


def rechne(depot_path: str | Path, schritt: Callable[[str], None] = lambda s: None) -> dict:
    """Ganzer Lauf mit Standard-Reglern: Bewertungen simulieren, Kurse laden, optimieren, Journal schreiben."""
    depot = load_depot(depot_path)
    positions = depot.get("positionen") or []
    vals = find_valuations(depot.get("bewertungen_ordner", ""))
    files = {f.name: f for fs in vals.values() for f in fs}
    pfade = []
    for pos in positions:
        f = files.get(pos.get("datei") or "") or (vals.get(pos["firma"]) or [None])[-1]
        if f is None:
            raise ValueError(f"Keine Bewertung für {pos['firma']}")
        pfade.append(f)
    p = standard_params(marktdaten(), float(depot.get("cash_zins_pa", Params.cash_zins)))

    schritt(f"1 · {len(pfade)} Bewertungen simulieren")
    if p.faktor_szenarien:
        valuations = simulate_universe([(q["firma"], str(f), q.get("sektor") or None) for q, f in zip(positions, pfade)])
    else:
        valuations = [simulate_valuation(f) for f in pfade]
    schritt("2 · Kurse laden")
    closes, kurse_zeit = fetch_closes(sorted({q["ticker"] for q in positions})), datetime.now()
    schritt("3 · Optimieren")
    res = rebalance(positions, valuations, closes, float(depot.get("cash_eur", 0.0)), p,
                    verlusttopf_eur=float(depot.get("verlusttopf_eur", 0.0)),
                    etf_stueck=float(depot.get("etf_stueck", 0.0)))
    journal_fehler = None
    try:   # gesperrte CSV (z. B. in Excel offen) darf die fertigen Orders nicht verwerfen, wie in Streamlit
        journal_append(journal_path(depot_path), positions, res, p)
    except OSError as e:
        journal_fehler = f"{type(e).__name__}: {e}"
    return {"res": res, "p": p, "positions": positions, "valuations": valuations, "kurse_zeit": kurse_zeit,
            "journal_fehler": journal_fehler}
