"""
Portfolio-Service: Depot laden/speichern, Bewertungen finden und neu simulieren,
Zielgewichte und Orders berechnen.

depot.json (liegt außerhalb des Repos, z. B. in 05_PRIVAT/Finanzen):
  {"bewertungen_ordner": "...", "cash_eur": 5000,
   "positionen": [{"firma": "Rheinmetall AG", "ticker": "RHM.DE", "stueck": 3, "datei": "",
                     "einstand_eur": 812.40, "kaufdatum": "2026-10-31"}]}
Bruchstücke erlaubt; Einstand/Kaufdatum werden nur mitgeführt (Steuer später, E24).
``datei`` leer = neueste Bewertung der Firma im Ordner.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from application.universe_simulation import OHNE_BRANCHE
from domain.beta import (
    ETF_TER, MARKET_TICKER, TERM_TICKERS, equity_beta, ols_2f, ols_beta, shrink_to_zero, term_factor,
    treynor_black_anchor, vasicek,
)
from domain.factor_model import _rng
from domain.ledger import apply_to_positions
from domain.irr import RAND_MAX_ANTEIL, hold_returns
from domain.portfolio import (
    correlate_samples, es_beitrag, factor_tilt, horizon_returns, kelly_weights, market_world_returns, mix_worlds, orders,
    stress_median, wealth,
)
from infrastructure.config_io import build_simulation_config
from infrastructure.monte_carlo_engine import MonteCarloEngine
from infrastructure.market_data import ADR_VERHAELTNIS, FX, to_eur

SUPPORTED_CCY = {"EUR", *FX}  # weitere Währung = FX-Paar in market_data.FX + Zins in Params.rf_ccy
REPRO_TOL = 0.005               # Neulauf-P50 darf 0,5 % vom gespeicherten abweichen
STALE_DAYS = 270               # Datenstand (Bilanzstichtag): Halbjahresberichter 30.06. → Jahreszahlen im März ≈ 260 Tage


def load_depot(path: str | Path) -> dict:
    p = Path(path)
    if not p.exists():
        return {"bewertungen_ordner": str(p.parent / "SOTP-Monte-Carlo-DCF_Bewertungen"),
                "cash_eur": 0.0, "positionen": []}
    depot = json.loads(p.read_text(encoding="utf-8"))
    if depot.get("transaktionen"):   # Bestand, Einstand und Kaufdatum kommen aus dem Transaktionsbuch (FIFO)
        depot["positionen"], _ = apply_to_positions(depot.get("positionen") or [], depot["transaktionen"])
    return depot


def save_depot(path: str | Path, depot: dict) -> None:
    """Atomar: erst in eine Nachbardatei, dann os.replace; ein Absturz hinterlässt nie ein halbes Depot."""
    tmp = Path(path).with_suffix(".json.tmp")
    try:
        tmp.write_text(json.dumps(depot, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def find_valuations(folder: str | Path) -> dict[str, list[Path]]:
    """Firma → Bewertungsdateien, älteste zuerst (stichtag, dann saved_at)."""
    out: dict[str, list[tuple[tuple[str, str], Path]]] = {}
    for f in Path(folder).glob("*.json"):
        try:
            cfg = json.loads(f.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
        meta = cfg.get("metadata") or {}
        if not meta.get("company") or not cfg.get("ergebnis"):
            continue
        key = (str(meta.get("stichtag", "")), str(cfg.get("saved_at", "")))
        out.setdefault(meta["company"], []).append((key, f))
    return {c: [f for _, f in sorted(v)] for c, v in out.items()}


def ev_inputs(sim_cfg) -> dict:
    """Für die Faktor-Korrektur: EBITDA Jahr 0 (Mitte, anteilig über die Quote) und Schulden (Bridge-Mitte +
    anteilige Tochterschulden). EV/EBITDA zum Markt = (Kurs × aktien + schulden) / ebitda. Dieselbe Definition
    nutzt der Querschnitt (Documents/KALIBRIERUNG-2026-11/querschnitt.py), der die Steigung schätzt."""
    segs = sim_cfg.segments
    return {
        "ebitda": sum(sg.base_revenue * sg.ebitda_margin.representative_value() * sg.ownership_share for sg in segs),
        # Mindestkasse (bridge_mk) zählt hier wie vor der Migration mit: die Steigung ist auf dieser Definition geschätzt
        "schulden": sim_cfg.corporate_bridge.net_debt + sim_cfg.corporate_bridge.minimum_cash
                    + sum(sg.subsidiary_net_debt.representative_value() * sg.ownership_share for sg in segs),
        "aktien": sim_cfg.corporate_bridge.shares_outstanding,
    }


def simulate_valuation(path: str | Path, shocks: dict | None = None, n: int | None = None) -> dict:
    """Bewertung per gespeichertem Seed neu simulieren (Samples je Aktie). *shocks*/*n*: gemeinsame
    Faktor-Szenarien (application/universe_simulation.py)."""
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    meta = cfg.get("metadata") or {}
    sim_cfg = build_simulation_config(cfg)
    if n:
        sim_cfg.n_simulations = n
    res = MonteCarloEngine(sim_cfg, shocks, diagnostics=False).run()
    samples = res.price_per_share
    stored = ((cfg.get("ergebnis") or {}).get("preis_je_aktie") or {}).get("p50")
    return {
        "samples": np.asarray(samples, float),
        "p50_neu": float(np.median(samples)),
        "p50_gespeichert": stored,
        "waehrung": meta.get("report_currency", "EUR"),
        "stichtag": meta.get("stichtag", ""),
        "bilanzstichtag": meta.get("bilanzstichtag", ""),   # Datenstand; stichtag = Rechendatum (Massen-Neubewertung)
        "kurs_recherche": meta.get("kurs_bei_recherche"),
        "stand": meta.get("stand", ""),
        "kd": meta.get("kd"),
        "beta_branche": meta.get("beta_branche"),
        **ev_inputs(sim_cfg),
        **({"results": res} if shocks is not None else {}),   # Faktor-Modus: IRR braucht die Cashflow-Pfade
    }


@dataclass
class Params:
    fraction: float = 0.5
    max_w: float = 0.35  # Notbremse (v3-Plan): Positionsgröße soll aus den Verteilungen kommen
    min_cash: float = 0.0   # Cash = Optimizer-Ergebnis; >0 nur als Untergrenze
    min_order_eur: float = 100.0
    allow_short: bool = False
    rf: float = 0.0331   # Bund 10 J. (Bundesbank 04.12.2026): Messlatte rf + ERP, Parität, k_d; App lädt tagesaktuell
    # Was Cash tatsächlich verdient (Trade Republic, variabel nach EZB-Einlagensatz), getrennt vom Messlatten-Zins
    # (Nutzerentscheid 04.12.2026). Quelle: depot.json „cash_zins_pa“, sonst dieser Wert.
    cash_zins: float = 0.025
    horizon_years: int = 3
    seed: int = 42
    group_cap: float = 0.20  # max. Summe |Gewicht| je benannter Gruppe (z. B. „Auto“)
    p_market: float = 0.3   # Szenario-Mischung: Wahrscheinlichkeit „Markt hat recht“ (0 = Modell voll glauben)
    # Messlatte: erwartete Rendite des Weltmarkt-ETF zum heutigen Preis = rf + implizite ERP (4,23 % Damodaran Jan. 2026,
    # selbst eine IRR des Index zum Kurs) – dieselbe Frage wie die Rendite zum Kurs je Aktie (Baustein 1, 18.11.2026).
    erp: float = 0.0423
    etf_ter: float = ETF_TER   # Messlatte = rf + ERP − TER (Property etf)
    # ETF als Asset (18.11.2026): Weltmarkt-ETF (EUNL) im Optimierer, Rendite rf + ERP, gemeinsamer Marktfaktor
    # (σ aus EUNL, Aktien mit ihrem β). Ohne ihn vergleicht Kelly Aktien nur mit Cash ⇒ Aktien als Index-Ersatz.
    etf_asset: bool = True
    # Nutzerentscheid 18.11.2026: nur in selbst analysierte Aktien investieren ⇒ ETF bleibt Messlatte und Marktfaktor,
    # ist aber kein Anlageziel (Optimierer verteilt zwischen Aktien und Cash). True = Kern-Satellit mit ETF.
    etf_investierbar: bool = False
    factor_shrink: float = 0.0  # Gegenprobe 16.11.: Faktor ist Telko-/Auto-Effekt, kein allgemeiner Stil ⇒ aus. Anteil des Value-Stils, der aus den Werten herausgenommen wird (0 = Modell voll, 1 = ganz)
    faktor_szenarien: bool = False  # v3 Phase 3: gemeinsame Cashflow-Schocks (Seite ruft dann simulate_universe)
    rf_usd: float = 0.0507  # US-Treasury 10 J. (FRED DGS10, 02.12.2026); App lädt tagesaktuell
    rf_jpy: float = 0.0281  # JGB 10 J. (MoF Japan, 03.12.2026); App lädt tagesaktuell
    kd_spread: float = 0.015  # Pauschale, wenn die Bewertung kein metadata.kd hat: k_d = (rf + Spread) · 0,75
    # Gemeinsamer Modellfehler der IRR je Branche (p. a., Standardabw.), Faktor-Modus. 0,033 = Streuung der Branchen-
    # Mittel der IRR-EK im Depot 16.11.2026 (6 Branchen, Documents/KALIBRIERUNG-2026-11/phase4_depot.py).
    # ponytail: in-sample aus 6 Branchen; echte Quelle ist der Querschnitt der Schnellbewertung (Phase 5).
    tau_branche: float = 0.033
    # Gemeinsamer Zinsschock auf die Fremdkapitalkosten (vor Steuer, Standardabw.): Änderung des 3-J.-Zinses über 5 J.
    # (≈ mittlerer Refinanzierungszeitpunkt bei 10 J. Halten), FRED DGS3 1985–2026: 2,1 pp (robust ebenso).
    sigma_zins: float = 0.021
    # Baustein 5 (Rückblick-Labor 18.11.2026, scripts/labor_kalibrierung.py): titelspezifische Streuung der Rendite p. a.,
    # die kein Cashflow-Szenario enthält (Neubewertung, Überraschungen). Ohne sie lagen nur 32 % der tatsächlichen
    # 5-J.-Renditen im P5–P95-Band; mit σ_x 20,2 % (5 J.) 90 % im Lern-, 91 % im Prüfzeitraum. Horizont: σ_x(h) =
    # σ_x(5)·(5/h)^0,43 (gemessen aus 3 und 5 J.) ⇒ 10 J. 15 %. Median bleibt, Kelly (log) setzt weniger.
    # ponytail: unabhängig je Titel (gemeinsame Teile stecken nur in τ/Zins); US-Labor, Firmenebene, Public Float.
    sigma_idio_5j: float = 0.202
    # σ je Sektor (Spec 2026-12-19-sigma-je-sektor): gesetzt nur nach bestandenem Prüftest (labor_parameter); Titel ohne
    # Eintrag nehmen sigma_idio_5j. Gleicher Horizont-Exponent.
    sigma_idio_sektor: dict[str, float] | None = None
    # Baustein 3 (Labor 18.11.2026, scripts/labor_k.py): vom vorhergesagten Vorsprung (EK-Rendite zum Kurs − ETF-Rendite)
    # kommt im Median nur k an: Median-Regression der 5-J.-Überrendite auf den Vorsprung k 0,14 [0,03; 0,23] (Lernen 0,11,
    # Prüfen 0,15; Mittelwert 0,80 nur durch Ausreißer). Fluch des Gewinners: größte Lücke ≈ größter Modellfehler.
    k_vorsprung: float = 0.14
    # Stückweise Schrumpfung (Probelauf, Spec 2026-12-23-labor-naeher A2): k_unten gesetzt ⇒ unter dem Knick k_unten, darüber k_vorsprung.
    # None = linear wie bisher. Nur scripts/probe_knick.py setzt es; kurs_trigger rechnet weiter linear.
    k_unten: float | None = None
    knick: float = -0.0048
    # Achse der Regression −8,4 % p. a. (Aktie mit Vorsprung 0 gegen S&P 500 TR) überwiegend Zeitraum (Megacaps vs. kleinere
    # US-Werte 2014–25) und Messung ⇒ nicht angewandt (0); bewusst setzen, wer die Ära für dauerhaft hält.
    achse_vorsprung: float = 0.0
    idio_exponent: float = 0.43
    # Robustes Kelly (Hansen–Sargent, 18.11.2026): Strafe κ · KL(w ‖ Anker) in Rendite p. a. je nat; 0 = klassisch.
    # Anker ∝ Vorsprung = annualisierte Median-Rendite − (rf + erp); Titel ohne Vorsprung bekommen hi = 0.
    kappa: float = 0.01   # Nutzerentscheid 18.11.2026 (Depot-Sweep: +3 Titel, Median −0,4 %)
    sparplan_monate: int = 6   # Käufe unter der Mindestorder als Sparplan über so viele Monate statt einfrieren
    rho_world: float = 0.4  # Kopplung „Markt hat recht“ über Gruppen; 0,4 ≈ R² der Lücke auf das Marktmultiple
                            # (Querschnitt 16.11.2026, Documents/KALIBRIERUNG-2026-11/querschnitt.py)
    # Ordergebühr je Einzelorder (Trade Republic 1 €, Nutzerwunsch 30.11.2026: bei 100 € schon 1 %). Sparplan gebührenfrei.
    gebuehr_eur: float = 1.0
    # Toleranzband für Regel a) (30.11.2026): gehaltener Titel wird erst abgebaut, wenn der Kurs > P50 · (1 + Band);
    # dazwischen halten ohne Zukauf. Ohne Bestand gilt die harte Kante (Kurs > P50 ⇒ kein Kauf). 0 = alter Stand.
    band_abbau: float = 0.05


@dataclass
class Result:
    table: pd.DataFrame
    wealth_ist: dict
    wealth_ziel: dict
    corr: pd.DataFrame
    warnings: list[str] = field(default_factory=list)
    wealth_samples: dict = field(default_factory=dict)   # {"Ist": array, "Ziel": array} in EUR (Stichprobe)
    steuer: dict = field(default_factory=dict)           # Verlusttopf vorher/Gewinne/nachher (EUR)
    stress: pd.DataFrame | None = None                   # Faktor-Modus: Szenario × Ist/Ziel (EUR)
    etf_kurs: float = float("nan")                       # Weltmarkt-ETF (EUR) zum Lauf, fürs Journal
    gebuehren: float = 0.0                               # Summe Ordergebühren (EUR)


def _etf(self: "Params") -> float:
    """Erwartete Rendite des Weltmarkt-ETF p. a. = Messlatte: Zins 10 J. + implizite ERP − TER."""
    return self.rf + self.erp - self.etf_ter


Params.etf = property(_etf)


def kd_after_tax(kd_meta: dict | None, rf: float, default_spread: float) -> tuple[float, float]:
    """(k_d nach Steuer, Steuersatz auf Zinsen) aus metadata.kd der Bewertung (Spread/Steuer in %, wie im
    Research-Kit gesetzt); ohne Eintrag Pauschale (rf + *default_spread*) · 0,75."""
    spread = (kd_meta or {}).get("spread_pct")
    tax = (kd_meta or {}).get("steuer_pct")
    spread = default_spread if spread is None else spread / 100
    tax = 0.25 if tax is None else tax / 100
    return (rf + spread) * (1 - tax), tax


def _betas(positions, valuations, closes, rets, names, hr, warnings) -> dict:
    """β (Vasicek zum fundamentalen Prior), β_z (Zinsfaktor, empirisches Bayes zur 0), Gewicht der Regression und
    Restrisiko je Titel. Ohne Marktreihe nur der Prior; ohne Bund-Reihen ein Faktor (β_z = 0)."""
    mkt = (np.log(closes[MARKET_TICKER].resample("W-FRI").last()).diff()
           if MARKET_TICKER in closes else None)
    term = term_factor(closes)
    if mkt is None:
        warnings.append(f"Keine Kurse für den Weltmarkt ({MARKET_TICKER}): Beta = Branchenprior, Restrisiko = Vola.")
    elif term is None:
        warnings.append(f"Keine Kurse für den Zinsfaktor ({', '.join(TERM_TICKERS)}): Zins-Beta nicht gemessen.")
    out = {"beta": [], "w": [], "resid_var": [], "bz_ols": [], "se_z": []}
    for i, (pos, val, name) in enumerate(zip(positions, valuations, names)):
        d_e = max(hr[i]["d_e"], 0.0) if hr is not None else 0.0
        prior, _ = equity_beta(pos.get("sektor"), val["waehrung"], d_e / (1 + d_e), val.get("beta_branche"))
        y = rets[name].to_numpy()
        if mkt is None:
            o = {"beta": np.nan, "se": np.inf, "beta_z": np.nan, "se_z": np.inf, "resid_var": np.nan}
        elif term is None:
            o = {**ols_beta(y, mkt.reindex(rets.index).to_numpy()), "beta_z": np.nan, "se_z": np.inf}
        else:
            o = ols_2f(y, mkt.reindex(rets.index).to_numpy(), term.reindex(rets.index).to_numpy())
        b, w = vasicek(o["beta"], o["se"], prior)
        rv = o["resid_var"] if np.isfinite(o["resid_var"]) else float(rets[name].var() * 52)
        out["beta"].append(b)
        out["w"].append(w)
        out["resid_var"].append(rv if np.isfinite(rv) else 0.09)
        out["bz_ols"].append(o["beta_z"])
        out["se_z"].append(o["se_z"])
    res = {k: np.array(v, float) for k, v in out.items()}
    res["beta_z"], res["w_z"] = shrink_to_zero(res["bz_ols"], res["se_z"])
    return res


ETF_NAME = "Weltmarkt-ETF (MSCI World, EUNL)"


def je_aktie(positions: list[dict], valuations: list[dict],
             closes: pd.DataFrame | None = None) -> tuple[list[dict], pd.DataFrame | None]:
    """ADR mit Verhältnis (ADR_VERHAELTNIS, SHEL = 2 Aktien): Bewertung und Kurs in Aktien statt ADR, damit Stück,
    Einstand und Grenzen wie bei Trade Republic sind. Paarweise: Samples/P50/Recherchekurs ÷ r, Aktienzahl × r ⇒
    Börsenwert, IRR und Halte-Rendite unverändert. Ohne Seiteneffekt (Eingaben stammen aus Caches)."""
    import copy
    vals, out = list(valuations), None if closes is None else closes
    for i, pos in enumerate(positions):
        r = ADR_VERHAELTNIS.get(pos["ticker"], 1)
        if r == 1:
            continue
        v = dict(vals[i])
        v["samples"] = np.asarray(v["samples"]) / r
        for key in ("p50_neu", "p50_gespeichert", "kurs_recherche"):
            if v.get(key):
                v[key] = v[key] / r
        if v.get("aktien"):
            v["aktien"] = v["aktien"] * r
        if "results" in v:
            res = copy.copy(v["results"])
            res.price_per_share = np.asarray(res.price_per_share) / r
            res.bridge_samples = {**res.bridge_samples, "aktien": res.bridge_samples["aktien"] * r}
            v["results"] = res
        vals[i] = v
        if out is not None and pos["ticker"] in out:
            out = out.copy() if out is closes else out
            out[pos["ticker"]] = out[pos["ticker"]] / r
    return vals, out


def geschrumpft(x, k_oben: float, k_unten: float | None = None, knick: float = 0.0):
    """Geglaubter Vorsprung: linear k_oben·x, oder stückweise (k_unten unter dem Knick, k_oben darüber; am Knick 0)."""
    if k_unten is None:
        return k_oben * x
    return k_unten * np.minimum(x - knick, 0.0) + k_oben * np.maximum(x - knick, 0.0)


def rebalance(positions: list[dict], valuations: list[dict], closes: pd.DataFrame,
              cash_eur: float, p: Params, today: date | None = None, verlusttopf_eur: float = 0.0,
              etf_stueck: float = 0.0) -> Result:
    """positions[i] (firma, ticker, stueck) gehört zu valuations[i] (simulate_valuation). *etf_stueck*: Bestand im
    Weltmarkt-ETF (EUNL.DE), der im Faktor-Modus als eigenes Asset mitoptimiert wird."""
    valuations, closes = je_aktie(positions, valuations, closes)
    today = today or date.today()
    warnings: list[str] = []
    names = [pos["firma"] for pos in positions]

    eur = {}
    for pos, val in zip(positions, valuations):
        if val["waehrung"] not in SUPPORTED_CCY:
            raise ValueError(f"{pos['firma']}: Währung {val['waehrung']} nicht unterstützt")
        eur[pos["firma"]] = to_eur(closes, pos["ticker"], val["waehrung"])
    eur_df = pd.DataFrame(eur)

    px_local = np.array([float(closes[pos["ticker"]].dropna().iloc[-1]) for pos in positions])
    fx_eur = np.array([1 / float(closes[FX[v["waehrung"]]].dropna().iloc[-1]) if v["waehrung"] in FX else 1.0
                       for v in valuations])
    px_eur = px_local * fx_eur

    # Korrelation: Spearman auf Wochen-Log-Renditen in EUR (Tagesdaten unterschätzen sie
    # wegen versetzter Börsenschlüsse US/EU), paarweise → kürzere Historie (SPCX) möglich
    rets = np.log(eur_df.resample("W-FRI").last()).diff()
    corr = rets.corr(method="spearman", min_periods=20).fillna(0.0)
    np.fill_diagonal(corr.values, 1.0)
    for name in names:
        n_obs = int(rets[name].count())
        if n_obs < 52 * 3 * 0.9:
            warnings.append(f"{name}: nur {n_obs} Wochen Kurshistorie für die Korrelation"
                            + (" (zu kurz, Korrelation 0 angenommen)." if n_obs < 20 else "."))

    # Faktor-Szenarien (alle Bewertungen aus simulate_universe): Zeilen sind schon gemeinsame Welten ⇒ nichts
    # umsortieren, keine Kurs-Korrelation, keine Markt-Welt und keine Value-Korrektur obendrauf (Altpfad bis Abnahme).
    faktor = all("schock" in v for v in valuations)
    n = min(len(v["samples"]) for v in valuations)           # Samples sind iid → kürzen ok
    V = np.column_stack([v["samples"][:n] for v in valuations])
    ev_ebitda = np.array([(px * v["aktien"] + v["schulden"]) / v["ebitda"] if v.get("ebitda") else np.nan
                          for v, px in zip(valuations, px_local)])
    tilt = np.ones(len(names)) if faktor else factor_tilt(ev_ebitda, p.factor_shrink)
    if not faktor:
        V = correlate_samples(V, corr.values, seed=p.seed) * tilt
    p_wert = (V > px_local).mean(axis=0)
    rf_h = (1 + p.cash_zins) ** p.horizon_years - 1   # Cash-Rendite am Horizont (TR-Satz), nicht der Messlatten-Zins
    sigma = (rets.std() * np.sqrt(52)).reindex(names).fillna(0.30).clip(0.10, 1.0).to_numpy()
    rand = np.zeros(len(names), bool)
    schocks: dict[str, np.ndarray] = {}   # Stresstest: gemeinsame Schocks je Zeile (Faktor-Modus)
    if faktor:
        # v3 Phase 4: Halte-Rendite aus der impliziten Rendite zum Kurs (domain/irr.hold_returns) statt Wert/Kurs − 1
        rf_ccy = np.array([{"USD": p.rf_usd, "JPY": p.rf_jpy}.get(v["waehrung"], p.rf) for v in valuations])
        kd = [kd_after_tax(v.get("kd"), r, p.kd_spread) for v, r in zip(valuations, rf_ccy)]
        ohne_kd = [nm for nm, v in zip(names, valuations) if not v.get("kd")]
        if ohne_kd:
            warnings.append("Ohne eigene Fremdkapitalkosten (metadata.kd), Pauschale (rf + "
                            f"{p.kd_spread:.1%}) · 0,75: " + ", ".join(ohne_kd) + ".")
        hr = [hold_returns(v["results"], px, k, p.horizon_years)
              for v, px, (k, _) in zip(valuations, px_local, kd)]
        # USD-Rendite in EUR: gedeckte Zinsparität (erwartete Abwertung des USD = Zinsdifferenz), sonst bekäme jeder
        # USD-Titel die Zinsdifferenz geschenkt
        parity = ((1 + p.rf) / (1 + rf_ccy)) ** p.horizon_years
        R_model = (1 + np.column_stack([x["R"][:n] for x in hr])) * parity - 1
        # Gemeinsame Fehler auf die IRR-EK je Zeile, verkettet über den Horizont wie die IRR selbst:
        #  Branche: alle Titel einer Branche liegen gemeinsam daneben, b ~ N(0, τ²) (ohne Branche: eigener Strom).
        #  Zins: ein Schock Δ für alle; teurere Refinanzierung kostet Verschuldete −D/E·(1−t)·Δ, Nettokasse gewinnt.
        # ponytail: ein Zinsfaktor für EUR und USD, Cash-Zins im Optimierer bleibt fest (wäre bei Zinsanstieg Absicherung).
        keys = [v["schock"].get("sektor") or OHNE_BRANCHE for v in valuations]
        keys = [k if k != OHNE_BRANCHE else f"firma|{nm}" for k, nm in zip(keys, names)]
        b = {k: p.tau_branche * _rng(p.seed, f"bias|{k}").standard_normal(n) for k in set(keys)}
        dz = p.sigma_zins * _rng(p.seed, "zins").standard_normal(n)
        schocks = {"zins": dz, **{f"branche|{k}": v for k, v in b.items() if not k.startswith("firma|")}}
        R_model = (1 + R_model) * np.column_stack(
            [np.maximum((1 + x["irr_ek"] + b[k] - x["d_e"] * (1 - t) * dz) / (1 + x["irr_ek"]), 0.0) ** p.horizon_years
             for x, k, (_, t) in zip(hr, keys, kd)]) - 1
        skala = (5 / p.horizon_years) ** p.idio_exponent
        s5 = [p.sigma_idio_5j] * len(names)
        if p.sigma_idio_sektor is not None:
            sek = [v["schock"].get("sektor") for v in valuations]
            s5 = [p.sigma_idio_sektor.get(s, p.sigma_idio_5j) if s else p.sigma_idio_5j for s in sek]
            ohne = [nm for nm, s in zip(names, sek) if s not in p.sigma_idio_sektor]
            if ohne:
                warnings.append("σ je Sektor: ohne Sektorwert, global: " + ", ".join(ohne) + ".")
        if max(s5) > 0:
            R_model = (1 + R_model) * np.column_stack(
                [np.maximum(1 + s * skala * _rng(p.seed, f"idio|{nm}").standard_normal(n) / (1 + x["irr_ek"]), 0.0)
                 ** p.horizon_years for x, nm, s in zip(hr, names, s5)]) - 1
        # Baustein 3 (nach allen Streuungen, auf die fertige Verteilung): gemessenen Median-Vorsprung (Median der Rendite p. a. − ETF, wie im Labor) auf Achse + k·Vorsprung
        # zurücknehmen; Form der Verteilung bleibt. In EUR (nach Parität), ETF-Rendite = rf EUR + ERP.
        etf = p.etf
        m = np.maximum(1 + np.median(R_model, axis=0), 1e-9) ** (1 / p.horizon_years) - 1
        m_neu = etf + p.achse_vorsprung + geschrumpft(m - etf, p.k_vorsprung, p.k_unten, p.knick)
        R_model = (1 + R_model) * (np.maximum((1 + m_neu) / (1 + m), 0.0) ** p.horizon_years)[None, :] - 1
        rand = np.array([x["am_rand"] > RAND_MAX_ANTEIL for x in hr])
        if rand.any():   # Bridge > Börsenwert: IRR unbrauchbar ⇒ Marktrendite mit Kursvola, Gewicht eingefroren
            R_mkt = market_world_returns(n, sigma, corr.values, p.rf, p.erp, p.horizon_years, seed=p.seed + 1)
            R_model[:, rand] = R_mkt[:, rand]
            warnings.append("IRR nicht aussagekräftig (Bridge-Posten größer als der Börsenwert, Bewertung prüfen), "
                            "Gewicht bleibt: " + ", ".join(np.array(names)[rand]) + ".")
    else:
        R_model = horizon_returns(V, px_local)               # Wert und Kurs in gleicher Währung

    # Kaufsteuer (Nutzerentscheid 19.11.2026): einmalig beim Kauf, z. B. französische FTT 0,4 % (Sanofi, Orange), Feld
    # kaufsteuer_pct je Position in depot.json. Mindert die Halte-Rendite vor Vorsprung und Gewicht.
    # ponytail: gilt für die ganze Zielposition, auch den schon gehaltenen Teil (konservativ); genauer wäre nur der Zukauf.
    kaufsteuer = np.array([float(pos.get("kaufsteuer_pct") or 0) / 100 for pos in positions])
    R_model = (1 + R_model) * (1 - kaufsteuer)[None, :] - 1

    # Szenario-Mischung: Welt „Markt hat recht“ (Kurs fair, Marktrendite rf + ERP, Volatilität aus der
    # Kurshistorie) mit Wahrscheinlichkeit p_market je Gruppe; Titel einer Gruppe wechseln gemeinsam.
    # Gruppe leer ⇒ Branche (Gruppengrenze greift auch bei neu eingetragenen Bewertungen), sonst eigene Gruppe
    groups = [str(pos.get("gruppe") or "").strip() or str(pos.get("sektor") or "").strip() or pos["firma"]
              for pos in positions]
    if p.p_market > 0 and not faktor:
        R_mkt = market_world_returns(n, sigma, corr.values, p.rf, p.erp, p.horizon_years, seed=p.seed + 1)
        R, _ = mix_worlds(R_model, R_mkt, p.p_market, groups, seed=p.seed + 2, rho=p.rho_world)
    else:
        R = R_model

    bt = _betas(positions, valuations, closes, rets, names, hr if faktor else None, warnings)
    k_akt = len(names)                                        # Aktien; danach ggf. ETF als letzte Spalte
    mit_etf = bool(faktor and p.etf_asset and MARKET_TICKER in closes)
    var_m = np.nan
    if mit_etf:
        # Gemeinsamer Marktfaktor f (Rendite p. a. über den Horizont, Zufallsweg: σ_Jahr/√h) trifft den ETF voll und
        # jede Aktie mit ihrem gemessenen β (Median bleibt). Sonst hielte Kelly ETF und Aktien für unabhängig.
        # ponytail: σ_x (Baustein 5) enthält schon etwas Marktschwankung je Jahrgang ⇒ Gesamtstreuung leicht überzeichnet.
        mw = np.log(closes[MARKET_TICKER].dropna().resample("W-FRI").last()).diff().dropna()
        var_m = float(mw.var() * 52)
        f = np.sqrt(var_m / p.horizon_years) * _rng(p.seed, "markt").standard_normal(len(R))
        schocks["markt"] = f
        m = np.maximum(1 + np.median(R, axis=0), 1e-9) ** (1 / p.horizon_years) - 1
        R = (1 + R) * np.maximum((1 + m[None, :] + bt["beta"][None, :] * f[:, None]) / (1 + m[None, :]), 0.0) \
            ** p.horizon_years - 1
        R = np.column_stack([R, np.maximum(1 + p.etf + f, 0.0) ** p.horizon_years - 1])
        # Kein Gratis-Vorteil durch Streuung: Aktie mit Vorsprung v hat den erwarteten Vermögenszuwachs des ETF mal
        # ((1 + ETF + v)/(1 + ETF))^h. v = Median-Vorsprung nach Baustein 3. Ohne das wäre ein Korb riskanter Aktien
        # (Mittel ≫ Median) immer besser als der Index, der dieselben Gewinner schon enthält. Folge: Median der
        # Aktie < ETF – wie im Labor (Median-Aktie −8 % p. a. gegen den Index, großteils dieser Abstand).
        r_etf = p.etf
        v = m - r_etf
        ziel = np.mean(1 + R[:, -1]) * ((1 + r_etf + v) / (1 + r_etf)) ** p.horizon_years
        skal = np.where(rand[:k_akt], 1.0, ziel / np.mean(1 + R[:, :k_akt], axis=0))
        R[:, :k_akt] = (1 + R[:, :k_akt]) * skal[None, :] - 1
        names = list(names) + [ETF_NAME]
        groups = groups + ["ETF"]
        px_eur = np.append(px_eur, float(closes[MARKET_TICKER].dropna().iloc[-1]))
        rand = np.append(rand, False)
    shares = np.array([float(pos.get("stueck") or 0) for pos in positions] + ([etf_stueck] if mit_etf else []))
    total = cash_eur + float(shares @ px_eur)
    w_ist = shares * px_eur / total if total > 0 else np.zeros(len(names))

    # Optimieren → Orders → Titel, deren Order an der Mindestorder scheitert, auf Ist-Gewicht
    # einfrieren und das tatsächlich verfügbare Geld neu verteilen, bis jede Order ausführbar ist.
    lo = np.full(len(names), -p.max_w if p.allow_short else 0.0)
    hi = np.full(len(names), p.max_w)
    if mit_etf:   # Index ohne Einzeltitel-Grenze – oder gar nicht investierbar (nur Messlatte/Marktfaktor)
        lo[-1], hi[-1] = 0.0, (1.0 - p.min_cash) if p.etf_investierbar else 0.0
    # Vorsprung p. a. gegenüber der Markterwartung (rf + erp), aus dem Median der Halte-Rendite (in EUR)
    # Entscheidung (Baustein 1, Nutzerentscheid 18.11.2026): Rendite zum Kurs gegen die ETF-Rendite, für alle Titel gleich.
    # Kein CAPM-Beta in der Hürde: Es misst Schwankung, nicht dauerhaften Verlust, und widersprach der WACC der Bewertung.
    # β und β_z bleiben als gemessenes Risiko (Restrisiko → Treynor–Black-Anker, Anzeige); Marktrisiko trägt die Kovarianz.
    rendite = np.maximum(1 + np.median(R, axis=0), 1e-9) ** (1 / p.horizon_years) - 1
    if mit_etf:   # erwartete Rendite p. a. (Vermögen im Mittel), auf dieselbe Grundlage wie der ETF (= rf + ERP)
        rendite = (np.mean(1 + R, axis=0) / np.mean(1 + R[:, -1])) ** (1 / p.horizon_years) * (1 + p.etf) - 1
    hurdle = np.full(len(names), p.etf)
    edge = rendite - hurdle
    anchor = None
    if p.kappa > 0:
        hi[:k_akt][edge[:k_akt] <= 0] = 0.0                   # nicht unterbewertet ⇒ kein Ziel (ETF ausgenommen)
        # Treynor–Black: Anker ∝ α⁺ / Restrisiko² (viel Alpha bei wenig titelspezifischem Risiko ⇒ viel Gewicht)
        anchor = treynor_black_anchor(np.where(rand[:k_akt], 0.0, edge[:k_akt]), bt["resid_var"], 1.0 - p.min_cash,
                                      passiv=(p.erp, var_m) if mit_etf and p.etf_investierbar else None)
        if mit_etf and not p.etf_investierbar:
            anchor = np.insert(anchor, k_akt, 0.0)            # ETF-Spalte ohne Ankergewicht
    # Konsistenzregel (Nutzerentscheid 18.11.2026, Variante a): Kurs über dem fairen Wert (P50 der Bewertung) ⇒ kein
    # Ziel, nur Abbau. Sonst kauft das Portfolio, was die eigene Bewertung zu teuer findet (Rendite zum Kurs vs. WACC).
    # Toleranzband (30.11.2026, Hysterese): Bestand zwischen P50 und P50 · (1 + Band) wird gehalten (kein Zukauf), erst
    # darüber abgebaut ⇒ Titel mit P50 ≈ Kurs kippen nicht mehr mit jeder Kursbewegung (DATA MODUL 18.11.: −2 %).
    p50_lokal = np.array([v["p50_neu"] for v in valuations])
    ueber_wert = (p50_lokal < px_local) & ~rand[:k_akt]
    im_band = ueber_wert & (w_ist[:k_akt] > 0) & (px_local <= p50_lokal * (1 + p.band_abbau))
    hi[:k_akt][ueber_wert & ~im_band] = 0.0
    hi[:k_akt][im_band] = np.minimum(hi[:k_akt][im_band], w_ist[:k_akt][im_band])
    if (ueber_wert & ~im_band).any():
        warnings.append("Kurs über dem fairen Wert (P50) ⇒ Ziel 0: "
                        + ", ".join(np.array(names[:k_akt])[ueber_wert & ~im_band]) + ".")
    if im_band.any():
        warnings.append(f"Im Toleranzband (Kurs bis {p.band_abbau:.0%} über P50) gehalten, kein Zukauf: "
                        + ", ".join(np.array(names[:k_akt])[im_band]) + ".")
        klein = im_band & (2 * p.gebuehr_eur > p.band_abbau * w_ist[:k_akt] * total)
        if klein.any():
            warnings.append("Band deckt die Rundreise-Gebühr (2 × Gebühr) nicht – Position zu klein: "
                            + ", ".join(np.array(names[:k_akt])[klein]) + ".")
    # Prüfkriterium Baustein 1: Wert-Lesart (P50 vs. Kurs, WACC) und Rendite-Lesart (Rendite zum Kurs vs. ETF) sollen
    # übereinstimmen; Widerspruch = WACC der Bewertung weicht von der ETF-Messlatte ab (Beta/Hebel) ⇒ Bewertung prüfen.
    wert_hoch = np.array([v["p50_neu"] > px for v, px in zip(valuations, px_local)])
    widerspruch = (wert_hoch != (edge[:k_akt] > 0)) & ~rand[:k_akt]
    if widerspruch.any():
        warnings.append("Wert- und Rendite-Lesart widersprechen sich (WACC ≠ ETF-Messlatte, Bewertung prüfen): "
                        + ", ".join(f"{nm} ({'Wert > Kurs' if wh else 'Wert < Kurs'}, Vorsprung {e:+.1%})"
                                    for nm, wh, e in zip(np.array(names[:k_akt])[widerspruch], wert_hoch[widerspruch],
                                                         edge[:k_akt][widerspruch])) + ".")
    named = {g for g in groups if groups.count(g) > 1}
    caps = [([i for i, g in enumerate(groups) if g == name], p.group_cap) for name in sorted(named)]
    lo0, hi0 = lo.copy(), hi.copy()

    def optimize(R_opt):
        lo, hi = lo0.copy(), hi0.copy()
        frozen = rand.copy()
        lo[frozen] = hi[frozen] = w_ist[frozen]
        for _ in range(len(names) + 1):
            w = kelly_weights(R_opt, rf_h, p.fraction, p.max_w, p.min_cash, p.allow_short, lo, hi, caps,
                              kappa=p.kappa, anchor=anchor, horizon=p.horizon_years)
            delta, target = orders(shares, px_eur, cash_eur, w, p.min_order_eur, gebuehr_eur=p.gebuehr_eur)
            # Kauf unter der Mindestorder ⇒ Sparplan (unten), nicht einfrieren; nur zu kleine Verkäufe frieren ein
            new = (delta == 0) & ~np.isclose(w, w_ist, atol=1e-4) & ~frozen & ((w < w_ist) | (p.sparplan_monate <= 0))
            if not new.any():
                break
            frozen |= new
            lo[frozen] = hi[frozen] = w_ist[frozen]
        return w, delta, target, frozen

    w, delta, target, frozen = optimize(R)
    if p.gebuehr_eur > 0 and (delta > 0).any():
        # Gebühr eines Kaufs auf die Zielposition umgelegt (1 € auf 100 € = 1 %), wie die Kaufsteuer; zweiter Lauf.
        # ponytail: Ordergröße aus dem ersten Lauf, kein Fixpunkt; Upgrade, wenn Gewichte zwischen den Läufen > 1 pp springen.
        kosten = np.where(delta > 0, p.gebuehr_eur / np.maximum(w * total, max(p.min_order_eur, 1.0)), 0.0)
        w, delta, target, frozen = optimize((1 + R) * (1 - kosten)[None, :] - 1)
    gebuehren = p.gebuehr_eur * int((delta != 0).sum())
    # Sparplan: gewollte Käufe, die als Einzelorder unter der Mindestorder liegen; aus dem Rest-Cash finanziert
    want = np.where((delta == 0) & (w > w_ist + 1e-4) & ~frozen, (w - w_ist) * total, 0.0)
    if p.sparplan_monate <= 0:
        want[:] = 0.0
    rest = max(cash_eur - float((delta * px_eur).sum()) - gebuehren, 0.0)
    if want.sum() > rest:
        want *= rest / want.sum()
    spar = np.where(want >= max(p.sparplan_monate, 1) * 1.0, want, 0.0)   # TR-Sparplan ab 1 €/Monat
    target = target + spar / px_eur
    if spar.any():
        warnings.append(f"Sparpläne über {p.sparplan_monate} Monate statt Einzelorder (unter der Mindestorder): "
                        + ", ".join(f"{nm} {a / p.sparplan_monate:,.0f} €/Monat" for nm, a in zip(names, spar) if a) + ".")
    if (frozen & ~rand).any():
        warnings.append("Wegen der Mindestorder unverändert gelassen und neu verteilt: "
                        + ", ".join(np.array(names)[frozen & ~rand]) + ".")

    for name, val, px in zip(names, valuations, px_local):
        stored = val["p50_gespeichert"]
        if stored and not faktor and abs(val["p50_neu"] / stored - 1) > REPRO_TOL:
            warnings.append(f"{name}: Neulauf-P50 {val['p50_neu']:.2f} weicht vom gespeicherten "
                            f"{stored:.2f} ab (Engine geändert?).")
        if val["kurs_recherche"] and not 0.5 < px / val["kurs_recherche"] < 2:
            warnings.append(f"{name}: Kurs {px:.2f} passt nicht zum Recherchekurs "
                            f"{val['kurs_recherche']:.2f} – Ticker/Währung prüfen.")
        try:   # Datenstand, nicht Rechendatum: Massen-Neubewertungen setzen stichtag neu (Blume-Lauf 02.12.2026)
            stand = val.get("bilanzstichtag") or val["stichtag"]
            age = (today - date.fromisoformat(stand)).days
            if age > STALE_DAYS:
                warnings.append(f"{name}: Datenstand der Bewertung ist {age} Tage alt ({stand}).")
        except ValueError:
            warnings.append(f"{name}: Stichtag fehlt.")

    # Risikobeitrag (Euler-Zerlegung des Expected Shortfall 5 %): wie viel € jeder Titel zum Verlust in den schlechtesten
    # 5 % der Szenarien beiträgt, relativ zu Cash; Summe = Shortfall des Depots.
    rb_ist, rb_ziel = es_beitrag(R, w_ist, rf_h) * total, es_beitrag(R, w, rf_h) * total

    table = pd.DataFrame({
        "Firma": names[:k_akt],
        "Stand": [v["stand"] for v in valuations],
        "Kurs €": px_eur[:k_akt],
        "Wert P50 €": [v["p50_neu"] * f for v, f in zip(valuations, fx_eur)],
        "Kurs lokal": [f"{px:.2f} {v['waehrung']}" for v, px in zip(valuations, px_local)],
        "Upside P50": [v["p50_neu"] / px - 1 for v, px in zip(valuations, px_local)],
        "EV/EBITDA": ev_ebitda,
        "Faktor ×": tilt,
        "P(Wert>Kurs)": p_wert,
        **{col: np.where(rand[:k_akt], np.nan, [x[k] for x in hr]) if faktor else np.nan       # am Rand: IRR ohne Aussage
           for col, k in (("IRR P50", "irr"), ("IRR EK", "irr_ek"), ("D/E", "d_e"))},
        "E[R] Horizont": R.mean(axis=0)[:k_akt],
        "Rendite p. a.": rendite[:k_akt],                      # Median der Halte-Rendite, annualisiert (EUR)
        "Beta": bt["beta"],
        "Beta-Gewicht Regression": bt["w"],
        "Zins-Beta": bt["beta_z"],
        "Restrisiko p. a.": np.sqrt(bt["resid_var"]),
        "Hürde p. a.": hurdle[:k_akt],
        "Vorsprung p. a.": edge[:k_akt],                       # Rendite zum Kurs − ETF-Rendite
        "Vola p. a.": sigma,
        "Gruppe": groups[:k_akt],
        "Ist-Gewicht": w_ist[:k_akt],
        "Ziel-Gewicht": w[:k_akt],
        "Δ Gewicht": (w - w_ist)[:k_akt],
        "Order Stück": delta[:k_akt],
        "Order €": (delta * px_eur)[:k_akt],
        "Umsetzung": np.where(delta != 0, "Order", np.where(spar > 0, "Sparplan", ""))[:k_akt],
        "Sparplan €/Monat": np.where(spar > 0, spar / max(p.sparplan_monate, 1), np.nan)[:k_akt],
        "Ziel Stück": target[:k_akt],
        "P5-Beitrag Ist €": rb_ist[:k_akt],
        "P5-Beitrag Ziel €": rb_ziel[:k_akt],
    })
    if mit_etf:
        e = k_akt
        table.loc[len(table)] = {
            "Firma": ETF_NAME + ("" if p.etf_investierbar else " – nur Messlatte"), "Kurs €": px_eur[e], "Kurs lokal": f"{px_eur[e]:.2f} EUR", "E[R] Horizont": R[:, e].mean(),
            "Rendite p. a.": rendite[e], "Beta": 1.0, "Hürde p. a.": hurdle[e], "Vorsprung p. a.": edge[e],
            "Vola p. a.": np.sqrt(var_m), "Gruppe": "ETF", "Ist-Gewicht": w_ist[e], "Ziel-Gewicht": w[e],
            "Δ Gewicht": w[e] - w_ist[e], "Order Stück": delta[e], "Order €": delta[e] * px_eur[e],
            "Umsetzung": "Order" if delta[e] != 0 else ("Sparplan" if spar[e] > 0 else ""),
            "Sparplan €/Monat": spar[e] / max(p.sparplan_monate, 1) if spar[e] > 0 else np.nan, "Ziel Stück": target[e],
            "P5-Beitrag Ist €": rb_ist[e], "P5-Beitrag Ziel €": rb_ziel[e]}
    # Cash-Zeile: Ziel = was der Optimizer übrig lässt; Order € = Cash-Veränderung durch Orders und Gebühren
    cash_order = -float((delta * px_eur).sum()) - float(spar.sum()) - gebuehren
    table.loc[len(table)] = {
        "Firma": "Cash (EUR)", "Ist-Gewicht": cash_eur / total if total > 0 else 0.0,
        "Ziel-Gewicht": 1.0 - float(w.sum()),
        "Δ Gewicht": 1.0 - float(w.sum()) - (cash_eur / total if total > 0 else 0.0),
        "Order €": cash_order,
    }

    # Steuer (Aktienverlusttopf): Veräußerungsgewinne der Verkäufe verbrauchen den Topf, Verluste füllen ihn.
    # Dividenden verrechnet der Aktienverlusttopf nicht. ponytail: Wert des Steueraufschubs fehlt, solange der Topf
    # die Gewinne deckt (Depot ≪ Topf); nötig, sobald Gewinne den Topf erreichen.
    einstand = np.array([float(pos.get("einstand_eur") or np.nan) for pos in positions] + ([np.nan] if mit_etf else []))
    gewinn = np.where(delta < 0, (px_eur - einstand) * -delta, 0.0)
    table.insert(table.columns.get_loc("Order €") + 1, "Gewinn Verkauf €",
                 np.r_[np.where(delta < 0, gewinn, np.nan), np.nan])
    g_sum = float(np.nansum(gewinn))
    steuer = {"topf_vorher": verlusttopf_eur, "gewinne": g_sum, "topf_nachher": verlusttopf_eur - g_sum}
    if np.isnan(gewinn[delta < 0]).any():
        warnings.append("Einstand fehlt bei Verkäufen: " + ", ".join(np.array(names)[(delta < 0) & np.isnan(einstand)])
                        + " – Topf-Verbrauch unvollständig.")
    if g_sum > verlusttopf_eur:
        warnings.append(f"Verkaufsgewinne {g_sum:,.0f} € übersteigen den Verlusttopf {verlusttopf_eur:,.0f} € – "
                        f"≈ {0.26375 * (g_sum - verlusttopf_eur):,.0f} € Steuer (KapESt + Soli).")

    W = {"Ist": wealth(R, w_ist, rf_h) * total, "Ziel": wealth(R, w, rf_h) * total - gebuehren * (1 + rf_h)}

    def stats(arr):
        return {"p5": float(np.percentile(arr, 5)), "p50": float(np.median(arr)),
                "p95": float(np.percentile(arr, 95)), "mean": float(arr.mean()), "start": total}

    stress = None
    if schocks:
        # Stresstest aus den Szenarien selbst: Zeilen, in denen der Schock im äußeren 5-%-Band liegt (Zinsen hoch,
        # Markt tief, Branche liegt daneben). Median-Endvermögen dort gegen den Median aller Szenarien.
        def band(x, hoch):
            return x >= np.quantile(x, 0.95) if hoch else x <= np.quantile(x, 0.05)
        szen = [("Zinsen steigen (oberste 5 % der Zinsschocks)", band(schocks["zins"], True))]
        if "markt" in schocks:
            szen.append(("Weltmarkt fällt (unterste 5 %)", band(schocks["markt"], False)))
        aktiv = {key for key, a, b_ in zip(keys, w_ist, w) if a > 1e-4 or b_ > 1e-4}   # Branchen mit Gewicht
        szen += [(f"Modell liegt bei {k.split('|', 1)[1]} daneben (unterste 5 %)", band(v, False))
                 for k, v in sorted(schocks.items()) if k.startswith("branche|") and k.split("|", 1)[1] in aktiv]
        med = {"Ist": float(np.median(W["Ist"])), "Ziel": float(np.median(W["Ziel"]))}
        stress = pd.DataFrame([
            {"Szenario": nm, "Ist €": stress_median(R, w_ist, rf_h, m) * total,
             "Ziel €": stress_median(R, w, rf_h, m) * total - gebuehren * (1 + rf_h)} for nm, m in szen])
        stress["Ist Δ €"] = stress["Ist €"] - med["Ist"]
        stress["Ziel Δ €"] = stress["Ziel €"] - med["Ziel"]

    if gebuehren:
        warnings.append(f"Ordergebühren: {int(round(gebuehren / p.gebuehr_eur))} Orders × {p.gebuehr_eur:.2f} € = "
                        f"{gebuehren:.2f} € (im Cash berücksichtigt).")
    sample = {k: v[:: max(1, len(v) // 5000)] for k, v in W.items()}   # für Diagramme
    etf_kurs = float(closes[MARKET_TICKER].dropna().iloc[-1]) if MARKET_TICKER in closes else float("nan")
    return Result(table, stats(W["Ist"]), stats(W["Ziel"]), corr, warnings, sample, steuer, stress, etf_kurs, gebuehren)


# ── Kurs-Trigger (Stufe 2, 30.11.2026) ───────────────────────────────────────────────────────

def _kurs_bei(m_ziel, median_pa, px0: float, obere: float | None = None, tol: float = 1e-5, max_iter: int = 40) -> float:
    """Kurs, bei dem die Median-Rendite p. a. *median_pa(x)* = *m_ziel* (fällt mit dem Kurs), zwischen px0/4 und 4·px0
    (bzw. *obere*, wenn die Wurzel bekanntlich darunter liegt). Regula falsi (Illinois) in log(Kurs): m ist dort fast
    linear ⇒ ~5 Auswertungen statt ~16 bei Bisektion. Außerhalb ⇒ Rand (0 bzw. inf); IRR unbrauchbar ⇒ NaN."""
    hoch = obere if obere else px0 * 4
    b = np.log(hoch)
    fb = median_pa(hoch) - m_ziel
    # Unterer Rand: bei sehr tiefem Kurs übersteigt die Nettokasse den Börsenwert (IRR am Rand, z. B. Autobauer)
    # ⇒ zum Kurs hin rücken, bis die IRR aussagekräftig ist.
    for teiler in (4.0, 2.0, 1.25, 1.0):
        a = np.log(min(px0, hoch) / teiler)
        fa = median_pa(np.exp(a)) - m_ziel
        if np.isfinite(fa):
            break
    if not (np.isfinite(fa) and np.isfinite(fb)):
        return float("nan")
    if fa < 0:
        return 0.0          # selbst zu einem Viertel des Kurses kein Vorsprung
    if fb > 0:
        return float("inf")
    c, seite = (a + b) / 2, 0
    for _ in range(max_iter):
        c = (a * fb - b * fa) / (fb - fa) if fb != fa else (a + b) / 2
        fc = median_pa(np.exp(c)) - m_ziel
        if not np.isfinite(fc):
            return float("nan")
        if abs(fc) < tol or b - a < 1e-6:
            break
        if fc > 0:          # Wurzel rechts von c
            a, fa = c, fc
            if seite == 1:
                fb /= 2     # Illinois: festhängendes Ende halbieren
            seite = 1
        else:
            b, fb = c, fc
            if seite == -1:
                fa /= 2
            seite = -1
    return float(np.exp(c))


def kurs_trigger(positions: list[dict], valuations: list[dict], table: pd.DataFrame, p: Params) -> pd.DataFrame:
    """Kauf- und Verkaufsgrenze je Titel (Faktor-Modus), in lokaler Währung und EUR, wie `rebalance` entscheidet:
      Kauf, solange Kurs < P50 (Regel a) und Vorsprung > 0. Vorsprung nach Baustein 3 = k · (m − ETF), Kosten
      (Kaufsteuer, Gebühr F / Order €) unverkürzt danach ⇒ nötige Median-Rendite m* = ETF + ((1+ETF)/(1−Kosten)^(1/h) − 1 − ETF)/k.
      Verkauf (nur Bestand): Kurs > P50 · (1 + Band) oder Vorsprung ≤ 0 (ohne Gebühr), plus Gebühr / Positionswert.
    Median der Halte-Rendite ohne Branchen-/Zins-/Titelstreuung (mittelwertfrei, verschiebt den Median kaum).
    # ponytail: ~7 hold_returns-Aufrufe je Grenze, seriell; nur auf Knopfdruck, Laufzeit wächst mit der Titelzahl."""
    valuations, _ = je_aktie(positions, valuations)
    t = table.set_index("Firma")
    etf, h, k = p.etf, p.horizon_years, max(p.k_vorsprung, 1e-6)
    rows = []
    for pos, v in zip(positions, valuations):
        if pos["firma"] not in t.index or "results" not in v:
            continue
        r = t.loc[pos["firma"]]
        fx = r["Wert P50 €"] / v["p50_neu"] if v["p50_neu"] else 1.0
        px0 = r["Kurs €"] / fx
        rf_c = {"USD": p.rf_usd, "JPY": p.rf_jpy}.get(v["waehrung"], p.rf)
        kd, _ = kd_after_tax(v.get("kd"), rf_c, p.kd_spread)
        par = (1 + p.rf) / (1 + rf_c)                         # Zinsparität p. a. (USD/JPY → EUR)
        cache: dict[float, float] = {}

        def median_pa(x, v=v, kd=kd, par=par, cache=cache):
            if x not in cache:
                hr = hold_returns(v["results"], x, kd, h)
                cache[x] = (float("nan") if hr["am_rand"] > RAND_MAX_ANTEIL else
                            max(1 + float(np.median(hr["R"])), 1e-9) ** (1 / h) * par - 1)
            return cache[x]

        def m_noetig(kosten):
            return etf + ((1 + etf) / max(1 - kosten, 1e-9) ** (1 / h) - 1 - etf) / k

        steuer = float(pos.get("kaufsteuer_pct") or 0) / 100
        order = float(r["Order €"]) if r["Order €"] > 0 else 0.0
        sparplan = r.get("Umsetzung") == "Sparplan"
        c_kauf = 0.0 if sparplan else p.gebuehr_eur / max(order, p.min_order_eur, 1.0)
        def grenze(deckel, m_ziel):   # min(deckel, Kurs mit m = m_ziel); Vorsprung schon am Deckel ⇒ eine Auswertung
            f = median_pa(deckel)
            if not np.isfinite(f):
                return float("nan")
            return deckel if f >= m_ziel else _kurs_bei(m_ziel, median_pa, px0, obere=deckel)

        kauf = grenze(v["p50_neu"], m_noetig(steuer + c_kauf)) if v["p50_neu"] > 0 else 0.0
        wert = float(pos.get("stueck") or 0) * float(r["Kurs €"])
        verkauf = float("nan")
        if wert > 0 and v["p50_neu"] > 0:
            verkauf = grenze(v["p50_neu"] * (1 + p.band_abbau), m_noetig(steuer)) * (1 + p.gebuehr_eur / wert)
        rows.append({"Firma": pos["firma"], "Ticker": pos["ticker"], "Währung": v["waehrung"], "Kurs": px0,
                     "Kauflimit": kauf, "Verkaufslimit": verkauf,
                     "Kauflimit €": kauf * fx, "Verkaufslimit €": verkauf * fx,
                     "Abstand Kauf": kauf / px0 - 1, "Abstand Verkauf": verkauf / px0 - 1,
                     "Gebühr im Limit": c_kauf, "Bestand": wert > 0})
    return pd.DataFrame(rows)


# ── Entscheidungsjournal (Stufe 4, 30.11.2026) ───────────────────────────────────────────────

JOURNAL_DATEI = "depot_journal.csv"
JOURNAL_COLS = ["datum", "firma", "ticker", "kurs_eur", "p50_eur", "rendite_pa", "vorsprung_pa", "ist_w", "ziel_w",
                "order_eur", "etf_kurs", "kappa", "k", "band", "gebuehr"]


def journal_path(depot_path: str | Path) -> Path:
    return Path(depot_path).parent / JOURNAL_DATEI


def journal_append(path: str | Path, positions: list[dict], res: Result, p: Params, today: date | None = None) -> int:
    """Schreibt je Titel des Laufs eine Zeile ins Journal (Semikolon-CSV); ein Lauf vom selben Tag wird ersetzt
    (die Auswertung zählt ohnehin nur den letzten je Tag, so wächst die Datei bei automatischem Festhalten nicht).
    Rückgabe: Anzahl Zeilen des Laufs."""
    today = today or date.today()
    tick = {pos["firma"]: pos["ticker"] for pos in positions}
    t = res.table[res.table["Firma"].isin(tick)]
    new = pd.DataFrame({
        "datum": today.isoformat(), "firma": t["Firma"], "ticker": t["Firma"].map(tick), "kurs_eur": t["Kurs €"],
        "p50_eur": t["Wert P50 €"], "rendite_pa": t["Rendite p. a."], "vorsprung_pa": t["Vorsprung p. a."],
        "ist_w": t["Ist-Gewicht"], "ziel_w": t["Ziel-Gewicht"], "order_eur": t["Order €"], "etf_kurs": res.etf_kurs,
        "kappa": p.kappa, "k": p.k_vorsprung, "band": p.band_abbau, "gebuehr": p.gebuehr_eur})[JOURNAL_COLS]
    path = Path(path)
    alt = load_journal(path)
    alt = alt[alt["datum"].astype(str) != today.isoformat()]
    pd.concat([alt, new] if not alt.empty else [new], ignore_index=True).to_csv(path, sep=";", index=False,
                                                                                 encoding="utf-8")
    return len(new)


def load_journal(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    return pd.read_csv(path, sep=";", encoding="utf-8") if path.exists() else pd.DataFrame(columns=JOURNAL_COLS)


# Quellensteuer auf Dividenden, die endgültig verloren ist (Nutzerentscheid 30.11.2026, Fall B: Dividenden unter dem
# Sparerpauschbetrag ⇒ keine deutsche Steuer, auf die angerechnet werden könnte ⇒ ganze Quellensteuer verloren, solange
# nicht zurückgefordert). Satz nach Sitz der Gesellschaft. DE 0: Freistellungsauftrag deckt die Dividende.
# Prüfstand 30.11.2026: FR 12,8 % (seit 2018 für Privatanleger; TR nur mit französischer Verwahrkette, sonst mehr),
# GB 0, IE 25 % (ohne Formular V2A) bestätigt (test.de, revenue.ie, Finanztip); US 15 % (mit W-8BEN) bekannt;
# JP, ES, IT, NL, AU Normalsätze UNGEPRÜFT. Bei Fall A (Dividenden > Pauschbetrag) wäre nur der Teil über 15 % verloren.
QUELLENSTEUER = {"US": 0.15, "FR": 0.128, "ES": 0.19, "IT": 0.26, "NL": 0.15, "JP": 0.15315, "GB": 0.0, "AU": 0.0,
                 "IE": 0.25, "IL": 0.25, "DE": 0.0}
_SUFFIX_LAND = {".DE": "DE", ".F": "DE", ".PA": "FR", ".MI": "IT", ".MC": "ES", ".AS": "NL", ".T": "JP"}
# Sitz ≠ Börsenplatz: US-ADRs ausländischer Firmen, niederländische SE/N.V. in Paris/Mailand, britische PLC in Amsterdam
_SITZ = {"SHEL": "GB", "BP": "GB", "BHP": "AU", "TTE": "FR", "LIN": "IE", "MDT": "IE", "CHKP": "IL",
         "AIR.PA": "NL", "STLAM.MI": "NL", "UNA.AS": "GB", "VODI.DE": "GB"}


def quellensteuer(ticker: str) -> float:
    """Verlorene Quellensteuer je Ticker (Fall B); unbekannte Endung ⇒ US (Börsenplatz ohne Endung)."""
    land = _SITZ.get(ticker) or next((l for s, l in _SUFFIX_LAND.items() if ticker.endswith(s)), "US")
    return QUELLENSTEUER.get(land, 0.15)


def kurse_eur_tr(roh: pd.DataFrame, bereinigt: pd.DataFrame, waehrung: dict[str, str]) -> pd.DataFrame:
    """Netto-Total-Return-Reihen in EUR je Ticker plus „ETF“ (Weltmarkt, thesaurierend) fürs Journal:
    Kurs (roh, EUR) × (bereinigt/roh)^(1 − Quellensteuer). bereinigt/roh ist der kumulierte Dividendenfaktor; der
    Exponent behält von jeder Ausschüttung den Nettoanteil (Verhältnis zweier Tage ≈ 1 + Dividende · (1 − q))."""
    out = {}
    for t, c in waehrung.items():
        if t in roh and t in bereinigt:
            div = (bereinigt[t] / roh[t]).ffill()
            out[t] = to_eur(roh, t, c) * div ** (1 - quellensteuer(t))
    if MARKET_TICKER in bereinigt:
        out["ETF"] = bereinigt[MARKET_TICKER]
    return pd.DataFrame(out)


def journal_titel(journal: pd.DataFrame, kurse: pd.DataFrame, datum: str) -> pd.DataFrame:
    """Je Titel eines festgehaltenen Laufs: erwarteter Vorsprung gegen die tatsächliche Überrendite zum ETF, beide auf
    derselben Zeitbasis – Grundlage des Treffsicherheits-Diagramms. Unter einem Jahr kumuliert seit dem Lauf (die
    Erwartung wird heruntergerechnet), ab einem Jahr p. a. (Aktie und ETF je für sich annualisiert); ``attrs["pa"]``
    sagt, welche. *kurse* wie journal_auswertung."""
    g = journal[journal["datum"].astype(str) == str(datum)].drop_duplicates("firma", keep="last")
    tag = pd.Timestamp(str(datum))
    if g.empty or kurse.empty or "ETF" not in kurse or tag < kurse.index[0]:
        return pd.DataFrame()
    damals, jetzt = kurse.loc[:tag].ffill().iloc[-1], kurse.ffill().iloc[-1]
    g = g[g["ticker"].isin(kurse.columns) & g["ticker"].map(lambda t: np.isfinite(damals.get(t, np.nan)))]
    jahre = (kurse.index[-1] - tag).days / 365.25
    pa = jahre >= 1
    r = (jetzt[g["ticker"]] / damals[g["ticker"]]).to_numpy(float) - 1
    r_etf = float(jetzt["ETF"] / damals["ETF"] - 1)
    erwartet = g["vorsprung_pa"].to_numpy(float)
    if pa:
        r, r_etf = (1 + r) ** (1 / jahre) - 1, (1 + r_etf) ** (1 / jahre) - 1
    else:  # ponytail: Vorsprung baut sich gleichmäßig auf; in Wahrheit schließt sich eine Lücke sprunghaft
        erwartet = (1 + erwartet) ** max(jahre, 0) - 1
    out = pd.DataFrame({"Firma": g["firma"].to_numpy(), "Erwartet": erwartet, "Überrendite": r - r_etf,
                        "Ist-Gewicht": g["ist_w"].to_numpy(), "Ziel-Gewicht": g["ziel_w"].to_numpy()})
    out.attrs["pa"] = pa
    return out


def journal_auswertung(journal: pd.DataFrame, kurse: pd.DataFrame, today: date | None = None) -> pd.DataFrame:
    """Je festgehaltenem Lauf: Rendite seitdem inkl. Dividenden nach Quellensteuer (EUR) von Ziel-, Ist- und ETF-Depot
    (Cash 0 %) und die Rangkorrelation von Vorsprung und tatsächlicher Überrendite gegen den ETF. *kurse* =
    kurse_eur_tr(...) ab dem ältesten Lauf: Rendite = letzter Wert / Wert am Lauftag. Mehrere Läufe an einem Tag:
    je Titel zählt der letzte.
    # ponytail: Schlusskurs des Lauftags statt Uhrzeit des Klicks; deutsche Steuer nicht abgezogen (Vergleich vor
    # Abgeltungsteuer, ETF ebenso)."""
    today = today or date.today()
    if journal.empty or kurse.empty:
        return pd.DataFrame()
    journal = journal.drop_duplicates(["datum", "firma"], keep="last")
    jetzt = kurse.ffill().iloc[-1]
    rows = []
    for datum, g in journal.groupby("datum"):
        tag = pd.Timestamp(str(datum))
        if tag < kurse.index[0]:
            continue
        damals = kurse.loc[:tag].ffill().iloc[-1]
        g = g[g["ticker"].isin(kurse.columns) & g["ticker"].map(lambda t: np.isfinite(damals.get(t, np.nan)))]
        if g.empty:
            continue
        r = (jetzt[g["ticker"]] / damals[g["ticker"]]).to_numpy() - 1
        r_etf = float(jetzt["ETF"] / damals["ETF"] - 1) if "ETF" in kurse else np.nan
        ueber = pd.Series(r - r_etf)
        rows.append({"Datum": datum, "Tage": (today - date.fromisoformat(str(datum))).days, "Titel": len(g),
                     "Ziel-Depot": float(g["ziel_w"].to_numpy() @ r), "Ist-Depot": float(g["ist_w"].to_numpy() @ r),
                     "ETF": r_etf,
                     # Auswahl: Aktienteil des Ziel-Depots gegen denselben Anteil im ETF (Cash-Quote herausgerechnet)
                     "Auswahl vs. ETF": float(g["ziel_w"].to_numpy() @ r) - r_etf * float(g["ziel_w"].sum()),
                     "Rangkorr. Vorsprung/Überrendite": float(pd.Series(g["vorsprung_pa"].to_numpy()).corr(ueber, method="spearman"))
                     if len(g) >= 3 else np.nan})
    return pd.DataFrame(rows)
