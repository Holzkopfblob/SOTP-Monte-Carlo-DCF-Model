"""
Rückblick-Labor (Baustein 6, Plan: Vault 06_INVEST/SOTP-Modell/Plan Rückblick-Labor (Baustein 6).md).

Misst die Quoten des Modells: Eine schlanke Bewertung mit derselben Engine wird rückwirkend auf US-Firmen angewandt
(Stichtag 30.06. eines Jahres t, Zahlen des Geschäftsjahres t−1, Basisraten nur aus Jahren ≤ t−1) und mit dem
verglichen, was danach geschah.

Firmenebene statt Aktie: Preis = Börsenwert des Streubesitzes am 30.06. (dei:EntityPublicFloat, liegt auch für später
verschwundene Firmen vor), Aktienzahl 1. Ergebnis = Aktionärsrendite der Firma über h Jahre: Public Float t+h plus
Dividenden und Rückkäufe minus Kapitalerhöhungen. So sind Überlebende und Abgänge gleich gemessen.

Entscheidungsgröße wie im Portfolio (Baustein 1): Eigenkapitalrendite zum Kurs r_E = r + D/E·(r − k_d) gegen die
ETF-Rendite damals (rf 10 J. + implizite ERP von Damodaran zum Jahresende t−1 − TER des ETF), wie die App
(Nutzerentscheid 04.12.2026; vorher rf 3 J. ohne TER).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from application.research_kit import FEST, PERT, build_config, d, fade_pert, segment
from domain.beta import ETF_TER
from domain.base_rates import G_EDGES, M_EDGES, S_EDGES, bucket, conditional, outcomes, sektor
from domain.irr import R_MAX, equity_at, implied_irr
from infrastructure.config_io import build_simulation_config
from infrastructure.monte_carlo_engine import MonteCarloEngine

# Damodaran, histimpl.html (Jan. 2026), Spalte „Implied ERP (FCFE)“, Jahresende [primär, per Abruf 18.11.2026]
ERP_JAHRESENDE = {2011: 6.01, 2012: 5.78, 2013: 4.96, 2014: 5.78, 2015: 6.12, 2016: 5.69, 2017: 5.08, 2018: 5.96,
                  2019: 5.20, 2020: 4.72, 2021: 4.24, 2022: 5.94, 2023: 4.60, 2024: 4.33, 2025: 4.23}
KD_SPREAD, KD_TAX = 1.5, 0.25      # wie die Portfolio-Pauschale (rf + 1,5 %)·0,75
LAMBDA, G_TERM = 0.45, 2.5
H_BASIS = 3                        # Basisraten-Horizont (Jahre); 5 J. wäre vor 2015 nicht zeitpunktgenau verfügbar
CAGR_Q = np.arange(5, 100, 5)      # gespeicherte Quantile der Modell-Umsatz-CAGR (5 J.) für die Kalibrierung


def faelle(panel: pd.DataFrame, lab: pd.DataFrame, t: int, min_umsatz: float = 5e8) -> pd.DataFrame:
    """Fälle zum Stichtag 30.06.t: Geschäftsjahr t−1 (Umsatz ≥ *min_umsatz*), Public Float am 30.06.t, ohne Finanzwerte."""
    b = panel[panel.jahr == t - 1][["cik", "name", "sic", "umsatz", "ebit", "da", "capex"]]
    alt = lab[lab.jahr == t - 1].set_index("cik").get("capex_alt")
    if alt is not None:                  # Capex unter anderen Tags (nur im Labor, Basisraten der App unberührt)
        b = b.assign(capex=b.capex.fillna(b.cik.map(alt)))
    vj = panel[panel.jahr == t - 2][["cik", "umsatz"]].rename(columns={"umsatz": "umsatz_vj"})
    nd = lab[lab.jahr == t - 1][["cik", "nettoschulden"]]
    pf = lab[lab.jahr == t][["cik", "public_float"]]
    f = b.merge(vj, on="cik", how="left").merge(nd, on="cik", how="left").merge(pf, on="cik", how="inner")
    f["sektor"] = f.sic.map(sektor)
    f = f[(f.umsatz >= min_umsatz) & (f.sektor != "Finanz") & (f.public_float > 0)
          & f[["ebit", "da", "capex"]].notna().all(axis=1)].copy()
    f["marge"] = (f.ebit + f.da) / f.umsatz
    f["g_vj"] = f.umsatz / f.umsatz_vj - 1
    # ohne Schuldenangabe kein Fall: schuldenfrei rechnen hieße, verschuldete Firmen als Schnäppchen zu zeigen
    f = f[f.nettoschulden.notna()]
    return f[(f.marge > -0.5) & (f.marge < 0.9)].reset_index(drop=True)


def basisraten(panel: pd.DataFrame, t: int) -> pd.DataFrame:
    """Ergebnisse über H_BASIS Jahre, die am Stichtag t schon bekannt waren (Ende ≤ t−1)."""
    return outcomes(panel[panel.jahr <= t - 1], H_BASIS)


def light_config(fall: pd.Series, ob: pd.DataFrame, t: int, n_sim: int = 2000) -> dict:
    """Ein-Segment-Bewertung (Mio. USD) aus dem 10-K t−1 und den Basisraten; Preis = Public Float, Aktien = 1."""
    bed = dict(sektor=fall.sektor, groesse=int(bucket([fall.umsatz], S_EDGES)[0]),
               g_start=int(bucket([fall.g_vj], G_EDGES)[0]) if np.isfinite(fall.g_vj) else None,
               m_start=int(bucket([fall.marge], M_EDGES)[0]))
    g, _ = conditional(ob, "cagr", **bed)
    dm, _ = conditional(ob, "dm", **bed)
    g5, g50, g95 = np.percentile(g, [5, 50, 95]) * 100
    d5, d50, d95 = np.percentile(dm, [5, 50, 95]) * 100
    m0 = fall.marge * 100
    da = max(fall.da / fall.umsatz * 100, 0.1)
    cx = max(fall.capex / fall.umsatz * 100, 0.1)
    # ponytail: Endwert-Capex grob = D&A + halbe Lücke (mind. D&A·1,1, sonst wächst der Endwert ohne Investition)
    cx_t = max(da * 1.1, da + 0.5 * (cx - da))
    tax = 30.0 if t <= 2017 else 24.0          # vor/nach US-Steuerreform 2018, Bund + Staaten effektiv
    em_t = sorted([m0 + d5, m0 + d50, m0 + d95])
    seg = segment(0, "Firma", fall.umsatz / 1e6, 10, LAMBDA,
                  fade_pert(g50, G_TERM, LAMBDA, max((g95 - g5) / 2, 1.0)), (FEST, round(m0, 2)),
                  (PERT, round(em_t[0], 2), round(em_t[1], 2), round(em_t[2] + 1e-3, 2)),
                  (FEST, round(da, 2)), (FEST, round(da, 2)), (FEST, tax), (FEST, tax),
                  (FEST, round(cx, 2)), (FEST, round(cx_t, 2)), (FEST, 10.0), (FEST, 10.0),
                  (FEST, 8.0), (PERT, 1.5, G_TERM, 3.0))
    bridge = {**d("bridge_cc", FEST, 0.0), **d("bridge_cd", FEST, 8.0), **d("bridge_nd", FEST, fall.nettoschulden / 1e6),
              **d("bridge_sh", FEST, 1.0), **d("bridge_mi", FEST, 0.0), **d("bridge_pn", FEST, 0.0),
              **d("bridge_no", FEST, 0.0), **d("bridge_as", FEST, 0.0), "setup_ext_bridge": True}
    return build_config(company=str(fall.cik), ccy="USD", kurs=fall.public_float / 1e6, stichtag=f"{t}-06-30",
                        stand="Labor", basis=f"FY{t - 1}", bilanz=f"{t - 1}-12-31", segments=[seg], bridge=bridge,
                        corr={}, quellen={}, qv={}, szenarien=[], kd=(KD_SPREAD, KD_TAX * 100), n_sim=n_sim)


def bewerte(fall: pd.Series, ob: pd.DataFrame, t: int, rf: float, n_sim: int = 2000, cfg: dict | None = None) -> dict:
    """Engine-Lauf und Kennzahlen eines Falls (Anteile, nicht %). *rf*: US-Treasury 10 J. am Stichtag."""
    cfg = cfg or light_config(fall, ob, t, n_sim)          # Labor v2 gibt seine eigene Konfiguration mit
    res = MonteCarloEngine(build_simulation_config(cfg)).run()
    preis = fall.public_float / 1e6
    r = implied_irr(res, preis)
    d_e = fall.nettoschulden / fall.public_float
    kd = (rf + KD_SPREAD / 100) * (1 - KD_TAX)
    r_e = np.maximum(r + d_e * (r - kd), -0.99)
    etf = rf + ERP_JAHRESENDE[t - 1] / 100 - ETF_TER
    wert = equity_at(res, np.full(len(r), etf))
    det = next(iter(res.segment_cashflows.values()))
    cagr5 = (det.revenue[:, 4] / det.base_revenue) ** (1 / 5) - 1
    return {"cik": int(fall.cik), "t": t, "name": fall["name"], "sektor": fall.sektor, "umsatz": fall.umsatz,
            "public_float": fall.public_float, "nettoschulden": fall.nettoschulden, "rf": rf, "etf": etf,
            "rf_laufzeit": RF_LAUFZEIT,
            **{f"irr_p{q}": float(np.percentile(r, q)) for q in (5, 25, 50, 75, 95)},
            **{f"re_p{q}": float(np.percentile(r_e, q)) for q in (5, 25, 50, 75, 95)},
            "vorsprung": float(np.median(r_e) - etf), "wert_kurs_p50": float(np.median(wert) / preis),
            "am_rand": float(np.mean(r >= R_MAX - 1e-6)),
            "cagr5_q": np.percentile(cagr5, CAGR_Q).round(5).tolist(),
            # Live-k (Plan 2026-12-14): Jahr-1-Wachstum, Rang des Ist-Werts ⇒ Brücke γ von Prognosegüte zu k
            "g1_q": np.percentile(det.revenue[:, 0] / det.base_revenue - 1, CAGR_Q).round(5).tolist()}


RF_LAUFZEIT = 10   # Jahre; Fälle mit anderer (oder fehlender) Laufzeit rechnet auf_zins_umrechnen um


def auf_zins_umrechnen(df: pd.DataFrame, rf: dict[int, float]) -> pd.DataFrame:
    """Gespeicherte Fälle auf einen anderen Zins je Jahrgang umrechnen, ohne neuen Engine-Lauf: Die IRR r hängt nicht
    vom Zins ab, r_E = max(r + D/E·(r − k_d), −0,99) ist monoton in r ⇒ Perzentile von r_E exakt aus denen von r
    (bei D/E < −1, also Nettokasse > Börsenwert, kehrt sich die Reihenfolge um). Vorsprung = Median r_E − ETF neu.
    wert_kurs_p50 (Abzinsung mit der ETF-Rendite) bräuchte die Engine ⇒ leer; keine Kalibrierung nutzt es."""
    alt = df.get("rf_laufzeit", pd.Series(np.nan, index=df.index)).ne(RF_LAUFZEIT) & df["t"].isin(list(rf))
    if "irr_p50" in df:
        alt &= df["irr_p50"].notna()
    if not alt.any():
        return df
    df = df.copy()
    x = df.loc[alt]
    r_neu = x["t"].map(rf)
    d_e = x["nettoschulden"] / x["public_float"]
    kd = (r_neu + KD_SPREAD / 100) * (1 - KD_TAX)
    for q in (5, 25, 50, 75, 95):
        r = np.where(1 + d_e >= 0, x[f"irr_p{q}"], x[f"irr_p{100 - q}"])
        df.loc[alt, f"re_p{q}"] = np.maximum(r + d_e * (r - kd), -0.99)
    df.loc[alt, "rf"] = r_neu
    df.loc[alt, "etf"] = r_neu + x["t"].map(lambda t: ERP_JAHRESENDE[t - 1] / 100) - ETF_TER
    df.loc[alt, "vorsprung"] = df.loc[alt, "re_p50"] - df.loc[alt, "etf"]
    df.loc[alt, "wert_kurs_p50"] = np.nan
    df.loc[alt, "rf_laufzeit"] = RF_LAUFZEIT
    return df


def ergebnisse(panel: pd.DataFrame, lab: pd.DataFrame, t: int, h: int = 5) -> pd.DataFrame:
    """Tatsächliche Aktionärsrendite je Firma von 30.06.t bis 30.06.t+h (bzw. bis zum letzten Public Float):
    (Float_Ende + Σ Dividenden + Rückkäufe − Emissionen) / Float_t. Dazu Umsatz-CAGR FY t−1 → t−1+h.
    ponytail: Ausschüttungen der Kalenderjahre t … t+h−1 ohne Wiederanlage (Index mit Wiederanlage ⇒ leicht konservativ)."""
    pf = lab.pivot_table(index="cik", columns="jahr", values="public_float")
    pay = lab.assign(netto=lab.dividenden.fillna(0) + lab.rueckkauf.fillna(0) - lab.emission.fillna(0)) \
        .pivot_table(index="cik", columns="jahr", values="netto").fillna(0.0)
    rev = panel.pivot_table(index="cik", columns="jahr", values="umsatz")
    out = []
    for cik in pf.index[pf.get(t, pd.Series(dtype=float)).reindex(pf.index).notna()]:
        jahre = [y for y in range(t + 1, t + h + 1) if y in pf.columns and np.isfinite(pf.at[cik, y])]
        ende = max(jahre) if jahre else t
        aus = sum(pay.at[cik, y] for y in range(t, ende) if cik in pay.index and y in pay.columns)
        rv0, rv1, rvh = (rev.at[cik, y] if cik in rev.index and y in rev.columns else np.nan
                         for y in (t - 1, t, t - 1 + h))
        out.append({"cik": int(cik), "t": t, "float_t": pf.at[cik, t], "float_ende": pf.at[cik, ende],
                    "ende_jahr": ende, "abgang": ende < t + h, "ausschuettung": aus,
                    "umsatz_cagr5": (rvh / rv0) ** (1 / h) - 1 if rv0 and rv0 > 0 and rvh and rvh > 0 else np.nan,
                    "umsatz_g1": rv1 / rv0 - 1 if rv0 and rv0 > 0 and rv1 and rv1 > 0 else np.nan})
    o = pd.DataFrame(out)
    o["tsr_roh"] = (o.float_ende + o.ausschuettung) / o.float_t - 1
    return o


# ── Kalibrierung (Baustein 3 und 5) und Parameterdatei ─────────────────────────────────────────────────────────────

Z90 = 1.645
PARAMETER_DATEI = "labor_parameter.json"      # in <SOTP_DATA>; App und depot_run lesen sie (labor_parameter())
GRENZEN = {"k_vorsprung": (0.0, 1.0), "sigma_idio_5j": (0.05, 0.5), "idio_exponent": (0.0, 1.0)}


def abdeckung(d: pd.DataFrame, sigma: float, bias: float) -> float:
    """Anteil der tatsächlichen Renditen im um σ verbreiterten P5–P95-Band der Rendite zum Kurs (bias abgezogen)."""
    e = d.tsr_pa_vorsichtig - d.re_p50 - bias
    lo = np.sqrt((d.re_p50 - d.re_p5) ** 2 + (Z90 * sigma) ** 2)
    hi = np.sqrt((d.re_p95 - d.re_p50) ** 2 + (Z90 * sigma) ** 2)
    return float(np.mean((e > -lo) & (e < hi)))


def sigma_fuer(d: pd.DataFrame, bias: float, ziel: float = 0.90) -> float:
    a, b = 0.0, 2.0
    for _ in range(50):
        m = (a + b) / 2
        a, b = (m, b) if abdeckung(d, m, bias) < ziel else (a, m)
    return (a + b) / 2


def lad(x: np.ndarray, y: np.ndarray, it: int = 100) -> np.ndarray:
    """Median-Regression y = a + k·x (IRLS); Rückgabe [a, k]. *x* darf mehrspaltig sein ⇒ [a, k₁, k₂, …]."""
    X = np.column_stack([np.ones(len(x)), x])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    for _ in range(it):
        w = 1 / np.maximum(np.abs(y - X @ b), 1e-4)
        b = np.linalg.lstsq(X * w[:, None] ** .5, y * w ** .5, rcond=None)[0]
    return b


def kalibriere(d3: pd.DataFrame, d5: pd.DataFrame) -> dict:
    """Portfolio-Parameter aus den Labor-Fällen mit Ergebnis über 3 und 5 Jahre (labor_auswertung.faelle_mit_ergebnis):
    k = Steigung der Median-Regression Überrendite (5 J.) auf Vorsprung; σ_x(5) und Exponent aus 90-%-Abdeckung."""
    d3, d5 = (x[(x.am_rand <= 0.05) & x.tsr_pa_vorsichtig.notna()] for x in (d3, d5))
    x5 = d5[d5.ueber_vorsichtig.notna()]
    k = float(lad(x5.vorsprung.clip(*x5.vorsprung.quantile([.01, .99])).to_numpy(), x5.ueber_vorsichtig.to_numpy())[1])
    s = {}
    for h, d in ((3, d3), (5, d5)):
        bias = float(np.median(d.tsr_pa_vorsichtig - d.re_p50))
        s[h] = sigma_fuer(d, bias)
    a = float(np.log(s[3] / s[5]) / np.log(5 / 3))
    bias5 = float(np.median(d5.tsr_pa_vorsichtig - d5.re_p50))
    return {"k_vorsprung": round(k, 3), "sigma_idio_5j": round(s[5], 3), "idio_exponent": round(a, 2),
            "n_faelle_5j": int(len(d5)), "jahrgaenge": sorted(int(t) for t in d5.t.unique()),
            **sigma_je_sektor(d5[d5.re_p95 <= FILTER_P95_SEKTOR], bias5, s[5])}   # Filter wie Prüftest 2


# σ_idio je Sektor (Spec docs/superpowers/specs/2026-12-19-sigma-je-sektor-design.md). Das Depot nutzt es erst nach
# bestandenem CRPS-Prüftest (Abschnitt 3 der Spec); bis dahin reicht labor_parameter() das Feld nicht weiter.
SIGMA_SEKTOR_FREIGEGEBEN = False
MIN_FIRMEN_SEKTOR = 30
SIGMA_UNTERGRENZE = 0.05          # σ̂_s vor dem Logarithmus (sigma_fuer liefert 0, wenn das Modellband schon reicht)
GRENZEN_SEKTOR = (0.05, 1.0)      # eigene Grenze: Energie liegt roh bei ≈ 0,59, über der globalen 0,5
FILTER_P95_SEKTOR = 1.0         # zweiter Prüfversuch (19.12.): Fälle mit re_p95 > 100 % p. a. (absurde EK-Quantile) raus
_TAU = (np.arange(99) + 0.5) / 99   # Mittelpunkte: Fehler gg. geschlossener Form < 0,1 % (Gitter 0,01…0,99: ≈ 1 %)


def schrumpfe(sigma_roh: dict, n_firmen: dict, sigma_global: float) -> tuple[dict, dict, float]:
    """log-σ je Sektor zum globalen σ schrumpfen (empirisches Bayes, Momentenmethode). v_s = 1/(2·n_s Firmen),
    τ² = max(0, Var_s(ℓ_s) − Mittel_s(v_s)) mit ddof 0 über Sektoren mit ≥ MIN_FIRMEN_SEKTOR Firmen, w_s = τ²/(τ²+v_s).
    Kleinere Sektoren bekommen σ_global (w 0). Rückgabe (σ̃_s, w_s, τ²)."""
    gross = [s for s in sigma_roh if n_firmen.get(s, 0) >= MIN_FIRMEN_SEKTOR]
    l0 = np.log(sigma_global)
    ell = {s: float(np.log(max(sigma_roh[s], SIGMA_UNTERGRENZE))) for s in gross}
    v = {s: 1 / (2 * n_firmen[s]) for s in gross}
    tau2 = max(0.0, float(np.var(list(ell.values()))) - float(np.mean(list(v.values())))) if len(gross) > 1 else 0.0
    sig, w = {}, {}
    for s in sigma_roh:
        if s in ell:
            w[s] = tau2 / (tau2 + v[s])
            sig[s] = float(np.exp(l0 + w[s] * (ell[s] - l0)))
        else:
            w[s], sig[s] = 0.0, float(sigma_global)
    return sig, w, tau2


def sigma_je_sektor(d: pd.DataFrame, bias: float, sigma_global: float) -> dict:
    """σ̂_s je Sektor (sigma_fuer, globaler bias, Ziel 90 %), auf SIGMA_UNTERGRENZE begrenzt, dann geschrumpft."""
    roh = {s: max(sigma_fuer(g, bias), SIGMA_UNTERGRENZE) for s, g in d.groupby("sektor")}
    n = {s: int(k) for s, k in d.groupby("sektor").cik.nunique().items()}
    sig, w, tau2 = schrumpfe(roh, n, sigma_global)
    return {"sigma_idio_sektor": {s: round(x, 3) for s, x in sig.items()}, "n_firmen_sektor": n,
            "w_sektor": {s: round(x, 3) for s, x in w.items()}, "sigma_roh_sektor": {s: round(x, 3) for s, x in roh.items()},
            "tau2": round(tau2, 5)}


def vorhersage(d: pd.DataFrame, sigma, bias: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mitte und linke/rechte Streuung der verbreiterten Verteilung (wie abdeckung): P5 = m − lo, P95 = m + hi."""
    m = (d.re_p50 + bias).to_numpy()
    sg = np.asarray(sigma, dtype=float)
    lo = np.sqrt((d.re_p50 - d.re_p5).to_numpy() ** 2 + (Z90 * sg) ** 2)
    hi = np.sqrt((d.re_p95 - d.re_p50).to_numpy() ** 2 + (Z90 * sg) ** 2)
    return m, lo / Z90, hi / Z90


def crps_zweiseitig(y, m, s_lo, s_hi) -> np.ndarray:
    """CRPS je Fall, genähert als 2·Mittel des Pinball-Verlusts über 99 Mittelpunkt-Stufen τ. Quantile: unter dem Median
    m + s_lo·z_τ, darüber m + s_hi·z_τ (zusammengesetzte Normalverteilung, trifft P5/P95 wie abdeckung)."""
    from scipy.stats import norm
    z = norm.ppf(_TAU)[None, :]
    y = np.asarray(y, dtype=float)[:, None]
    m, s_lo, s_hi = (np.broadcast_to(np.asarray(x, dtype=float), y.shape[:1])[:, None] for x in (m, s_lo, s_hi))
    q = m + np.where(z < 0, s_lo, s_hi) * z
    u = y - q
    return 2 * np.mean(np.maximum(_TAU * u, (_TAU - 1) * u), axis=1)


SEKTOR_FELDER = ("sigma_idio_sektor", "n_firmen_sektor", "w_sektor", "sigma_roh_sektor", "tau2")


def sektor_zeilen(p: dict, stand: str, uebernommen: bool) -> pd.DataFrame:
    """Eine Zeile je Sektor für labor_sigma_sektor_historie.csv."""
    return pd.DataFrame([{"stand": stand, "sektor": s, "n_firmen": p["n_firmen_sektor"][s],
                          "sigma_roh": p["sigma_roh_sektor"][s], "w": p["w_sektor"][s], "sigma": x,
                          "uebernommen": uebernommen} for s, x in p["sigma_idio_sektor"].items()])


def pruefe(d5: pd.DataFrame, lern=range(2014, 2018), pruef=range(2018, 2021), n_boot: int = 2000,
           seed: int = 0, filter_p95: float | None = None, niveau: float = 0.90, robust: bool = False) -> dict:
    """Prüftest der Spec (Abschnitt 3): σ je Sektor auf den Lernjahren schätzen, auf den Prüfjahren mittleren CRPS
    gegen das globale σ vergleichen; Bootstrap nach Firma. Bestanden ⇔ Δ < 0 und obere Grenze des *niveau*-Intervalls
    < 0 (und mit *robust* zusätzlich Median der Fall-Differenzen < 0). *filter_p95*: Fälle mit re_p95 darüber
    (absurde EK-Quantile) fallen vor Lernen und Prüfen heraus (zweiter Versuch, Abweichungs-Log)."""
    d = pd.DataFrame(d5.loc[(d5.am_rand <= 0.05) & d5.tsr_pa_vorsichtig.notna()])
    n_vor = len(d)
    if filter_p95 is not None:
        d = pd.DataFrame(d.loc[d.re_p95 <= filter_p95])
    n_gefiltert = n_vor - len(d)
    L_ = pd.DataFrame(d.loc[d.t.isin(lern)])
    P = pd.DataFrame(d.loc[d.t.isin(pruef)]).reset_index(drop=True)
    bias = float(np.median(L_.tsr_pa_vorsichtig - L_.re_p50))
    sg = sigma_fuer(L_, bias)
    sek = sigma_je_sektor(L_, bias, sg)                       # 30-Firmen-Schwelle im Lernfenster (Spec 4a.5)
    sig_s = P.sektor.map(sek["sigma_idio_sektor"]).fillna(sg).to_numpy()
    sig_r = P.sektor.map(sek["sigma_roh_sektor"]).fillna(sg).to_numpy()
    y = P.tsr_pa_vorsichtig.to_numpy()

    def crps(sigma):
        return crps_zweiseitig(y, *vorhersage(P, sigma, bias))

    c0, c1, c_roh = crps(sg), crps(sig_s), crps(sig_r)
    diff = pd.Series(c1 - c0).groupby(P.cik.to_numpy())
    summe, anz = diff.sum().to_numpy(), diff.count().to_numpy()
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot)
    for b in range(n_boot):
        i = rng.integers(0, len(summe), len(summe))
        boot[b] = summe[i].sum() / anz[i].sum()
    q = (1 - niveau) / 2 * 100
    lo, hi = np.percentile(boot, [q, 100 - q])
    delta = float(np.mean(c1 - c0))
    median_delta = float(np.median(c1 - c0))
    je = {}
    for s, g0 in P.groupby("sektor"):
        g = pd.DataFrame(g0)
        ix = g.index.to_numpy()
        je[s] = {"n_faelle": len(g), "sigma": float(sig_s[ix][0]), "delta_crps": float(np.mean(c1[ix] - c0[ix])),
                 "abdeckung_basis": abdeckung(g, sg, bias), "abdeckung_sektor": abdeckung(g, float(sig_s[ix][0]), bias)}
    return {"delta": delta, "lo": float(lo), "hi": float(hi), "niveau": niveau, "median_delta": median_delta,
            "n_gefiltert": n_gefiltert, "filter_p95": filter_p95,
            "bestanden": bool(delta < 0 and hi < 0 and (median_delta < 0 or not robust)),
            "crps_basis": float(c0.mean()), "crps_sektor": float(c1.mean()),
            "delta_ungeschrumpft": float(np.mean(c_roh - c0)), "sigma_global_lern": sg, "bias_lern": bias,
            "n_pruef_faelle": len(P), "n_pruef_firmen": len(summe), "je_sektor": je, "schaetzung_lern": sek}


def plausibel_sektor(p: dict) -> list[str]:
    """Sektor-σ außerhalb GRENZEN_SEKTOR (leer = Sektor-Feld übernehmen; k und σ_global prüft plausibel)."""
    lo, hi = GRENZEN_SEKTOR
    return [f"sigma_idio_sektor[{s}] {x} außerhalb {lo}–{hi}"
            for s, x in (p.get("sigma_idio_sektor") or {}).items() if not lo <= x <= hi]


def pit_aus_quantilen(ist: float, q, stufen=CAGR_Q) -> float:
    """Rang des Ist-Werts in einer Verteilung, die nur als Quantile *q* (zu *stufen* in %) gespeichert ist; linear
    interpoliert, außerhalb des ersten/letzten Quantils 0,025 / 0,975."""
    return float(np.interp(ist, np.asarray(q, float), np.asarray(stufen, float) / 100, left=.025, right=.975))


def kalibriere_gamma(d5: pd.DataFrame, lern=(2014, 2017), pruef=(2018, 2020), n_boot: int = 500,
                     seed: int = 0, pit_spalte: str = "pit1", niveau: float = 0.90) -> dict:
    """Live-k (Spec 2026-12-14, 2.3): Median-Regression ueber = a + k·v + γ·v·(PIT₁ − 0,5) mit nach cik geklumptem
    Bootstrap. γ muss sich auf den Prüf-Jahrgängen bestätigen (gleiches Vorzeichen wie auf den Lern-Jahrgängen,
    90-%-Intervall ohne 0), sonst ist der Prognose-Kanal aus (γ = 0). Geschätzt wird γ dann auf allen Jahrgängen."""
    d = d5[(d5.am_rand <= 0.05) & d5.ueber_vorsichtig.notna() & d5[pit_spalte].notna()]
    d = d.assign(pit1=d[pit_spalte])     # H2 (Spec-Log 14.12.): pit5, Prüf-Intervall 95 % (Bonferroni)
    lo, hi = d.vorsprung.quantile([.01, .99])
    d = d.assign(v=d.vorsprung.clip(lo, hi))
    rng = np.random.default_rng(seed)

    def fit(x: pd.DataFrame) -> np.ndarray:
        v = x.v.to_numpy()
        return lad(np.column_stack([v, v * (x.pit1.to_numpy() - .5)]), x.ueber_vorsichtig.to_numpy())

    def boot(x: pd.DataFrame) -> np.ndarray:
        g = x.groupby("cik").indices
        ids = np.array(list(g))
        out = []
        for _ in range(n_boot):
            idx = np.concatenate([g[c] for c in rng.choice(ids, len(ids))])
            out.append(fit(x.iloc[idx]))
        return np.array(out)

    lern_d, pruef_d = d[d.t.between(*lern)], d[d.t.between(*pruef)]
    g_lern = fit(lern_d)[2]
    bp = boot(pruef_d)
    p_lo, p_hi = np.percentile(bp[:, 2], [50 * (1 - niveau), 50 * (1 + niveau)])
    aktiv = bool(np.sign(fit(pruef_d)[2]) == np.sign(g_lern) and (p_lo > 0 or p_hi < 0))
    b, ba = fit(d), boot(d)
    return {"k": float(b[1]), "se_k": float(ba[:, 1].std(ddof=1)),
            "gamma": float(b[2]) if aktiv else 0.0, "se_gamma": float(ba[:, 2].std(ddof=1)) if aktiv else 0.0,
            "gamma_lern": float(g_lern), "gamma_pruef": float(fit(pruef_d)[2]), "gamma_pruef_lo": float(p_lo),
            "gamma_pruef_hi": float(p_hi), "q_labor": float(d.pit1.mean() - .5), "prognose_kanal_aktiv": aktiv,
            "n": int(len(d)), "pit_spalte": pit_spalte, "niveau": niveau}


def plausibel(p: dict) -> list[str]:
    """Verstöße gegen die Grenzen (leer = übernehmen)."""
    return [f"{k} {p[k]} außerhalb {lo}–{hi}" for k, (lo, hi) in GRENZEN.items() if not lo <= p[k] <= hi]


def labor_parameter() -> dict:
    """Aktuelle Labor-Parameter für Params (k_vorsprung, sigma_idio_5j, idio_exponent); ohne Datei leer ⇒ Standardwerte."""
    import json

    from infrastructure.sec_xbrl import data_dir
    f = data_dir() / PARAMETER_DATEI
    if not f.exists():
        return {}
    p = json.loads(f.read_text(encoding="utf-8"))
    out = {k: p[k] for k in GRENZEN if k in p}
    if SIGMA_SEKTOR_FREIGEGEBEN and p.get("sigma_idio_sektor"):       # erst nach bestandenem Prüftest
        out["sigma_idio_sektor"] = dict(p["sigma_idio_sektor"])
    try:                                  # Live-k (Spec 2026-12-14): angewandtes k, sonst Labor-k wie bisher
        from application.live_k import LIVE_K_DATEI
        lk = json.loads((data_dir() / LIVE_K_DATEI).read_text(encoding="utf-8"))
        k = float(lk["k_angewandt"])
        passt = abs(float(lk["k_labor"]) - float(out.get("k_vorsprung", np.nan))) < 1e-9   # zum aktuellen Prior?
        if lk.get("anwenden", True) and passt and GRENZEN["k_vorsprung"][0] <= k <= GRENZEN["k_vorsprung"][1]:
            out["k_vorsprung"] = k
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return out
