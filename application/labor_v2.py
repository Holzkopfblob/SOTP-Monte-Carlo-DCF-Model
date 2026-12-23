"""
Labor v2: Rückblick-Bewertung mit den mechanisierbaren Handregeln (Spec 2026-12-23-labor-naeher-design, Abschnitte 4 und 20).

v1 (`labor.light_config`) bleibt unverändert. Ohne Bausteine liefert v2 exakt v1, damit jede Differenz einem Baustein gehört.
Der WACC wirkt nur über RONIC = 2 × WACC: Die IRR zum Kurs löst nach dem Diskontsatz auf (domain/irr.py).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from application.labor import ERP_JAHRESENDE, bewerte, light_config
from application.research_kit import FEST, PERT, d, wacc
from domain.reinvestment import C_MAX

ALLE = frozenset({"marge", "reinvest", "bruecke"})
VARIANTEN = {   # Name → (Bausteine, RONIC fest in % oder None)
    "v1": (frozenset(), None), "voll": (ALLE, None), "nur_marge": (frozenset({"marge"}), None),
    "nur_reinvest": (frozenset({"reinvest"}), None), "nur_bruecke": (frozenset({"bruecke"}), None), "voll_ronic16": (ALLE, 16.0)}
MIN_DU = 0.02          # ΔUmsatz über 3 Jahre unter 2 % des Umsatzes ⇒ c nicht messbar
SPREADS = ((8.5, 0.8), (4.25, 1.2), (2.5, 2.0), (1.5, 4.0), (-np.inf, 7.0))   # EBIT/Zins ≥ Schwelle ⇒ Spread in pp (Annahme)

ZUSATZ = {   # Kennzahl → (Tags in Vorrang, Periode)
    "zukauf": (["PaymentsToAcquireBusinessesNetOfCashAcquired", "PaymentsToAcquireBusinessesAndInterestInAffiliates",
                "PaymentsToAcquireBusinessesGross"], ""),
    "minderheiten": (["MinorityInterest", "RedeemableNoncontrollingInterestEquityCarryingAmount"], "Q4I"),
    "pension": (["PensionAndOtherPostretirementDefinedBenefitPlansLiabilitiesNoncurrent",
                 "DefinedBenefitPensionPlanLiabilitiesNoncurrent"], "Q4I"),
    "zins": (["InterestExpense", "InterestPaidNet", "InterestPaid"], ""),
    "div_alt": (["PaymentsOfOrdinaryDividends", "PaymentsOfDividendsAndDividendEquivalentsOnCommonStockAndRestrictedStockUnits",
                 "PaymentsOfCapitalDistribution", "DividendsCommonStockCash", "DividendsCommonStock", "DividendsCash", "Dividends"], ""),
    "rueck_alt": (["PaymentsForRepurchaseOfEquity"], ""),
}
AB_JAHR = {"zukauf": 2010, "div_alt": 2013, "rueck_alt": 2013}


def zusatz_panel(bis: int = 2024) -> pd.DataFrame:
    """cik × Jahr mit den ZUSATZ-Kennzahlen aus dem Frames-Cache (je Kennzahl gewinnt der erste Tag mit Wert)."""
    from infrastructure.sec_xbrl import fetch_frame
    teile = []
    for name, (tags, periode) in ZUSATZ.items():
        for jahr in range(AB_JAHR.get(name, 2012), bis + 1):
            x = pd.concat([y for tag in tags if len(y := fetch_frame(tag, jahr, period=periode)[["cik", "val"]])], ignore_index=True)
            x["val"] = pd.to_numeric(x["val"], errors="coerce")
            x = x[x["val"].abs() <= 1e13].drop_duplicates("cik")
            teile.append(x.assign(jahr=jahr, kennzahl=name))
    lang = pd.concat(teile, ignore_index=True)
    return lang.pivot_table(index=["cik", "jahr"], columns="kennzahl", values="val", aggfunc="first").reset_index()


def spread(ebit: float, zins: float) -> float:
    """Kreditspread (pp) nach Zinsdeckung; ohne Zinsangabe 1,5 wie die Pauschale von v1."""
    if not np.isfinite(zins) or zins <= 0:
        return 1.5
    return next(s for schwelle, s in SPREADS if ebit / zins >= schwelle)


def kapitalbedarf(panel: pd.DataFrame, lab: pd.DataFrame, zus: pd.DataFrame, t: int) -> pd.Series:
    """c je cik = Σ(Capex + Zukäufe − D&A) / ΔUmsatz über GJ t−3 … t−1, auf [0; C_MAX] begrenzt; NaN, wo nicht messbar.
    Zukäufe ohne Angabe zählen 0."""
    jahre = [t - 3, t - 2, t - 1]
    p = panel[panel.jahr.isin(jahre)].merge(lab[["cik", "jahr", "capex_alt"]], on=["cik", "jahr"], how="left") \
        .merge(zus[["cik", "jahr", "zukauf"]], on=["cik", "jahr"], how="left")
    p["netto"] = p.capex.fillna(p.capex_alt) + p.zukauf.fillna(0) - p.da
    summe = p.dropna(subset=["netto"]).groupby("cik").netto.agg(["sum", "count"])
    u1, u0 = (panel[panel.jahr == j].set_index("cik").umsatz for j in (t - 1, t - 4))
    du = (u1 - u0).reindex(summe.index)
    ok = (summe["count"] == 3) & (du > MIN_DU * u1.reindex(summe.index))
    return (summe["sum"] / du).where(ok).clip(0, C_MAX)


def ergaenze(f: pd.DataFrame, panel: pd.DataFrame, lab: pd.DataFrame, zus: pd.DataFrame, betas: pd.DataFrame, t: int) -> pd.DataFrame:
    """Fälle aus `labor.faelle` um c, β, Brückenposten und Zins (GJ t−1) ergänzen; fehlende mit Flag."""
    z = zus[zus.jahr == t - 1].set_index("cik")
    f = f.copy()
    for k in ("minderheiten", "pension", "zins"):
        f[k] = f.cik.map(z[k])
    f["flag_mi"], f["flag_pn"] = f.minderheiten.isna(), f.pension.isna()
    f["minderheiten"], f["pension"] = f.minderheiten.fillna(0).clip(lower=0), f.pension.fillna(0).clip(lower=0)
    f["c"] = f.cik.map(kapitalbedarf(panel, lab, zus, t))
    f["flag_c"] = f.c.isna()
    f["c"] = f.c.fillna(f.groupby("sektor").c.transform("median")).fillna(f.c.median())
    f["beta_u"] = f.sektor.map(betas[betas.t == t].set_index("sektor").beta_u)
    if f.beta_u.isna().any():
        raise ValueError(f"β fehlt für {sorted(f[f.beta_u.isna()].sektor.unique())} ({t})")
    return f


def wacc_v2(fall: pd.Series, t: int, rf: float) -> float:
    """WACC in % wie `research_kit.wacc` mit Daten zum Stichtag."""
    schuld = max(fall.nettoschulden, 0.0)
    return wacc(rf * 100, schuld / (schuld + fall.public_float), spread(fall.ebit, fall.zins), 30.0 if t <= 2017 else 24.0,
                fall.beta_u, "Labor-Sektor", erp=ERP_JAHRESENDE[t - 1])[0]


def light_config_v2(fall: pd.Series, ob: pd.DataFrame, t: int, rf: float, n_sim: int = 2000, bausteine=ALLE, ronic: float | None = None) -> dict:
    """v1-Konfiguration, in der die gewählten *bausteine* durch die Handregeln ersetzt sind."""
    cfg = light_config(fall, ob, t, n_sim)
    seg, br = cfg["ui_state"]["segments"][0], cfg["ui_state"]["bridge"]
    if "marge" in bausteine:      # R-04 ohne Firmenziel: LTM-Niveau; Abstände P5/P95 gegen den Median der Basisrate wie v1
        lo, mo, hi = (seg[f"s0_em_term_pert_{k}"] for k in ("lo", "mo", "hi"))
        m0 = round(fall.marge * 100, 2)
        seg.update(d("s0_em_term", PERT, round(m0 - (mo - lo), 2), m0, round(m0 + (hi - mo), 2)))
    if "reinvest" in bausteine:   # R-05/R-05a: c aus der Historie, RONIC 2 × WACC, d = 0
        for k in [k for k in seg if k.startswith(("s0_cx", "s0_nwc"))]:
            del seg[k]
        c = float(fall.c)
        seg.update(d("s0_cpr", PERT, round(.75 * c, 4), round(c, 4), round(1.25 * c, 4)) if c > 0.001 else d("s0_cpr", FEST, 0.0))
        seg.update(d("s0_ronic", FEST, round(ronic or 2 * wacc_v2(fall, t, rf), 2)))
        seg.update(d("s0_dcx", FEST, 0.0))
    if "bruecke" in bausteine:    # R-25/R-26
        br.update(d("bridge_mi", FEST, fall.minderheiten / 1e6))
        br.update(d("bridge_pn", FEST, pension_netto(fall, t) / 1e6))
    return cfg


def pension_netto(fall: pd.Series, t: int) -> float:
    return fall.pension * (1 - (0.30 if t <= 2017 else 0.24))


def bewerte_v2(fall: pd.Series, ob: pd.DataFrame, t: int, rf: float, variante: str = "voll", n_sim: int = 2000) -> dict:
    bausteine, ronic = VARIANTEN[variante]
    cfg = light_config_v2(fall, ob, t, rf, n_sim, bausteine, ronic)
    if "bruecke" in bausteine:    # Pensionen hebeln wie Schulden (irr.debt_like), Minderheiten nicht
        fall = fall.copy()
        fall["nettoschulden"] = fall.nettoschulden + pension_netto(fall, t)
    return {**bewerte(fall, ob, t, rf, n_sim, cfg), "c": fall.c, "beta_u": fall.beta_u, "minderheiten": fall.minderheiten,
            "pension": fall.pension, "flag_c": bool(fall.flag_c), "flag_mi": bool(fall.flag_mi), "flag_pn": bool(fall.flag_pn)}


# ── Messung (L1, L3) ───────────────────────────────────────────────────────────────────────────────────────────────

FAKTOREN = {   # Abgangsvarianten der Spec 16/20; meldet_weiter = Float-Lücke, kein Abgang
    "vorsichtig": {"insolvenz": 0.0, "uebernahme": 1.0, "unbekannt": 0.7},
    "guenstig": {"insolvenz": 0.0, "uebernahme": 1.3, "unbekannt": 1.0},
    "unbekannt_0": {"insolvenz": 0.0, "uebernahme": 1.0, "unbekannt": 0.0},
    "unbekannt_1": {"insolvenz": 0.0, "uebernahme": 1.0, "unbekannt": 1.0}}
KLASSE = {"uebernahme_form": "uebernahme", "delisting": "unbekannt"}   # Faktor-Klasse der L3-Gründe


def grund_v2(x: pd.DataFrame, neu: pd.DataFrame) -> pd.Series:
    """L3: verfeinert nur „unbekannt“. meldet_weiter = letzter Bericht > 18 Monate nach dem letzten Float des Falls (30.06.
    ende_jahr) ⇒ Float-Lücke; sonst die Klasse aus labor_abgang_v2.parquet (*neu*: cik, klasse, letzter_bericht)."""
    n = neu.set_index("cik")
    grenze = pd.to_datetime(x.ende_jahr.astype(str) + "-06-30") + pd.DateOffset(months=18)
    weiter = x.cik.map(n.letzter_bericht) > grenze
    fein = pd.Series(np.where(weiter, "meldet_weiter", x.cik.map(n.klasse).fillna("unbekannt")), index=x.index)
    return x.grund.where(x.grund != "unbekannt", fein)


def rendite_mit_anlage(x: pd.DataFrame, faktor: dict, index: pd.Series, h: int) -> pd.Series:
    """L1: Rendite p. a. über h Jahre; bei Abgang wird der Erlös ab 30.06. des letzten Float-Jahrs im Index angelegt.
    *index*: Indexstand zum 30.06. je Jahr. Spalten: t, ende_jahr, float_t, float_ende, ausschuettung, abgang, grund."""
    m = np.where(x.abgang, x.grund.replace(KLASSE).map({**faktor, "meldet_weiter": 1.0}), 1.0)
    wert = (x.float_ende * m + x.ausschuettung) / x.float_t
    lauf = np.where(x.abgang, (x.t + h).map(index).to_numpy() / x.ende_jahr.map(index).to_numpy(), 1.0)
    return np.maximum(wert * lauf, 0) ** (1 / h) - 1
