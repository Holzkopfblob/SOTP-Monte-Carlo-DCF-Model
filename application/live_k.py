"""Live-k: Modellvertrauen k aus den eigenen Bewertungen (Spec docs/superpowers/specs/2026-12-14-live-k-design.md).

k_live = k_Labor + δ, Prior δ ~ N(0, τ²). Zwei Kanäle: Rendite (Überrendite seit dem Stichtag gegen den Vorsprung,
Varianz nach Horizont wie im Labor) und Prognose (Rang der Ist-Zahlen in der Jahr-1-Verteilung, über γ aus dem Labor
in k übersetzt). Reine Funktionen; der Monatslauf steht in live_k_lauf.
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

MIN_HANDELSTAGE = 5
MIN_JE_MONAT = 5


def sigma_x(h: np.ndarray, sigma5: float, e: float) -> np.ndarray:
    """Annualisierte Streuung der Überrendite über h Jahre (Labor-Skalierung σ_x(5)·(5/h)^e)."""
    return sigma5 * (5 / np.asarray(h, float)) ** e


def intervalle(bewertungen: pd.DataFrame, journal: pd.DataFrame, kurse: pd.DataFrame, heute: date) -> pd.DataFrame:
    """Je Firma aufeinanderfolgende Intervalle: Beginn = erster Journaltag ≥ Stichtag, Ende = Beginn der nächsten
    Bewertung oder *heute*. v = Vorsprung p. a. laut Journal am Beginn, y = annualisierte Log-Überrendite (Netto-TR
    in EUR, *kurse* aus kurse_eur_tr mit Spalte „ETF“). Unter MIN_HANDELSTAGE fällt ein Intervall weg; Titel ohne Kurs
    zählen in attrs["uebersprungen"]."""
    spalten = ["firma", "ticker", "start", "ende", "h", "v", "y", "startmonat"]
    j = journal.assign(tag=pd.to_datetime(journal["datum"].astype(str))).drop_duplicates(["tag", "firma"], keep="last")
    b = bewertungen.assign(stichtag=pd.to_datetime(bewertungen["stichtag"].astype(str)))
    b = b.drop_duplicates(["firma", "stichtag"], keep="last").sort_values(["firma", "stichtag"])
    ende_max = pd.Timestamp(heute)
    rows, weg = [], 0
    for firma, g in b.groupby("firma"):
        jf = j[j["firma"] == firma].sort_values("tag")
        tage: pd.Series = jf["tag"]
        starts = [tage[tage >= s].min() for s in g["stichtag"]]
        tick = g["ticker"].iloc[-1]
        for i, s in enumerate(starts):
            if pd.isna(s):
                continue
            e = next((x for x in starts[i + 1:] if pd.notna(x) and x > s), ende_max)
            if tick not in kurse or "ETF" not in kurse:
                weg += 1
                continue
            k = kurse.loc[s:e, [tick, "ETF"]].dropna()
            if k.empty or k.index[0] != s or len(k) - 1 < MIN_HANDELSTAGE:
                if k.empty or k.index[0] != s:
                    weg += 1
                continue
            h = (e - s).days / 365.25
            y = (np.log(k[tick].iloc[-1] / k[tick].iloc[0]) - np.log(k["ETF"].iloc[-1] / k["ETF"].iloc[0])) / h
            v = float(jf.loc[jf["tag"] == s, "vorsprung_pa"].iloc[-1])
            rows.append([firma, tick, s.date(), e.date(), h, v, float(y), s.strftime("%Y-%m")])
    out = pd.DataFrame(rows, columns=spalten)
    out.attrs["uebersprungen"] = weg
    return out


def _monatsgruppen(monate: pd.Series) -> np.ndarray:
    """Startmonate mit < MIN_JE_MONAT Intervallen mit dem Nachbarmonat zusammenlegen (chronologisch)."""
    n = monate.value_counts().sort_index()
    gruppe, gid, zaehl = {}, 0, 0
    for m, c in n.items():
        gruppe[m] = gid
        zaehl += c
        if zaehl >= MIN_JE_MONAT:
            gid, zaehl = gid + 1, 0
    if 0 < zaehl < MIN_JE_MONAT and gid > 0:                 # Rest am Ende in die vorige Gruppe
        gruppe = {m: (gid - 1 if g == gid else g) for m, g in gruppe.items()}
    return monate.map(gruppe).to_numpy()


def rendite_kanal(iv: pd.DataFrame, sigma5: float, e: float) -> tuple[float, float, int]:
    """WLS y = a_Monat + k·v mit Gewicht 1/σ_x(h)² (bekannte Varianzen ⇒ Var(k̂) = [(XᵀWX)⁻¹]₀₀).
    Nicht schätzbar ⇒ (nan, inf, n)."""
    n = len(iv)
    if n < 3:
        return float("nan"), float("inf"), n
    g = _monatsgruppen(iv["startmonat"])
    X = np.column_stack([iv["v"].to_numpy(float), (g[:, None] == np.unique(g)[None, :]).astype(float)])
    if np.linalg.matrix_rank(X) < X.shape[1]:
        return float("nan"), float("inf"), n
    w = 1 / sigma_x(iv["h"].to_numpy(float), sigma5, e) ** 2
    cov = np.linalg.inv(X.T @ (X * w[:, None]))
    beta = cov @ (X.T @ (w * iv["y"].to_numpy(float)))
    return float(beta[0]), float(cov[0, 0]), n


def prognose_kanal(pits: pd.DataFrame, gamma: float, se_gamma: float, q_labor: float) -> dict:
    """q = mittlerer PIT − 0,5 (je Firma erst je Feld, dann über Felder gemittelt); δ_P = γ·(q − q_Labor) mit
    Var = γ²·Var(q) + (q − q_Labor)²·SE(γ)², Var(q) ≥ 1/(12·n) (Gleichverteilung). Ohne Daten oder γ ⇒ Varianz ∞."""
    ok = pits[(pits["fehler"].fillna("").astype(str) == "") & pits["pit"].notna()]
    je_firma = ok.groupby(["firma", "feld"])["pit"].mean().groupby("firma").mean()
    n = int(len(je_firma))
    if n == 0 or (gamma == 0 and se_gamma == 0):
        return {"delta": 0.0, "var": float("inf"), "q": float(je_firma.mean() - .5) if n else float("nan"), "n": n}
    q = float(je_firma.mean() - .5)
    var_q = max(float(je_firma.var(ddof=1)) / n if n > 1 else 0.0, 1 / (12 * n))
    return {"delta": gamma * (q - q_labor), "var": gamma ** 2 * var_q + (q - q_labor) ** 2 * se_gamma ** 2, "q": q, "n": n}


def posterior(k_lab: float, se_lab: float, k_r: float, var_r: float, delta_p: float, var_p: float,
              tau: float = 0.10, rho: float = 0.5) -> dict:
    """Normal-normal (Spec 2.4): Präzisionen addieren; Kanalvarianzen × (1 + ρ) wegen gemeinsamer Firmen."""
    f = 1 + rho
    pr = 1 / (tau ** 2 + se_lab ** 2)
    b_r = b_p = 0.0
    if np.isfinite(k_r) and np.isfinite(var_r):
        pr += 1 / (var_r * f)
        b_r = (k_r - k_lab) / (var_r * f)
    if np.isfinite(var_p):
        pr += 1 / (var_p * f)
        b_p = delta_p / (var_p * f)
    se = pr ** -.5
    k = k_lab + (b_r + b_p) / pr
    return {"k": float(np.clip(k, 0, 1)), "se": float(se), "lo": float(np.clip(k - 1.645 * se, 0, 1)),
            "hi": float(np.clip(k + 1.645 * se, 0, 1)), "beitrag_rendite": float(b_r / pr),
            "beitrag_prognose": float(b_p / pr)}


def anwenden(k_post: float, letzter: float | None, schwelle: float = 0.02) -> float:
    """Hysterese: neues k erst, wenn es sich um mehr als *schwelle* vom zuletzt angewandten unterscheidet."""
    return k_post if letzter is None or abs(k_post - letzter) > schwelle else letzter
