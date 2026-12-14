"""Live-k: Modellvertrauen k aus den eigenen Bewertungen (Spec docs/superpowers/specs/2026-12-14-live-k-design.md).

k_live = k_Labor + δ, Prior δ ~ N(0, τ²). Zwei Kanäle: Rendite (Überrendite seit dem Stichtag gegen den Vorsprung,
Varianz nach Horizont wie im Labor) und Prognose (Rang der Ist-Zahlen in der Jahr-1-Verteilung, über γ aus dem Labor
in k übersetzt). Reine Funktionen; der Monatslauf steht in live_k_lauf.
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

LIVE_K_DATEI = "live_k.json"      # in <SOTP_DATA> neben labor_parameter.json
MIN_HANDELSTAGE = 5
MAX_KURSALTER_TAGE = 7          # letzter Kurs älter als eine Woche vor Intervallende ⇒ Intervall verworfen
# Prognose-Kanal nach H1 und H2 gesperrt (Spec-Log 14.12.2026); Freigabe nur nach neuem, geloggtem Test (Jahrgang 2021)
PROGNOSE_KANAL_FREIGEGEBEN = False
MIN_JE_MONAT = 5


def sigma_x(h: np.ndarray, sigma5: float, e: float) -> np.ndarray:
    """Annualisierte Streuung der Überrendite über h Jahre (Labor-Skalierung σ_x(5)·(5/h)^e)."""
    return sigma5 * (5 / np.asarray(h, float)) ** e


def intervalle(bewertungen: pd.DataFrame, journal: pd.DataFrame, kurse: pd.DataFrame, heute: date) -> pd.DataFrame:
    """Je Firma aufeinanderfolgende Intervalle: Beginn = erster Journaltag ≥ Stichtag, Ende = Beginn der nächsten
    Bewertung oder *heute*. v = roher Vorsprung p. a. am Beginn (Journal-Vorsprung ÷ dort angewandtes k), y = annualisierte Log-Überrendite (Netto-TR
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
        # Bewertungen vor Journalbeginn (oder am selben Wochenende) fallen auf denselben Starttag ⇒ ein Intervall
        starts = sorted({x for x in (tage[tage >= s].min() for s in g["stichtag"]) if pd.notna(x)})
        tick = g["ticker"].iloc[-1]
        for i, s in enumerate(starts):
            e = starts[i + 1] if i + 1 < len(starts) else ende_max
            if tick not in kurse or "ETF" not in kurse:
                weg += 1
                continue
            px = kurse[[tick, "ETF"]].dropna()
            vor, nach = px.loc[:s], px[(px.index > s) & (px.index <= e)]
            if vor.empty or (len(nach) and (e - nach.index[-1]).days > MAX_KURSALTER_TAGE):
                weg += 1                                   # kein Kurs vor dem Start / Kursreihe veraltet
                continue
            if len(nach) < MIN_HANDELSTAGE:
                continue
            p0, p1 = vor.iloc[-1], nach.iloc[-1]          # Start am Wochenende ⇒ letzter Kurs davor
            h = (nach.index[-1] - vor.index[-1]).days / 365.25   # Horizont = tatsächlich abgedeckte Kurszeit
            y = (np.log(p1[tick] / p0[tick]) - np.log(p1["ETF"] / p0["ETF"])) / h
            z = jf.loc[jf["tag"] == s].iloc[-1]       # Journal speichert k·(m − etf) ⇒ roher Vorsprung = ÷ k
            if not float(z["k"]) > 0:                  # k = 0 im Depot ⇒ roher Vorsprung nicht rückrechenbar
                continue
            v = float(z["vorsprung_pa"]) / float(z["k"])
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


def _rho(iv: pd.DataFrame, pits: pd.DataFrame, k_r: float) -> float:
    """Korrelation der Kanäle über gemeinsame Firmen: Rang-Abweichung je Firma gegen Rendite-Residuum je Firma.
    Unter 20 gemeinsamen Firmen fest 0,5 (Spec 2.4), sonst ρ̂ auf [0, 1] gekappt."""
    if iv.empty or pits.empty or not np.isfinite(k_r):
        return 0.5
    gruppe = _monatsgruppen(iv["startmonat"])
    res = (iv["y"] - k_r * iv["v"] - iv["y"].groupby(gruppe).transform("mean")).groupby(iv["firma"]).mean()
    ok = pits[(pits["fehler"].fillna("").astype(str) == "") & pits["pit"].notna()]
    q = ok.groupby("firma")["pit"].mean() - .5
    gemeinsam = res.index.intersection(q.index)
    if len(gemeinsam) < 20:
        return 0.5
    return float(np.clip(np.corrcoef(q[gemeinsam], res[gemeinsam])[0, 1], 0, 1))


def live_k_berechnen(iv: pd.DataFrame, pits: pd.DataFrame, k_lab: float, gamma: dict, letzter: float | None,
                     sigma5: float, e: float, tau: float = 0.10) -> dict:
    """Ein Monatslauf ohne Ein-/Ausgabe: beide Kanäle, Posterior, Hysterese; Sensitivitäten nur zur Anzeige."""
    from application.labor import lad
    pits = pits.reindex(columns=list(dict.fromkeys([*pits.columns, "firma", "feld", "pit", "fehler"])))
    k_r, var_r, n_r = rendite_kanal(iv, sigma5, e)
    aktiv = bool(gamma.get("prognose_kanal_aktiv")) and PROGNOSE_KANAL_FREIGEGEBEN
    g, se_g = (gamma["gamma"], gamma["se_gamma"]) if aktiv else (0.0, 0.0)
    pk = prognose_kanal(pits, g, se_g, gamma["q_labor"])
    # ρ nur, wenn beide Kanäle beitragen (Doppelzählung über gemeinsame Firmen), sonst 0
    rho = _rho(iv, pits, k_r) if np.isfinite(var_r) and np.isfinite(pk["var"]) else 0.0
    se_lab = float(gamma["se_k"])
    p = posterior(k_lab, se_lab, k_r, var_r, pk["delta"], pk["var"], tau, rho)
    pw = prognose_kanal(pits[pits["feld"] == "wachstum"], g, se_g, gamma["q_labor"])
    if len(iv) >= 3:
        y = (iv["y"] - iv.groupby("startmonat")["y"].transform("median")).to_numpy(float)
        k_med = float(lad(iv["v"].to_numpy(float), y)[1])
    else:
        k_med = float("nan")
    sens = {"rendite_median": k_med,
            "q_nur_wachstum": posterior(k_lab, se_lab, k_r, var_r, pw["delta"], pw["var"], tau, rho)["k"],
            "rho_0": posterior(k_lab, se_lab, k_r, var_r, pk["delta"], pk["var"], tau, 0.0)["k"],
            "rho_1": posterior(k_lab, se_lab, k_r, var_r, pk["delta"], pk["var"], tau, 1.0)["k"]}
    return {"k_post": p["k"], "se": p["se"], "lo": p["lo"], "hi": p["hi"], "k_angewandt": anwenden(p["k"], letzter),
            "k_labor": k_lab, "se_labor": se_lab, "tau": tau, "rho": rho,
            "rendite": {"k": k_r, "var": var_r, "n": n_r, "beitrag": p["beitrag_rendite"],
                        "h_mittel": float(iv["h"].mean()) if len(iv) else 0.0},
            "prognose": {**pk, "gamma": g, "se_gamma": se_g, "aktiv": aktiv, "beitrag": p["beitrag_prognose"]},
            "sensitivitaet": sens}


def live_daten(heute: date) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Echte Eingänge beider Kanäle: Intervalle (Depot-Titel × gespeicherte Bewertungen × Journal × Netto-TR-Kurse)
    und PITs der Realisierungen (calibration_service.evaluate)."""
    import json
    from datetime import timedelta
    from pathlib import Path

    from application.calibration_service import evaluate, load_realisierungen
    from application.portfolio_service import (
        find_valuations, journal_path, kurse_eur_tr, load_depot, load_journal,
    )
    from infrastructure import paths
    from infrastructure.market_data import fetch_roh_bereinigt

    depot = load_depot(paths.depot())
    ordner = Path(depot.get("bewertungen_ordner", ""))
    tick = {p["firma"]: p["ticker"] for p in depot.get("positionen", [])}
    rows, waehrung = [], {}
    for firma, dateien in find_valuations(ordner).items():
        if firma not in tick:
            continue
        for f in dateien:
            meta = json.loads(f.read_text(encoding="utf-8")).get("metadata") or {}
            rows.append({"firma": firma, "ticker": tick[firma], "stichtag": str(meta.get("stichtag", ""))[:10]})
            waehrung[tick[firma]] = meta.get("report_currency", "EUR")
    bew = pd.DataFrame(rows, columns=["firma", "ticker", "stichtag"])
    bew = bew[bew["stichtag"].str.match(r"\d{4}-\d{2}-\d{2}")]
    journal = load_journal(journal_path(paths.depot()))
    start = (pd.to_datetime(journal["datum"].astype(str)).min().date() - timedelta(days=7)).isoformat()
    roh, ber = fetch_roh_bereinigt(sorted(waehrung), start)
    iv = intervalle(bew, journal, kurse_eur_tr(roh, ber, waehrung), heute)
    pits = evaluate(load_realisierungen(ordner / "realisierungen.csv"), ordner)
    if "fehler" not in pits:
        pits = pits.assign(fehler="", pit=np.nan)
    if "pit" not in pits:
        pits = pits.assign(pit=np.nan)
    return iv, pits


def live_k_lauf(heute: date, gamma: dict, sigma5: float, e: float) -> dict:
    """Monatslauf (labor_monat.py): live_daten, live_k_berechnen, <SOTP_DATA>/live_k.json und Historie schreiben.
    *gamma* aus labor.kalibriere_gamma. Der Schalter „anwenden“ bleibt, wie er in der alten Datei stand."""
    import json
    import subprocess
    from pathlib import Path

    from infrastructure.sec_xbrl import data_dir

    iv, pits = live_daten(heute)
    lab = json.loads((data_dir() / "labor_parameter.json").read_text(encoding="utf-8"))
    f = data_dir() / LIVE_K_DATEI
    try:
        alt = json.loads(f.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        alt = {}
    k_lab = float(lab["k_vorsprung"])                      # erster Lauf: Hysterese gegen das heute angewandte Labor-k
    r = live_k_berechnen(iv, pits, k_lab, gamma, alt.get("k_angewandt", k_lab), sigma5, e)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                            cwd=Path(__file__).resolve().parents[1]).stdout.strip()
    r.update({"anwenden": bool(alt.get("anwenden", True)), "datum": heute.isoformat(), "commit": commit,
              "uebersprungen": int(iv.attrs.get("uebersprungen", 0)), "gamma_labor": gamma})
    f.write_text(json.dumps(r, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    h = data_dir() / "live_k_historie.csv"
    pd.DataFrame([{k: r[k] for k in ("datum", "k_post", "se", "k_angewandt", "k_labor", "rho", "commit")}
                  | {"n_rendite": r["rendite"]["n"], "n_prognose": r["prognose"]["n"]}]).to_csv(
        h, mode="a", header=not h.exists(), index=False, sep=";")
    return r
