"""Baustein 7, Phase B2: Wachstumsanteil im Endwert f im Labor auswerten (Plan Hyperparameter-Erweiterung).

Liest labor_bewertungen_f<x>.parquet (scripts/labor_run.py --tv-f x) und die tatsächlichen Renditen aus
labor_faelle.parquet (hängen nicht von f ab). Je f und getrennt Lernen 2014–17 / Prüfen 2018–20:
k (Median-Regression wie kalibriere), Spearman Vorsprung ↔ Überrendite (Mittel je Jahrgang), Überrendite oberstes
Zehntel, Abdeckung re_P5–P95; Fallen-Test: oberstes Fünftel nach TV/EV (bei f = 1). Δ-Spearman gegen f = 1 mit
Bootstrap über Firmen, Bonferroni (10 % / Anzahl f-Werte, einseitig).

Regel: Übernahme des besten f, wenn auf Prüfen Spearman ≥ +0,02 und signifikant, k nicht sinkt und die Fallen-Lücke
(Ü TV/EV < 60 % minus Ü TV/EV > 80 %, oberstes Fünftel) kleiner wird.

Aufruf:  python scripts/labor_tvf.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from application.labor import lad  # noqa: E402
from infrastructure.sec_xbrl import data_dir  # noqa: E402

FS = (1.0, 0.75, 0.5, 0.25, 0.0)
LERN, PRUEF = range(2014, 2018), range(2018, 2021)
ALPHA = 0.10 / (len(FS) - 1)
B = 500


def laden() -> dict[float, pd.DataFrame]:
    o = pd.read_parquet(data_dir() / "labor_faelle.parquet")[["cik", "t", "ueber_vorsichtig", "tsr_pa_vorsichtig"]]
    tv1 = pd.read_parquet(data_dir() / "labor_bewertungen_f1.parquet")[["cik", "t", "tv_ev"]].rename(
        columns={"tv_ev": "tv_ev1"})
    out = {}
    for f in FS:
        b = pd.read_parquet(data_dir() / f"labor_bewertungen_f{f:g}.parquet")
        b = b[b.fehler.isna()] if "fehler" in b else b
        d = b.merge(o, on=["cik", "t"]).merge(tv1, on=["cik", "t"])
        out[f] = d[(d.am_rand <= 0.05) & d.ueber_vorsichtig.notna()]
    return out


def sp(x: pd.DataFrame) -> float:
    return float(np.mean([spearmanr(g.vorsprung, g.ueber_vorsichtig)[0] for _, g in x.groupby("t")]))


def kennzahlen(x: pd.DataFrame) -> dict:
    v = x.vorsprung.clip(*x.vorsprung.quantile([.01, .99]))
    q10 = x.groupby("t").vorsprung.transform(lambda s: pd.qcut(s, 10, labels=False, duplicates="drop"))
    q5 = x.groupby("t").vorsprung.transform(lambda s: pd.qcut(s, 5, labels=False, duplicates="drop"))
    top = x[q5 == 4]
    tv = pd.cut(top.tv_ev1, [-np.inf, .6, .8, np.inf], labels=["<60", "60–80", ">80"])
    ue = top.groupby(tv, observed=False).ueber_vorsichtig.mean()
    r = x.tsr_pa_vorsichtig
    return {"k": float(lad(v.to_numpy(), x.ueber_vorsichtig.to_numpy())[1]), "spearman": sp(x),
            "top10": float(x.loc[q10 == 9, "ueber_vorsichtig"].mean()),
            "band": float(np.mean((r > x.re_p5) & (r < x.re_p95))),
            "falle<60": ue.get("<60"), "falle>80": ue.get(">80"), "luecke": ue.get("<60") - ue.get(">80"),
            "n": len(x)}


def delta_p(a: pd.DataFrame, b: pd.DataFrame) -> tuple[float, float]:
    """Δ Spearman (b − a) und einseitiges p (Bootstrap über Firmen, gepaart)."""
    m = a.merge(b, on=["cik", "t"], suffixes=("_a", "_b"))
    ciks = m.cik.unique()
    rng = np.random.default_rng(3)

    def dsp(z):
        za = z.rename(columns={"vorsprung_a": "vorsprung", "ueber_vorsichtig_a": "ueber_vorsichtig"})
        zb = z.rename(columns={"vorsprung_b": "vorsprung", "ueber_vorsichtig_b": "ueber_vorsichtig"})
        return sp(zb) - sp(za)
    d0 = dsp(m)
    g = {c: i for c, i in m.groupby("cik").groups.items()}
    boot = [dsp(m.loc[np.concatenate([g[c] for c in rng.choice(ciks, len(ciks))])]) for _ in range(B)]
    return d0, float(np.mean(np.array(boot) <= 0))


def main() -> None:
    pd.set_option("display.width", 200)
    d = laden()
    for name, jahre in (("Lernen 2014–17", LERN), ("Prüfen 2018–20", PRUEF)):
        rows = {}
        for f in FS:
            x = d[f][d[f].t.isin(jahre)]
            rows[f] = kennzahlen(x)
            if f != 1.0:
                rows[f]["Δsp"], rows[f]["p"] = delta_p(d[1.0][d[1.0].t.isin(jahre)], x)
        print(f"\n=== {name} ===")
        print(pd.DataFrame(rows).T.round(3).to_string())
    pr = {f: kennzahlen(d[f][d[f].t.isin(PRUEF)]) for f in FS}
    best = max(FS[1:], key=lambda f: pr[f]["spearman"])
    dsp, p = delta_p(d[1.0][d[1.0].t.isin(PRUEF)], d[best][d[best].t.isin(PRUEF)])
    ok = [dsp >= 0.02, p < ALPHA, pr[best]["k"] >= pr[1.0]["k"], abs(pr[best]["luecke"]) < abs(pr[1.0]["luecke"])]
    print(f"\nBestes f auf Prüfen: {best} (Δ Spearman {dsp:+.3f}, p {p:.3f} gegen α {ALPHA:.3f}; "
          f"k {pr[1.0]['k']:.3f} → {pr[best]['k']:.3f}; Lücke {pr[1.0]['luecke']:+.3f} → {pr[best]['luecke']:+.3f})")
    print("Regel:", f"übernehmen f = {best}" if all(ok) else
          "f = 1 bleibt (Endwert-Disziplin nicht belegt); erfüllt: " +
          ", ".join(n for n, o in zip(["Δ ≥ 0,02", "signifikant", "k nicht gesunken", "Lücke kleiner"], ok) if o))


if __name__ == "__main__":
    main()
