"""Labor v2 gegen v1 (Spec labor-naeher, Abschnitt 20, L5): gepaart auf gleichen Fällen, vorab festgelegte Kriterien.

Aufruf:  python -X utf8 scripts/labor_v2_auswertung.py [--boot 2000]     ⇒ <SOTP_DATA>/labor_v2_2026-12-23.md und labor_v2_faelle.parquet
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from application.labor import ergebnisse, lad  # noqa: E402
from application.labor_v2 import FAKTOREN, grund_v2, rendite_mit_anlage  # noqa: E402
from application.research_kit import parallel  # noqa: E402
from infrastructure.sec_xbrl import abgang_grund, build_lab_panel, data_dir  # noqa: E402

BIS, GROSS, MIN_GRUPPE, SEED = 2025, 10e9, 150, 20261224
LERN, PRUEF = range(2014, 2018), range(2018, 2021)


def indexstand() -> pd.Series:
    """S&P 500 Total Return zum 30.06. je Jahr."""
    import yfinance as yf
    s = yf.download("^SP500TR", start="2014-01-01", progress=False, auto_adjust=True)["Close"].squeeze()
    return pd.Series({y: float(s[:f"{y}-06-30"].iloc[-1]) for y in range(2014, BIS + 1)})


def faelle_h(b: pd.DataFrame, h: int, idx: pd.Series) -> pd.DataFrame:
    """Breite Tabelle je Fall: Vorsprung je Bewertungsvariante (v_*), Überrendite je Abgangsvariante (y_*) und alte Messung (y_alt)."""
    d = data_dir()
    ok = b.pivot(index=["cik", "t"], columns="variante", values="am_rand").le(0.05).all(axis=1)      # in allen Varianten auswertbar
    v = b.pivot(index=["cik", "t"], columns="variante", values="vorsprung").add_prefix("v_")[ok].reset_index()
    kopf = b[b.variante == "voll"][["cik", "t", "sektor", "public_float", "flag_c", "flag_mi", "flag_pn", "c"]]
    x = v[v.t + h <= BIS].merge(kopf, on=["cik", "t"])
    lab, zus = build_lab_panel(), pd.read_parquet(d / "labor_v2_zusatz.parquet")
    lab2 = lab.merge(zus[["cik", "jahr", "div_alt", "rueck_alt"]], on=["cik", "jahr"], how="left")
    lab2["dividenden"] = lab2.dividenden.where(lab2.dividenden > 0, lab2.div_alt).fillna(lab2.dividenden)
    lab2["rueckkauf"] = lab2.rueckkauf.fillna(lab2.rueck_alt)
    panel = pd.read_parquet(d / "panel.parquet")
    ts = sorted(x.t.unique())
    neu, alt = (pd.concat([ergebnisse(panel, q, t, h) for t in ts], ignore_index=True) for q in (lab2, lab))
    x = x.merge(neu[["cik", "t", "float_t", "float_ende", "ende_jahr", "abgang", "ausschuettung"]], on=["cik", "t"])
    x = x.merge(alt[["cik", "t", "ausschuettung"]].rename(columns={"ausschuettung": "aus_alt"}), on=["cik", "t"])
    g = abgang_grund(x.loc[x.abgang, "cik"].unique())
    x["grund"] = np.where(x.abgang, x.cik.map(g).fillna("unbekannt"), "")
    index_pa = (((x.t + h).map(idx) / x.t.map(idx)) ** (1 / h) - 1)
    m = np.where(x.abgang, x.grund.map(FAKTOREN["vorsichtig"]), 1.0)
    x["y_alt"] = np.maximum((x.float_ende * m + x.aus_alt) / x.float_t, 0) ** (1 / h) - 1 - index_pa
    x["grund"] = np.where(x.abgang, grund_v2(x, pd.read_parquet(d / "labor_abgang_v2.parquet")), "")
    for name, f in FAKTOREN.items():
        x[f"y_{name}"] = rendite_mit_anlage(x, f, idx, h) - index_pa
    for s in [s for s in x if s.startswith("v_")]:
        x[s] = x[s].clip(*x[s].quantile([.01, .99]))
    return x


def boote(auftrag: tuple) -> tuple[list[float], np.ndarray]:
    """k je Spalte auf denselben Ziehungen (Firmen mit Zurücklegen) ⇒ gepaarte Differenzen. *maske*: optional zweite Gruppe."""
    _, cik, xs, y, n_boot, seed = auftrag
    gr = list(pd.Series(range(len(cik))).groupby(cik).indices.values())
    rng = np.random.default_rng(seed)
    k0 = [float(lad(x, y)[1]) for x in xs]
    ks = np.empty((n_boot, len(xs)))
    for b in range(n_boot):
        i = np.concatenate([gr[j] for j in rng.integers(0, len(gr), len(gr))])
        ks[b] = [lad(x[i], y[i], 40)[1] for x in xs]
    return k0, ks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    b = pd.read_parquet(data_dir() / "labor_v2_bewertungen.parquet")
    b = b[b.fehler.isna()] if "fehler" in b else b
    varianten = [v for v in ("v1", "voll", "nur_marge", "nur_reinvest", "nur_bruecke", "voll_ronic16") if v in set(b.variante)]
    idx, t0 = indexstand(), time.time()
    fh = {h: faelle_h(b, h, idx) for h in range(1, 6)}
    d = fh[5]
    d.to_parquet(data_dir() / "labor_v2_faelle.parquet")

    auf = []

    def neu(name, x, spalten, y, n=a.boot, teile=1):
        for i in range(teile):                     # große Aufträge in unabhängige Teile zerlegen
            auf.append((f"{name}#{i}", x.cik.to_numpy(), [x[f"v_{s}"].to_numpy() for s in spalten], x[f"y_{y}"].to_numpy(), n // teile, SEED + i))
    neu("haupt", d, varianten, "vorsichtig", teile=8)
    neu("alt", d, ["v1", "voll"], "alt", teile=3)
    for f in ("guenstig", "unbekannt_0", "unbekannt_1"):
        neu(f, d, ["v1", "voll"], f, teile=3)
    schnitte = {"Lernjahre 2014–2017": d[d.t.isin(LERN)], "Prüfjahre 2018–2020": d[d.t.isin(PRUEF)],
                "Float ≥ 10 Mrd. $": d[d.public_float >= GROSS], "Float < 10 Mrd. $": d[d.public_float < GROSS]}
    n = d.groupby("sektor").size()
    schnitte |= {s: d[d.sektor == s] for s in n[n >= MIN_GRUPPE].index}
    for s, x in schnitte.items():
        neu(s, x, ["v1", "voll"], "vorsichtig")
    for h in range(1, 5):
        neu(f"h{h}", fh[h][fh[h].t <= 2020], ["v1", "voll"], "vorsichtig", 1000)
    auf.sort(key=lambda j: -len(j[1]) * len(j[2]) * j[4])
    roh: dict = {}
    for j, r in parallel(boote, auf):
        if isinstance(r, Exception):
            raise r
        roh.setdefault(j[0].split("#")[0], []).append(r)
    k = {s: (np.array(r[0][0]), np.vstack([q[1] for q in r])) for s, r in roh.items()}

    def iv(z):
        lo, hi = np.percentile(z, [5, 95])
        return f"{lo:+.3f} bis {hi:+.3f}"
    k0, ks = k["haupt"]
    i1, iv2 = varianten.index("v1"), varianten.index("voll")
    md = ["# Labor v2 gegen v1 (L5)\n", f"{len(d)} gleiche Fälle, {d.cik.nunique()} Firmen, Horizont 5 Jahre, {a.boot} Ziehungen nach Firma.",
          f"Abgänge: {d[d.abgang].grund.value_counts().to_dict()}. Flags: c {d.flag_c.mean():.0%}, Minderheiten {d.flag_mi.mean():.0%}, Pension {d.flag_pn.mean():.0%}. Median c {d.c.median():.2f}.\n",
          "## Bausteine (Messung neu, vorsichtig)\n", "| Variante | k | 90 % | k − k(v1) | 90 % | Median Vorsprung |", "|---|---|---|---|---|---|"]
    for i, v in enumerate(varianten):
        md.append(f"| {v} | {k0[i]:.3f} | {iv(ks[:, i])} | {k0[i] - k0[i1]:+.3f} | {iv(ks[:, i] - ks[:, i1])} | {d[f'v_{v}'].median():+.3f} |")
    md += ["\n## Messung und Abgangsvarianten\n", "| Messung | k v1 | 90 % | k v2 | 90 % |", "|---|---|---|---|---|",
           f"| neu, vorsichtig | {k0[i1]:.3f} | {iv(ks[:, i1])} | {k0[iv2]:.3f} | {iv(ks[:, iv2])} |"]
    for s in ("guenstig", "unbekannt_0", "unbekannt_1", "alt"):
        q0, q = k[s]
        md.append(f"| {s} | {q0[0]:.3f} | {iv(q[:, 0])} | {q0[1]:.3f} | {iv(q[:, 1])} |")
    md += ["\n## Schnitte\n", "| Schnitt | Fälle | k v1 | 90 % | k v2 | 90 % |", "|---|---|---|---|---|---|"]
    for s, x in schnitte.items():
        q0, q = k[s]
        md.append(f"| {s} | {len(x)} | {q0[0]:.3f} | {iv(q[:, 0])} | {q0[1]:.3f} | {iv(q[:, 1])} |")
    md += ["\n## Horizont (Stichtage 2014–2020)\n", "| h | Fälle | k v1 | k v2 | 90 % v2 | k × h v1 | k × h v2 |", "|---|---|---|---|---|---|---|"]
    for h in range(1, 6):
        q0, q = k[f"h{h}"] if h < 5 else (k0[[i1, iv2]], ks[:, [i1, iv2]])
        md.append(f"| {h} | {len(fh[h][fh[h].t <= 2020])} | {q0[0]:.3f} | {q0[1]:.3f} | {iv(q[:, 1])} | {q0[0] * h:.2f} | {q0[1] * h:.2f} |")
    md += ["\n## Median je Vorsprungs-Quartil (v2)\n", "| Quartil | Vorsprung | Überrendite p. a. | Fälle |", "|---|---|---|---|"]
    for q, x in d.groupby(pd.qcut(d.v_voll, 4, labels=["Q1", "Q2", "Q3", "Q4"]), observed=True):
        md.append(f"| {q} | {x.v_voll.median():+.3f} | {x.y_vorsichtig.median():+.3f} | {len(x)} |")
    spanne = [k0[iv2]] + [k[s][0][1] for s in ("guenstig", "unbekannt_0", "unbekannt_1")]
    breite = float(np.diff(np.percentile(ks[:, iv2], [5, 95]))[0])
    zeit = abs(k["Lernjahre 2014–2017"][0][1] - k["Prüfjahre 2018–2020"][0][1])
    div = pd.read_csv(data_dir() / "labor_dividenden_stichprobe.csv", sep=";")
    lueck = float(div[div.yahoo > 0].nachher.mean())
    md += ["\n## Kriterien (vorab festgelegt)\n", "| Kriterium | Grenze | Wert | erfüllt |", "|---|---|---|---|"]
    for name, grenze, w in (("1 Spanne über Abgangsvarianten", .05, max(spanne) - min(spanne)), ("2a Breite 90-%-Intervall", .15, breite),
                            ("2b Lern- gegen Prüfjahre", .05, zeit), ("3 Dividendenlücken bei Zahlern", .05, lueck),
                            ("4 |k v2 − k v1|", .05, abs(k0[iv2] - k0[i1]))):
        md.append(f"| {name} | ≤ {grenze} | {w:.3f} | {'ja' if w <= grenze else '**nein**'} |")
    p = data_dir() / "labor_v2_2026-12-23.md"
    p.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md), f"\n-> {p} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
