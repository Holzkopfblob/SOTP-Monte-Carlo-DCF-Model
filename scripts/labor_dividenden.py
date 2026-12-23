"""L2 (Spec labor-naeher, Abschnitt 20): Dividenden-Lücken im Labor gegen Yahoo, 50 überlebende Fälle (25 mit Float ≥ 10 Mrd. $).

Aufruf:  python -X utf8 scripts/labor_dividenden.py     ⇒ <SOTP_DATA>/labor_dividenden_stichprobe.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from application.labor_v2 import zusatz_panel  # noqa: E402
from infrastructure.sec_xbrl import _get_json, build_lab_panel, data_dir  # noqa: E402

SEED, JE, GROSS = 20261223, 25, 10e9


def main() -> None:
    import yfinance as yf
    f = pd.read_parquet(data_dir() / "labor_faelle.parquet")
    tick = pd.DataFrame(_get_json("https://www.sec.gov/files/company_tickers.json").values()).drop_duplicates("cik_str").set_index("cik_str").ticker
    f = f[~f.abgang].assign(ticker=lambda x: x.cik.map(tick)).dropna(subset=["ticker"])
    gr = f.public_float >= GROSS
    s = pd.concat([f[gr].drop_duplicates("cik").sample(JE, random_state=SEED), f[~gr].drop_duplicates("cik").sample(JE, random_state=SEED)])
    lab, zus = build_lab_panel().set_index(["cik", "jahr"]).dividenden, zusatz_panel().set_index(["cik", "jahr"]).div_alt
    zeilen = []
    for r in s.itertuples():
        h = yf.Ticker(r.ticker).history(start=f"{r.t}-01-01", end=f"{r.t + 5}-01-01", auto_adjust=False)
        if h.empty:
            print("ohne Kurse:", r.ticker, r.name)
            continue
        je = h.Dividends.groupby(h.index.year).sum()
        for y in range(r.t, r.t + 5):
            if y in je.index:
                zeilen.append({"cik": r.cik, "ticker": r.ticker, "gross": r.public_float >= GROSS, "jahr": y, "yahoo": je[y],
                               "sec": lab.get((r.cik, y)), "sec_alt": zus.get((r.cik, y))})
    d = pd.DataFrame(zeilen)
    d["sec"], d["sec_alt"] = pd.to_numeric(d.sec), pd.to_numeric(d.sec_alt)
    d["vorher"], d["nachher"] = ~(d.sec > 0), ~((d.sec > 0) | (d.sec_alt > 0))
    d.to_csv(data_dir() / "labor_dividenden_stichprobe.csv", sep=";", index=False)
    z = d[d.yahoo > 0]
    print(f"{d.cik.nunique()} Firmen, {len(d)} Firmenjahre, davon {len(z)} mit Dividende")
    print("Lückenquote vorher/nachher:", z[["vorher", "nachher"]].mean().round(3).to_dict())
    print(z.groupby("gross")[["vorher", "nachher"]].agg(["mean", "sum", "count"]).round(3).to_string())
    n = d[~(d.yahoo > 0)]
    print(f"Nichtzahler-Jahre {len(n)}, dort trotzdem SEC-Wert: alt {(n.sec > 0).mean():.1%}, mit Zusatz-Tags {((n.sec > 0) | (n.sec_alt > 0)).mean():.1%}")
    print(z[z.nachher][["ticker", "jahr", "yahoo"]].to_string(index=False))


if __name__ == "__main__":
    main()
