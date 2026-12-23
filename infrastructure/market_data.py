"""Kurshistorie über yfinance (Schlusskurse, dividendenbereinigt)."""
from __future__ import annotations

import pandas as pd

FX_TICKER = "EURUSD=X"
FX = {"USD": FX_TICKER, "JPY": "EURJPY=X"}   # Kurs = Fremdwährung je EUR


def to_eur(closes: pd.DataFrame, ticker: str, ccy: str) -> pd.Series:
    """Kursreihe in EUR (EUR-Titel unverändert)."""
    return closes[ticker] / closes[FX[ccy]].ffill() if ccy in FX else closes[ticker]


def fetch_closes(tickers: list[str], years: int = 3) -> pd.DataFrame:
    """Tägliche Schlusskurse der Ticker plus EURUSD, Weltmarkt (MSCI World in EUR, für Beta) und Bund-ETFs (Zinsfaktor)."""
    import yfinance as yf  # erst hier: App startet auch ohne Internet/yfinance

    from domain.beta import MARKET_TICKER, TERM_TICKERS
    syms = sorted(set(tickers) | {*FX.values(), MARKET_TICKER, *TERM_TICKERS})
    df = yf.download(syms, period=f"{years}y", progress=False, auto_adjust=True)["Close"]
    if isinstance(df, pd.Series):
        df = df.to_frame(syms[0])
    missing = [t for t in syms if t not in df or df[t].dropna().empty]
    if missing:
        raise ValueError(f"Keine Kurse für: {', '.join(missing)}")
    return overlay_de(df, {t: plaetze(DE_LISTING[t]) for t in tickers if t in DE_LISTING})


def fetch_roh_bereinigt(tickers: list[str], start: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Schlusskurse ab *start* (JJJJ-MM-TT) zweifach: roh (nur Splits bereinigt) und dividendenbereinigt, plus FX und
    Weltmarkt-ETF. Abstand bereinigt/roh = kumulierte Dividende ⇒ Quellensteuer lässt sich herausrechnen (Journal)."""
    import yfinance as yf

    from domain.beta import MARKET_TICKER
    syms = sorted(set(tickers) | {*FX.values(), MARKET_TICKER})
    df = yf.download(syms, start=start, progress=False, auto_adjust=False)
    roh, ber = df["Close"], df["Adj Close"]
    if isinstance(roh, pd.Series):
        roh, ber = roh.to_frame(syms[0]), ber.to_frame(syms[0])
    return roh, ber


# US-Titel ⇒ deutscher Handelsplatz (Yahoo, EUR), geprüft 23.11.2026 gegen US-Schluss/EURUSD (±5 %).
# ponytail: feste Liste, neue US-Firma hier nachtragen (HON, XOM nach Holding-Umbau: kein deutscher Yahoo-Ticker gefunden; NEE/DUK geprüft 29.11.). ADRs mit Verhältnis ≠ 1: deutsche Aktie eintragen UND Verhältnis in ADR_VERHAELTNIS.
DE_LISTING = {"GOOGL": "ABEA.DE", "VZ": "BAC.DE", "CHKP": "CPW.F", "NVDA": "NVD.DE", "JNJ": "JNJ.DE",
              "IBM": "IBM.DE", "ARW": "ARW.F", "TMUS": "TM5.DE", "T": "SOBA.DE", "MSFT": "MSF.DE", "PG": "PRG.DE",
              "GM": "8GM.DE", "F": "FMC1.DE", "TTE": "TOTB.DE", "GEV": "Y5C.DE", "AMZN": "AMZ.DE", "META": "FB2A.DE",
              "ANT": "1ANT.DE", "FCX": "FPMB.DE", "BKNG": "PCE1.DE", "LIN": "LIN.DE", "MDT": "2M6.DE", "UNH": "UNH.DE", "MCD": "MDO.DE", "UNP": "UNP.DE", "CVX": "CHV.DE", "LLY": "LLY.DE", "AVGO": "1YD.DE", "NEE": "FP3.DE", "DUK": "D2MN.DE",
              # geprüft 01.12.2026 (±3 %); ohne Listing: HON, GE, DD (2X0 ≠ nach Reverse-Split), XOM. Seit 02.12. nur
              # Symbolstamm-Lieferant: overlay_de nimmt den jüngsten Abschluss über alle Plätze (plaetze()).
              "RTX": "5UR.DE", "LMT": "LOM.DE", "GD": "GDX.DE", "MMM": "MMM.DE", "ETN": "3EC.DE", "DE": "DCO.DE",
              "CAT": "CAT1.DE", "MRK": "6MK.DE", "PFE": "PFE.DE", "ABBV": "4AB.DE", "ABT": "ABL.DE", "TMO": "TN8.DE",
              "DHR": "DAP.DE", "CVS": "CVS.DE", "AZN": "ZEG.F", "NVO": "NOV.DE",
              "CRM": "FOO.DE",  # geprüft 03.12.2026: Xetra 177,76 € vs. 192,37 $ / 1,09 (+0,7 %)
              # je Aktie (Verhältnis unten), geprüft 02.12.2026 gegen ADR/FX/Verhältnis (±1,5 %); BHP ohne deutsches Listing
              "SHEL": "R6C0.DE", "BP": "BPE5.DE",
              "PAYX": "PCX.DE",  # geprüft 21.12.2026: Xetra 104,04 € vs. 109,81 $ / 1,073 (+1,7 %)
              "MU": "MTE.DE",  # geprüft 18.12.2026: Xetra 730,90 € vs. 801,79 $ / 1,076 (−1,9 %)
              # geprüft 18.12.2026: Median 10 Tage je Platz gegen US-Schluss/EURUSD < ±3 %; TSFA = ADR (Verhältnis 1).
              # LUMN wird dünn gehandelt (Einzeltage bis 12 % daneben).
              "AAPL": "APC.DE", "AMD": "AMD.DE", "CL": "CPA.DE", "CMCSA": "CTP2.DE", "CSCO": "CIS.DE", "DIS": "WDP.DE",
              "INTC": "INL.DE", "KHC": "KHNZ.DE", "KO": "CCC3.DE", "LUMN": "CYTH.F", "MDLZ": "KTF.DE", "MRVL": "9MW.DE",
              "ORCL": "ORC.DE", "PEP": "PEP.DE", "PM": "4I1.DE", "QCOM": "QCI.DE", "TSLA": "TL0.DE", "TSM": "TSFA.F",
              "TXN": "TII.DE", "SPCX": "SPX.DE",
              }

# Aktien je ADR (Nutzerentscheid 02.12.2026): Bewertung und Ticker laufen je ADR, TR handelt die Aktie. Kurse bleiben hier
# in ADR-Einheiten (Register, Kalibrierung); portfolio_service.je_aktie rechnet Kurs UND Bewertung für das Depot um.
ADR_VERHAELTNIS = {"SHEL": 2, "BP": 6, "BHP": 2}


DE_PLAETZE = (".DE", ".F", ".SG", ".MU", ".DU")   # Xetra, Frankfurt, Stuttgart, München, Düsseldorf (Yahoo)


def plaetze(sym: str) -> list[str]:
    """Alle deutschen Yahoo-Plätze zum selben Symbolstamm (ARW.F ⇒ ARW.DE, ARW.F, ARW.SG, …), der eingetragene zuerst."""
    stamm = sym.rsplit(".", 1)[0]
    return [sym] + [stamm + p for p in DE_PLAETZE if stamm + p != sym]


def juengster(quotes: pd.DataFrame, syms: list[str]) -> tuple[pd.Timestamp, float] | None:
    """(Zeitpunkt, Kurs) des jüngsten Abschlusses über *syms*; bei gleichem Zeitpunkt gewinnt der frühere in der Liste."""
    best = None
    for sym in syms:
        s = quotes[sym].dropna() if sym in quotes else pd.Series(dtype=float)
        if not s.empty and (best is None or s.index[-1] > best[0]):
            best = (s.index[-1], float(s.iloc[-1]))
    return best


def overlay_de(df: pd.DataFrame, de: dict[str, list[str]], de_quotes: pd.DataFrame | None = None) -> pd.DataFrame:
    """Ist die US-Börse noch zu (letzter US-Kurs älter als der deutsche), gilt der jüngste deutsche Abschluss über alle
    Plätze × EURUSD als heutiger Kurs in USD. Ein fest gewählter Platz reicht nicht: Parketthandel wie ARW.F hat oft nur
    einen Abschluss am Morgen (02.12.2026: 166 € um 08:10, Stuttgart 170 € um 09:15, TR 170 €).
    *de_quotes*: 15-Min.-Kurse mit Uhrzeit. Fehlt der deutsche Abruf, bleibt der US-Schluss (kein Abbruch)."""
    if not de:
        return df
    if de_quotes is None:
        try:
            import yfinance as yf
            syms = sorted({s for v in de.values() for s in v})
            de_quotes = yf.download(syms, period="5d", interval="15m", progress=False, auto_adjust=True)["Close"]
            if isinstance(de_quotes, pd.Series):
                de_quotes = de_quotes.to_frame(syms[0])
        except Exception:
            return df
    if de_quotes.index.tz is not None:
        de_quotes = de_quotes.tz_convert("Europe/Berlin")
    df = df.copy()
    fx = df[FX_TICKER].ffill()
    for us, syms in de.items():
        best = juengster(de_quotes, syms)
        if best is None:
            continue
        day = pd.Timestamp(best[0].date())
        if day <= df[us].dropna().index[-1]:
            continue
        if day not in df.index:
            df.loc[day] = float("nan")
            df = df.sort_index()
            fx = df[FX_TICKER].ffill()
        df.loc[day, us] = best[1] * float(fx.loc[day]) * ADR_VERHAELTNIS.get(us, 1)   # deutsche Aktie ⇒ ADR-Einheit
    return df


# Laufzeit 10 J. (Nutzerentscheid 04.12.2026): Damodarans ERP ist gegen die 10-jährige Staatsanleihe abgeleitet und der
# Horizont im Faktor-Modus ist 10 J. ⇒ Messlatte, Zinsparität und Fremdkapitalkosten auf 10 J. (vorher 3 J.).
LAUFZEIT = 10
BUND_URL = ("https://api.statistiken.bundesbank.de/rest/data/BBSIS/"
            "D.I.ZST.ZI.EUR.S1311.B.A604.R{jahre:02d}XX.R.A.A._Z._Z.A?format=csv&lang=de&lastNObservations=1")


def fetch_bund(jahre: int = LAUFZEIT) -> tuple[float, str]:
    """Rendite Bundesanleihe *jahre* J. (Bundesbank-Zinsstruktur, Svensson) als Dezimalzahl und Datum."""
    from urllib.request import urlopen

    with urlopen(BUND_URL.format(jahre=jahre), timeout=15) as r:
        last = r.read().decode("utf-8-sig").strip().splitlines()[-1]
    day, value = last.split(";")[:2]
    return float(value.replace(",", ".")) / 100, day


TREASURY_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS{jahre}&cosd={start}"


def fetch_treasury(jahre: int = LAUFZEIT) -> tuple[float, str]:
    """Rendite US-Treasury *jahre* J. (FRED DGS*, Prozent; Feiertage leer) als Dezimalzahl und Datum."""
    from datetime import date, timedelta
    from urllib.request import urlopen

    with urlopen(TREASURY_URL.format(jahre=jahre, start=date.today() - timedelta(days=30)), timeout=15) as r:
        rows = [ln.split(",") for ln in r.read().decode("utf-8-sig").strip().splitlines()[1:]]
    day, value = [x for x in rows if x[1].strip()][-1]
    return float(value) / 100, day


JGB_URL = "https://www.mof.go.jp/english/policy/jgbs/reference/interest_rate/jgbcme.csv"


def parse_jgb(text: str, jahre: int = LAUFZEIT) -> tuple[float, str]:
    """Letzte Zeile mit Wert aus der MoF-Zinskurve (Date,1Y,2Y,…,10Y,…; Prozent) ⇒ (*jahre* J. dezimal, Datum)."""
    rows = [ln.split(",") for ln in text.splitlines() if ln[:2] == "20" and len(ln.split(",")) > jahre]
    r = [r for r in rows if r[jahre].strip()][-1]
    return float(r[jahre]) / 100, r[0]


def fetch_jgb(jahre: int = LAUFZEIT) -> tuple[float, str]:
    """Rendite japanische Staatsanleihe *jahre* J. (Finanzministerium Japan, laufender Monat)."""
    from urllib.request import urlopen

    with urlopen(JGB_URL, timeout=15) as r:
        return parse_jgb(r.read().decode("utf-8", "replace"), jahre)


DAMODARAN_HOME = "https://pages.stern.nyu.edu/~adamodar/New_Home_Page/home.htm"
ERP_RUECKFALL = (0.0423, "2026-01-05")   # Damodaran Jan. 2026 [primär geprüft], falls nie ein Abruf gelang


def parse_damodaran_erp(html: str) -> tuple[float, str]:
    """„Implied ERP on November 1, 2026 = 4.41% (Trailing 12 month, with adjusted payout)…“ ⇒ (0,0441, "2026-11-01")."""
    import re
    from datetime import datetime

    text = re.sub(r"<[^>]+>", " ", html)
    m = re.search(r"Implied ERP on\s+([A-Za-z]+\s+\d{1,2},\s*\d{4})\s*=\s*([\d.]+)\s*%", text)
    if not m:
        raise ValueError("Implied ERP nicht gefunden (Seitenaufbau geändert?)")
    day = datetime.strptime(re.sub(r"\s+", " ", m.group(1)), "%B %d, %Y").date().isoformat()
    return float(m.group(2)) / 100, day


def fetch_damodaran_erp() -> tuple[float, str, bool]:
    """Aktuelle implizite ERP (Damodaran, monatlich, S&P 500, Trailing 12 Monate mit angepasster Ausschüttung) als
    (Dezimalzahl, Datum, frisch). Erfolgreiche Abrufe landen in <SOTP_DATA>/erp.json; fällt der Abruf aus, gilt der
    letzte gespeicherte Wert (frisch = False)."""
    import json
    from urllib.request import Request, urlopen

    from infrastructure.sec_xbrl import UA, data_dir
    f = data_dir() / "erp.json"
    try:
        with urlopen(Request(DAMODARAN_HOME, headers={"User-Agent": UA}), timeout=15) as r:
            erp, day = parse_damodaran_erp(r.read().decode("utf-8", errors="replace"))
        f.write_text(json.dumps({"erp": erp, "datum": day}), encoding="utf-8")
        return erp, day, True
    except Exception:  # Netz oder Seitenaufbau: letzter bekannter Wert statt Abbruch
        if f.exists():
            d = json.loads(f.read_text(encoding="utf-8"))
            return d["erp"], d["datum"], False
        return *ERP_RUECKFALL, False
