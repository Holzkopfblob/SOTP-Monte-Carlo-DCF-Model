"""Bestandssicht: was im Depot liegt, was es gebracht hat, was das Modell dazu sagt und was als Nächstes ansteht.

Verbindet das Ergebnis von rebalance (Kurse, Bewertung, Alpha, Ziel, Order) mit den Depotdaten (Einstand, Kaufdatum)
und der Research-Ablage im Vault ($SOTP_RESEARCH: termine.csv, Firmen/<TICKER>.md).
"""
from __future__ import annotations

import csv
import re
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from application.calibration_service import MELDUNG
from domain.ledger import book
from infrastructure import paths

RESEARCH = paths.research()
CASH = "Cash (EUR)"


def next_events(research: Path = RESEARCH, today: date | None = None) -> dict[str, str]:
    """Nächster offener Termin je Ticker aus termine.csv als Text (überfällige zuerst markiert)."""
    today = today or date.today()
    path = research / "termine.csv"
    if not path.exists():
        return {}
    out: dict[str, tuple[str, str]] = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f, delimiter=";"):
            if r.get("status") == "erledigt":
                continue
            if r["ticker"] not in out or r["datum"] < out[r["ticker"]][0]:
                out[r["ticker"]] = (r["datum"], r["ereignis"])
    return {t: ("⚠ " if d < today.isoformat() else "") + f"{d[8:10]}.{d[5:7]}. {e}" for t, (d, e) in out.items()}


QUARTAL_TAGE = 91    # eine spätere Periode endet frühestens ein Quartal nach dem Datenstand
ALT_TAGE = 270       # Halbjahresberichter: 30.06. → Jahreszahlen im März ≈ 260 Tage


RUHT_AB = 1.3        # Nutzerentscheid 19.12.2026: nicht gehalten, Ziel 0, Kurs > 1,3 × Wert ⇒ ruht


def ruhende(depot: dict, journal: pd.DataFrame) -> set[str]:
    """Ticker, die nur noch zum Jahresabschluss analysiert werden. Ohne eigenen Zustand: aus Bestand und letztem Lauf,
    also wacht ein Titel von selbst auf, sobald der Kurs wieder höchstens 30 % über dem Wert liegt."""
    if journal.empty:
        return set()
    j = journal[journal["datum"] == journal["datum"].max()]
    gehalten = {p["ticker"] for p in depot.get("positionen") or [] if float(p.get("stueck") or 0) > 0}
    teuer = j[(j["ziel_w"] == 0) & (j["p50_eur"] > 0) & (j["kurs_eur"] > RUHT_AB * j["p50_eur"])]
    return set(teuer["ticker"]) - gehalten


def termin_zaehlt(ereignis: str, ruht: bool) -> bool:
    """Bei ruhenden Titeln zählt nur der Jahresabschluss."""
    if not ruht:
        return True
    return not re.search(r"\bQ[1-3]\b|H1|9M|10-Q", ereignis) and bool(re.search(r"Q4|GJ|FY|Jahres|10-K|20-F", ereignis))


def kurssprung(reihe: pd.Series, stichtag: str) -> str:
    """Grund zum Nachziehen aus dem Kurs: > 10 % in 5 Handelstagen oder > 20 % seit der Bewertung, sonst "".
    Bewegungen vor der letzten Bewertung zählen nicht."""
    r = reihe.dropna()
    alt = r[:stichtag] if stichtag else r[:0]
    seit = f"seit Bewertung {stichtag[8:10]}.{stichtag[5:7]}."
    fenster = []                                   # (Referenzkurs, Schwelle, Text)
    if len(r) > 5:
        if len(alt) and alt.index[-1] > r.index[-6]:
            fenster.append((alt.iloc[-1], 0.10, seit))
        else:
            fenster.append((r.iloc[-6], 0.10, "in 5 Tagen"))
    if len(alt):
        fenster.append((alt.iloc[-1], 0.20, seit))
    for ref, schwelle, text in fenster:
        if abs(x := r.iloc[-1] / ref - 1) > schwelle:
            return f"Kurs {x * 100:+.0f} %".replace("-", "−") + f" {text}"
    return ""


def work_queue(table: pd.DataFrame, positions: list[dict], datenstand: dict[str, str], total: float,
               research: Path = RESEARCH, today: date | None = None, spruenge: dict[str, str] | None = None) -> pd.DataFrame:
    """Bewertungen, die nachgezogen werden sollten, nach Euro-Wirkung: nur Titel mit max(Ist, Ziel) > 0.
    datenstand: Firma → Bilanzstichtag der Bewertung (ISO), nicht das Rechendatum (Massen-Neubewertungen setzen es neu).
    Gruppe 1: offene Meldung (Quartal/GJ) ≤ heute, die mehr als 91 Tage nach dem Datenstand liegt, also eine spätere
    Periode betrifft; Gruppe 2: Kurssprung (spruenge: Ticker → Grund). Gruppe 3: Datenstand > 270 Tage alt oder unbekannt.
    ponytail: Ziel-0-Titel mit überholter Bewertung (verpasster Kauf) fehlen bewusst; aufnehmen, wenn ein solcher Titel
    nach einem Update Gewicht bekommt. Jahresberichte > 91 Tage nach GJ-Ende würden fälschlich auftauchen ⇒ „erledigt“."""
    today = today or date.today()
    meldungen: dict[str, list[dict]] = {}
    path = research / "termine.csv"
    if path.exists():
        with open(path, encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f, delimiter=";"):
                if r.get("status") != "erledigt" and r["datum"] <= today.isoformat() and MELDUNG.search(r["ereignis"]):
                    meldungen.setdefault(r["ticker"], []).append(r)
    t = table[table["Firma"] != CASH].set_index("Firma")
    rows = []
    for pos in positions:
        if pos["firma"] not in t.index:
            continue
        r = t.loc[pos["firma"]]
        gewicht = max(float(r["Ist-Gewicht"]), float(r["Ziel-Gewicht"]))
        if gewicht <= 1e-4:
            continue
        try:
            stand = date.fromisoformat(datenstand.get(pos["firma"]) or "")
        except ValueError:
            stand = None
        grenze = (stand + timedelta(days=QUARTAL_TAGE)).isoformat() if stand else "9999"
        neu = sorted((m for m in meldungen.get(pos["ticker"], []) if m["datum"] > grenze), key=lambda m: m["datum"])
        sprung = (spruenge or {}).get(pos["ticker"], "")
        if neu:
            m = neu[-1]
            gruppe, grund, aktion = 1, f"Meldung {m['datum'][8:10]}.{m['datum'][5:7]}. {m['ereignis']}", m["aktion"]
            grund += f"; {sprung}" if sprung else ""
        elif sprung:
            gruppe, grund, aktion = 2, sprung, ""
        elif stand is None or (today - stand).days > ALT_TAGE:
            gruppe, aktion = 3, ""
            grund = "Datenstand unbekannt" if stand is None else f"Datenstand {(today - stand).days} Tage alt"
        else:
            continue
        rows.append({"Firma": pos["firma"], "Grund": grund, "Datenstand": stand.isoformat() if stand else "",
                     "Gewicht": gewicht, "Betrag €": gewicht * total, "Aktion": aktion, "_g": gruppe})
    if not rows:
        return pd.DataFrame(columns=["Firma", "Grund", "Datenstand", "Gewicht", "Betrag €", "Aktion"])
    df = pd.DataFrame(rows).sort_values(["_g", "Betrag €"], ascending=[True, False])
    return df.drop(columns="_g").reset_index(drop=True)


def thesis(ticker: str, research: Path = RESEARCH, max_len: int = 160) -> str:
    """Erster inhaltlicher Satz unter „## These“ im Dossier (ohne Entwurfs-Hinweis), sonst leer."""
    path = research / "Firmen" / f"{ticker}.md"
    if not path.exists():
        return ""
    m = re.search(r"## These\n(.*?)(\n## |\Z)", path.read_text(encoding="utf-8"), re.S)
    if not m:
        return ""
    lines = [ln.strip() for ln in m.group(1).splitlines() if ln.strip() and not ln.strip().startswith("_")]
    text = " ".join(lines)
    first = re.split(r"(?<=[.!?])\s", text, maxsplit=1)[0] if text else ""
    return first if len(first) <= max_len else first[: max_len - 1] + "…"


def _ledger_cols(k, unrealisiert: float) -> dict:
    """Realisiert, Dividenden, Gebühren und Gesamtergebnis (unrealisiert + realisiert + Dividenden) je Titel."""
    if k is None:
        return {"Realisiert €": np.nan, "Dividenden €": np.nan, "Ergebnis gesamt €": np.nan}
    return {"Realisiert €": k.realisiert, "Dividenden €": k.dividenden,
            "Ergebnis gesamt €": unrealisiert + k.realisiert + k.dividenden}


def _action(row: pd.Series) -> str:
    if row.get("Umsetzung") == "Sparplan":
        return f"Sparplan {row['Sparplan €/Monat']:,.0f} €/Monat".replace(",", ".")
    o = float(row.get("Order €") or 0.0)
    if o > 0.5:
        return f"Kaufen {o:,.0f} €".replace(",", ".")
    if o < -0.5:
        return ("Alles verkaufen" if row["Ziel-Gewicht"] < 1e-4 else f"Verkaufen {-o:,.0f} €").replace(",", ".")
    return "Halten"


def closed_positions(positions: list[dict], transaktionen: list[dict]) -> pd.DataFrame:
    """Vollständig verkaufte Positionen mit Ergebnis (realisiert + Dividenden − sonstige Gebühren)."""
    names = {p["ticker"]: p["firma"] for p in positions}
    rows = []
    for tic, k in book(transaktionen or []).items():
        if not k.geschlossen:
            continue
        tx = [t for t in transaktionen if t["ticker"] == tic]
        rows.append({"Firma": names.get(tic, tic), "Ticker": tic,
                     "Gekauft": min(str(t["datum"]) for t in tx if t["typ"] == "kauf"),
                     "Verkauft": max(str(t["datum"]) for t in tx if t["typ"] == "verkauf"),
                     "Investiert €": k.investiert, "Erlös €": k.erloese,
                     "Realisiert €": k.realisiert, "Dividenden €": k.dividenden,
                     "Ergebnis €": k.realisiert + k.dividenden,
                     "Ergebnis %": (k.realisiert + k.dividenden) / k.investiert if k.investiert else np.nan})
    return pd.DataFrame(rows)


def holdings(table: pd.DataFrame, positions: list[dict], cash_eur: float, today: date | None = None,
             research: Path = RESEARCH, transaktionen: list[dict] | None = None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """(gehaltene Positionen, neue Kandidaten mit Ziel > 0, Summen). Gewinn = (Kurs − Einstand) × Stück;
    mit Transaktionsbuch zusätzlich realisierte Gewinne (FIFO), Dividenden, Gebühren und Gesamtergebnis je Titel."""
    today = today or date.today()
    konten = book(transaktionen or [])
    t = table[table["Firma"] != CASH].set_index("Firma")
    events = next_events(research, today)
    rows = []
    for pos in positions:
        if pos["firma"] not in t.index:
            continue
        r = t.loc[pos["firma"]]
        st_ = float(pos.get("stueck") or 0.0)
        ein = pos.get("einstand_eur")
        ein = float(ein) if ein not in (None, "") and np.isfinite(float(ein)) else np.nan
        try:
            held_days = (today - date.fromisoformat(pos.get("kaufdatum") or "")).days
        except ValueError:
            held_days = np.nan
        wert = st_ * float(r["Kurs €"])
        rows.append({
            "Firma": pos["firma"], "Ticker": pos["ticker"], "Stück": st_, "Kurs €": float(r["Kurs €"]),
            "Wert €": wert, "Gewicht": float(r["Ist-Gewicht"]),
            "Einstand €": ein, "Gewinn €": (float(r["Kurs €"]) - ein) * st_ if st_ else np.nan,
            "Gewinn %": float(r["Kurs €"]) / ein - 1 if st_ and ein and np.isfinite(ein) else np.nan,
            "Haltedauer (Tage)": held_days,
            **_ledger_cols(konten.get(pos["ticker"]), (float(r["Kurs €"]) - ein) * st_ if st_ and np.isfinite(ein) else 0.0),
            "Fairer Wert €": float(r["Wert P50 €"]), "Potenzial": float(r["Upside P50"]),
            "Rendite p. a.": r.get("Rendite p. a.", np.nan), "Beta": r.get("Beta", np.nan),
            "Alpha p. a.": r.get("Vorsprung p. a.", np.nan),
            "Ziel-Gewicht": float(r["Ziel-Gewicht"]), "Aktion": _action(r),
            "Bewertung": str(r.get("Stand") or ""), "Nächster Termin": events.get(pos["ticker"], ""),
            "These": thesis(pos["ticker"], research),
        })
    df = pd.DataFrame(rows)
    if df.empty:
        return df, df, {"wert": 0.0, "cash": cash_eur, "gesamt": cash_eur}
    held = df[df["Stück"] > 0].sort_values("Wert €", ascending=False).reset_index(drop=True)
    new = df[(df["Stück"] <= 0) & (df["Aktion"] != "Halten")].sort_values("Ziel-Gewicht", ascending=False)   # Kauf/Sparplan
    known = held["Einstand €"].notna()
    einstand = float((held.loc[known, "Einstand €"] * held.loc[known, "Stück"]).sum())
    gewinn = float(held.loc[known, "Gewinn €"].sum())
    wert = float(held["Wert €"].sum())
    realisiert = float(sum(k.realisiert for k in konten.values()))
    dividenden = float(sum(k.dividenden for k in konten.values()))
    gebuehren = float(sum(k.gebuehren for k in konten.values()))
    totals = {"wert": wert, "cash": cash_eur, "gesamt": wert + cash_eur, "einstand": einstand, "gewinn": gewinn,
              "realisiert": realisiert, "dividenden": dividenden, "gebuehren": gebuehren,
              "ergebnis": gewinn + realisiert + dividenden,
              "warnungen": [f"{t}: {w}" for t, k in konten.items() for w in k.warnungen],
              "gewinn_pct": gewinn / einstand if einstand else np.nan, "n": int(len(held)),
              "ohne_einstand": held.loc[~known, "Firma"].tolist(),
              "alpha_gewichtet": float(np.nansum(held["Alpha p. a."] * held["Wert €"]) / wert) if wert else np.nan}
    return held, new.reset_index(drop=True), totals


def waehrung_aus_ticker(ticker: str) -> str:
    """Handelswährung am Yahoo-Ticker: ohne Endung US-Dollar, .T Yen, sonst Euro (alle Depotplätze sind EUR-Börsen)."""
    return "USD" if "." not in ticker else "JPY" if ticker.endswith(".T") else "EUR"


def kurse_je_stueck(roh: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    """Rohe Schlusskurse (ohne Dividende) in EUR je Trade-Republic-Stück: ADR mit Verhältnis ÷ r (SHEL-ADR = 2 Aktien)."""
    from infrastructure.market_data import ADR_VERHAELTNIS, to_eur
    return pd.DataFrame({t: to_eur(roh, t, waehrung_aus_ticker(t)) / ADR_VERHAELTNIS.get(t, 1)
                         for t in tickers if t in roh})


def _fluss(t: dict) -> float:
    """Geld ins Aktiendepot (+) bzw. heraus (−) je Transaktion, mit denselben Beträgen wie domain.ledger.book."""
    f = lambda k: float(t.get(k) or 0.0)
    typ = str(t.get("typ") or "").lower()
    if typ == "kauf":
        return f("stueck") * f("kurs_eur") + f("gebuehr_eur") + f("steuer_eur")
    if typ == "verkauf":
        return -(f("stueck") * f("kurs_eur") - f("gebuehr_eur") - f("steuer_eur"))
    if typ == "dividende":
        return -f("betrag_eur")
    return f("betrag_eur") if typ == "gebuehr" else 0.0


def werte_je_titel(transaktionen: list[dict], kurse: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(Wert € je Tag und Ticker, Geldfluss € je Tag und Ticker) ab der ersten Transaktion; leer ohne Daten.
    Transaktion am Nicht-Handelstag zählt am nächsten Handelstag; Tage ohne Kurs nehmen den letzten (sonst nächsten)."""
    tx = [t for t in transaktionen if t.get("datum")]
    if not tx or kurse.empty:
        return pd.DataFrame(), pd.DataFrame()
    idx = kurse.index[kurse.index >= pd.Timestamp(min(str(t["datum"]) for t in tx))]
    if idx.empty:
        return pd.DataFrame(), pd.DataFrame()
    tage = lambda d: idx[min(idx.searchsorted(pd.Timestamp(str(d))), len(idx) - 1)]
    cols = sorted(set(kurse.columns) | {str(t["ticker"]) for t in tx})
    stueck = pd.DataFrame(0.0, index=idx, columns=cols)
    fluss = pd.DataFrame(0.0, index=idx, columns=cols)
    for t in tx:
        tag, tic, typ = tage(t["datum"]), str(t["ticker"]), str(t.get("typ") or "").lower()
        fluss.loc[tag, tic] += _fluss(t)
        if typ in ("kauf", "verkauf"):
            stueck.loc[tag, tic] += (1 if typ == "kauf" else -1) * float(t.get("stueck") or 0.0)
    px = kurse.reindex(index=idx, columns=cols).ffill().bfill().fillna(0.0)   # ohne Kursreihe: 0 € (Seite warnt)
    return stueck.cumsum().clip(lower=0.0) * px, fluss


def beitrag_je_titel(werte: pd.DataFrame, fluss: pd.DataFrame) -> pd.Series:
    """Ergebnis € je Ticker seit Start: Wert heute − Käufe + Verkaufserlöse + Dividenden (auch verkaufte Titel).
    Summe = Ergebnis des Depots (depot_verlauf)."""
    return (werte.iloc[-1] - fluss.sum()).sort_values(ascending=False)


def gewichte_verlauf(werte: pd.DataFrame, gruppe: dict[str, str]) -> pd.DataFrame:
    """Anteil je Gruppe am Aktiendepot je Tag (Zeilen summieren auf 1; Tage ohne Bestand fallen weg)."""
    g = werte.T.groupby(lambda t: gruppe.get(t) or "Ohne Gruppe").sum().T
    summe = g.sum(axis=1)
    return g[summe > 0].div(summe[summe > 0], axis=0)


def geldgewichtet(v: pd.DataFrame) -> dict[str, float]:
    """Rendite auf das im Schnitt gebundene Kapital (Modified Dietz über den ganzen Zeitraum), Depot und ETF-Schatten:
    Ergebnis € / Mittel der Tage über (Vortageswert + halber Fluss). Die kleine Anfangsphase wiegt nur mit ihrem Geld."""
    fl = v["Netto investiert €"].diff().fillna(v["Netto investiert €"].iloc[0])
    out = {}
    for name, wert in (("Depot", v["Depot €"]), ("ETF", v["ETF gleiche Käufe €"])):
        kapital = (wert.shift(1, fill_value=0.0) + fl / 2).mean()
        out[name] = float((wert.iloc[-1] - fl.sum()) / kapital) if kapital > 1e-9 else float("nan")
    return out


def _twr(wert: pd.Series, fluss: pd.Series) -> pd.Series:
    """Zeitgewichteter Index (Start 1) nach Modified Dietz je Tag: r_t = (V_t − V_{t−1} − F_t) / (V_{t−1} + F_t / 2)."""
    vorher = wert.shift(1, fill_value=0.0)
    basis = vorher + fluss / 2
    r = np.where(basis > 1e-9, (wert - vorher - fluss) / basis.where(basis > 1e-9, 1.0), 0.0)
    return pd.Series(np.cumprod(1 + r), index=wert.index)


def depot_verlauf(transaktionen: list[dict], kurse: pd.DataFrame, etf: pd.Series) -> pd.DataFrame:
    """Täglicher Verlauf des Aktiendepots aus dem Transaktionsbuch (Cash bleibt außen vor: seine Historie fehlt).
    kurse: EUR je Stück (kurse_je_stueck), etf: Weltmarkt-ETF in EUR (thesaurierend). Spalten:
    Depot €, Netto investiert € (Käufe − Erlöse − Dividenden), ETF gleiche Käufe € (dieselben Beträge an denselben Tagen
    in den ETF, ohne Ordergebühr: Nutzer würde einen kostenlosen Sparplan nehmen, 04.12.2026; die TER steckt schon
    im ETF-Kurs), Depot % / ETF % (zeitgewichtet, kumuliert; ETF % auf den ETF mit gleichen Käufen, dieselbe Rechnung) und Rückgang vom Hoch geldgewichtet: Ergebnis € (Depot −
    netto investiert) unter seinem bisherigen Hoch, in % vom bis dahin höchsten netto eingesetzten Geld (Verkäufe
    senken die Basis nicht, sonst explodiert der Prozentwert nach einem Teilverkauf; Nutzerentscheid
    04.12.2026: die winzige Anfangsphase soll nicht wie bei der TWR den Rückgang bestimmen).
    Zeitgewichtet je Tag nach Modified Dietz: r_t = (V_t − V_{t−1} − F_t) / (V_{t−1} + F_t / 2). Der Zähler ist der
    exakte Tagesgewinn in € (Ausführungskurs, Gebühren), der Nenner zählt den Fluss halb, weil er irgendwann am Tag
    floss. Käufe am Hoch verzerren so kaum (geldgewichtet täten sie es).
    ponytail: Schlusskurse statt Intraday; genauer erst mit Kursen zur Ausführungszeit."""
    werte, fl = werte_je_titel(transaktionen, kurse)
    if werte.empty:
        return pd.DataFrame()
    idx, wert, fluss = werte.index, werte.sum(axis=1), fl.sum(axis=1)
    depot_idx = _twr(wert, fluss)
    e = etf.reindex(idx).ffill().bfill()
    schatten = (fluss / e).cumsum() * e          # dieselben Beträge an denselben Tagen in den ETF
    ni = fluss.cumsum()
    ergebnis = wert - ni
    rueck_eur = ergebnis - ergebnis.cummax().clip(lower=0.0)          # Hoch mindestens 0 €: Start zählt als Hoch
    out = pd.DataFrame({
        "Depot €": wert, "Netto investiert €": ni,
        "ETF gleiche Käufe €": schatten,
        "Depot %": depot_idx - 1, "ETF %": _twr(schatten, fluss) - 1,
        "Rückgang vom Hoch €": rueck_eur,                           # Rangfolge nach € (Seite)
        "Rückgang vom Hoch": (rueck_eur / ni.cummax().where(ni.cummax() > 1e-9)).fillna(0.0),
    })
    return out
