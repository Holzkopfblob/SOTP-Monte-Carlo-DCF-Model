"""Lesefunktionen fürs Pult: Depot, Journal, Bewertungen, Termine. Schreibt nichts.

Pfade werden bei jedem Aufruf über infrastructure/paths.py gelesen (Tests setzen SOTP_*). holdings_service.RESEARCH ist
beim Import eingefroren ⇒ research immer ausdrücklich übergeben.
"""
from __future__ import annotations

import csv
import json
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from application.holdings_service import kurssprung, ruhende, termin_zaehlt, work_queue
from domain.calibration import verdict
from presentation.charts.portfolio import CASH, group_treemaps
from presentation.format import num
from application.portfolio_service import find_valuations, journal_path, load_depot, load_journal
from infrastructure import paths
from infrastructure.config_io import build_simulation_config
from infrastructure.monte_carlo_engine import MonteCarloEngine


def _lies(f: Path) -> dict:
    return json.loads(f.read_text(encoding="utf-8"))


def _termine(research: Path, heute: date) -> list[dict]:
    """Offene Zeilen aus termine.csv, nach Datum; vergangene bleiben bis 'erledigt' sichtbar (ueberfaellig)."""
    f = research / "termine.csv"
    if not f.exists():
        return []
    with open(f, encoding="utf-8-sig", newline="") as h:
        offen = [r for r in csv.DictReader(h, delimiter=";") if r.get("status") != "erledigt"]
    for r in offen:
        r["ueberfaellig"] = r["datum"] < heute.isoformat()
    return sorted(offen, key=lambda r: r["datum"])


def margenpuffer(p50: float, p50_minus3: float, kurs_zu_p50: float) -> float | None:
    """Um wie viele Prozentpunkte alle Margen tiefer liegen dürfen, bis der Wert beim Kurs ist (linear aus dem
    gespeicherten Szenario „Margen −3 pp“; None, wenn −3 pp den Wert um weniger als 5 % senken, z. B. Holdings)."""
    if not p50 or (p50 - p50_minus3) / p50 < 0.05:
        return None
    return 3 * (1 - kurs_zu_p50) / (1 - p50_minus3 / p50)


def puffer_je_firma(depot: dict, titel: list[dict]) -> dict[str, float]:
    """Firma → Margenpuffer in pp aus der jüngsten Bewertung und Kurs/P50 des Laufs (währungsfrei)."""
    vals = find_valuations(depot.get("bewertungen_ordner", ""))
    out = {}
    for r in titel:
        files = vals.get(r["Firma"])
        if not files or not r.get("Wert P50 €"):
            continue
        cfg = _lies(files[-1])
        erg = cfg.get("ergebnis") or {}
        # „… (Margen −3 pp)“ senkt nur das erste Segment ⇒ zählt nur bei Ein-Segment-Firmen
        ein_segment = len((cfg.get("ui_state") or {}).get("segments") or []) == 1
        m3 = next((z["p50"] for z in (erg.get("szenarien") or {}).get("zeilen", [])
                   if z["name"] == "Margen −3 pp" or (ein_segment and z["name"].endswith("(Margen −3 pp)"))), None)
        if m3 is not None:
            x = margenpuffer(erg["preis_je_aktie"]["p50"], m3, r["Kurs €"] / r["Wert P50 €"])
            if x is not None:
                out[r["Firma"]] = x
    return out


def lagebild(heute: date | None = None, closes: pd.DataFrame | None = None) -> dict:
    """Startseite: letzter Journal-Lauf je aktueller Position, Kennzahlen, Aufgaben (work_queue), Termine 14 Tage."""
    heute = heute or date.today()
    depot_pfad = paths.depot()
    research = paths.research()
    depot = load_depot(depot_pfad)
    positions = depot.get("positionen") or []
    cash = float(depot.get("cash_eur", 0.0))
    je_firma = {q["firma"]: q for q in positions}

    j = load_journal(journal_path(depot_pfad))
    stand = str(j["datum"].max()) if not j.empty else None
    letzte = (j[(j["datum"].astype(str) == stand) & j["firma"].isin(je_firma)] if stand else j.iloc[0:0]).to_dict("records")

    vals = find_valuations(depot.get("bewertungen_ordner", "")) if stand else {}
    juengste = {firma: _lies(files[-1]) for firma, files in vals.items()}
    zeilen = [{"ticker": je_firma[r["firma"]]["ticker"], "firma": r["firma"], "kurs": float(r["kurs_eur"]),
               "p50": float(r["p50_eur"]),
               "potenzial": float(r["p50_eur"]) / float(r["kurs_eur"]) - 1 if r["kurs_eur"] else None,
               "band": _band(float(r["kurs_eur"]), float(r["p50_eur"]), juengste.get(r["firma"])),
               "ist_w": float(r["ist_w"]), "ziel_w": float(r["ziel_w"]), "rendite_pa": float(r["rendite_pa"])}
              for r in letzte]
    zeilen.sort(key=lambda z: max(z["ist_w"], z["ziel_w"]), reverse=True)
    depotwert = (sum(float(je_firma[z["firma"]].get("stueck", 0.0)) * z["kurs"] for z in zeilen) + cash
                 if stand else None)
    ziel_rendite = sum(z["ziel_w"] * z["rendite_pa"] for z in zeilen) if stand else None

    aufgaben: list[dict] = []
    if stand:
        spruenge = {}
        table = pd.DataFrame({"Firma": [z["firma"] for z in zeilen], "Ist-Gewicht": [z["ist_w"] for z in zeilen],
                              "Ziel-Gewicht": [z["ziel_w"] for z in zeilen]})
        datenstand = {}
        for firma, cfg in juengste.items():
            meta = cfg.get("metadata") or {}
            datenstand[firma] = meta.get("bilanzstichtag") or meta.get("stichtag", "")
            t = je_firma.get(firma, {}).get("ticker")
            if closes is not None and t in closes:
                spruenge[t] = kurssprung(closes[t], meta.get("stichtag", ""))
        wq = work_queue(table, positions, datenstand, depotwert, research=research, today=heute, spruenge=spruenge)
        aufgaben = [{"ticker": je_firma[r["Firma"]]["ticker"], "firma": r["Firma"], "grund": r["Grund"],
                     "betrag": float(r["Betrag €"]), "aktion": r["Aktion"]} for r in wq.to_dict("records")]

    bis = (heute + timedelta(days=14)).isoformat()
    tick = {q["ticker"]: q["firma"] for q in positions}
    ruht = ruhende(depot, j)
    termine = [{"datum": t["datum"], "ticker": t["ticker"], "firma": tick[t["ticker"]], "ereignis": t["ereignis"],
                "ueberfaellig": t["ueberfaellig"]}
               for t in _termine(research, heute) if t["ticker"] in tick and t["datum"] <= bis and termin_zaehlt(t["ereignis"], t["ticker"] in ruht)]

    rechtecke = None
    abweichung: list[dict] = []
    if stand:   # Gruppe wie im Optimierer: eigene Gruppe, sonst Branche; Cash = Rest zu 100 %
        zl = [{"Firma": z["firma"], "Gruppe": je_firma[z["firma"]].get("gruppe") or je_firma[z["firma"]].get("sektor"),
               "Ist-Gewicht": z["ist_w"], "Ziel-Gewicht": z["ziel_w"]} for z in zeilen]
        zl.append({"Firma": CASH, "Gruppe": CASH, "Ist-Gewicht": max(0.0, 1 - sum(z["ist_w"] for z in zeilen)),
                   "Ziel-Gewicht": max(0.0, 1 - sum(z["ziel_w"] for z in zeilen))})
        rechtecke = group_treemaps(pd.DataFrame(zl)).to_json()
        abweichung = [{**z, "betrag": (z["ziel_w"] - z["ist_w"]) * depotwert} for z in zeilen]

    return {"rechtecke": rechtecke,
            "ueber": sorted((a for a in abweichung if a["betrag"] < -0.5), key=lambda a: a["betrag"]),
            "unter": sorted((a for a in abweichung if a["betrag"] > 0.5), key=lambda a: a["betrag"], reverse=True),
            "stand": stand, "depotwert": depotwert, "ziel_rendite": ziel_rendite, "cash": cash,
            "zeilen": zeilen, "aufgaben": aufgaben, "termine": termine,
            "spruenge_geprueft": closes is not None, "ruhend": len(ruht)}


def _band(kurs: float, p50: float, cfg: dict | None) -> tuple[float, float, float] | None:
    """(P5, P50, P95) als Vielfaches des Kurses. Die Spanne stammt aus der Einzelbewertung (deren Währung) und wird
    relativ auf das P50 des Laufs übertragen."""
    pj = ((cfg or {}).get("ergebnis") or {}).get("preis_je_aktie") or {}
    if not kurs or not all(pj.get(k) for k in ("p5", "p50", "p95")):
        return None
    mitte = p50 / kurs
    return mitte * pj["p5"] / pj["p50"], mitte, mitte * pj["p95"] / pj["p50"]


def _abschnitt(text: str, titel: str) -> list[str]:
    """Nichtleere Zeilen unter „## <titel>“ bis zur nächsten Überschrift; Entwurfszeilen (_…) und Listenpunkte ab."""
    zeilen, drin = [], False
    for z in text.splitlines():
        if z.startswith("## "):
            drin = z[3:].strip() == titel
            continue
        z = z.strip()
        if drin and z and not z.startswith("_"):
            zeilen.append(z[2:] if z.startswith(("- ", "* ")) else z)
    return zeilen


def firma(ticker: str, heute: date | None = None) -> dict | None:
    """Firmenseite aus gespeicherten Dateien (ohne Simulation); None, wenn der Ticker nicht im Depot steht."""
    heute = heute or date.today()
    depot = load_depot(paths.depot())
    pos = next((q for q in depot.get("positionen") or [] if q["ticker"].upper() == ticker.upper()), None)
    if pos is None:
        return None
    ticker, name = pos["ticker"], pos["firma"]
    versionen = []
    for f in find_valuations(depot.get("bewertungen_ordner", "")).get(name, []):
        cfg = _lies(f)
        meta, erg = cfg.get("metadata") or {}, cfg.get("ergebnis") or {}
        pj = erg.get("preis_je_aktie") or {}
        versionen.append({"datei": f.name, "pfad": str(f), "stichtag": meta.get("stichtag", ""),
                          "bilanzstichtag": meta.get("bilanzstichtag", ""), "stand": meta.get("stand", ""),
                          "waehrung": meta.get("report_currency", ""), "kurs": meta.get("kurs_bei_recherche"),
                          "p5": pj.get("p5"), "p50": pj.get("p50"), "p95": pj.get("p95"),
                          "szenarien": erg.get("szenarien") or {}, "irr": erg.get("irr"),
                          "reverse_dcf": erg.get("reverse_dcf")})
    jetzt = versionen[-1] if versionen else None

    research = paths.research()
    dossier = research / "Firmen" / f"{ticker}.md"
    text = dossier.read_text(encoding="utf-8") if dossier.exists() else ""

    annahmen: list[dict] = []
    reg = paths.bewertungen() / "annahmen_register.csv"
    if jetzt and reg.exists():
        with open(reg, encoding="utf-8-sig", newline="") as h:
            annahmen = [r for r in csv.DictReader(h) if r["firma"] == name and r["datei"] == jetzt["datei"]]

    termine = [t for t in _termine(research, heute) if t["ticker"] == ticker]
    return {"ticker": ticker, "firma": name, "position": pos, "versionen": versionen, "jetzt": jetzt,
            "these": " ".join(_abschnitt(text, "These")), "entscheidungslog": _abschnitt(text, "Entscheidungslog"),
            "annahmen": annahmen, "termine": termine}


@lru_cache(maxsize=16)
def simuliere(pfad: str, mtime: float):   # mtime nur als Cache-Schlüssel: neue Datei ⇒ neu rechnen
    """Bewertung neu simulieren wie der Assistent (fester Seed aus der Datei ⇒ deterministisch)."""
    return MonteCarloEngine(build_simulation_config(_lies(Path(pfad)))).run()


def waehrungen(ticker_firma: dict[str, str]) -> dict[str, str]:
    """Ticker → Berichtswährung der neuesten Bewertung der Firma (ohne Bewertung: EUR). Fürs Journal, das auch
    verkaufte Titel enthält; früher kam die Währung aus einem Optimierungslauf."""
    vals = find_valuations(load_depot(paths.depot()).get("bewertungen_ordner", ""))
    out = {}
    for t, f in ticker_firma.items():
        dateien = vals.get(f)
        out[t] = (_lies(dateien[-1]).get("metadata") or {}).get("report_currency", "EUR") if dateien else "EUR"
    return out


def lesart(ok: pd.DataFrame, s: dict) -> str:
    """Lesart der Kalibrierung: Urteil, typischer Fehler gegen die Modell-Bandbreite, nötige Bandverbreiterung."""
    text = f"Lesart: {verdict(s)}."
    if len(ok):
        half = (ok["p95"] - ok["p5"]) / 2
        err = (ok["ist_pct"].astype(float) - ok["p50"]).abs()
        factor = float(np.quantile(err / half.replace(0, np.nan), 0.9))
        text += (f" Typischer Fehler {num(err.mean(), 1)} pp bei einer Modell-Bandbreite (P5–P95) von "
                 f"{num((2 * half).mean(), 1)} pp. Für 90 % Abdeckung müssten die Bänder etwa {num(factor, 1)}× "
                 f"breiter sein (bei n = {len(ok)} nur Tendenz).")
    return text
