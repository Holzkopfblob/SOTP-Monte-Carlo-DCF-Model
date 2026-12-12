"""Lesefunktionen fürs Pult: Depot, Journal, Bewertungen, Termine. Schreibt nichts.

Pfade werden bei jedem Aufruf über infrastructure/paths.py gelesen (Tests setzen SOTP_*). holdings_service.RESEARCH ist
beim Import eingefroren ⇒ research immer ausdrücklich übergeben.
"""
from __future__ import annotations

import csv
import json
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from application.holdings_service import work_queue
from application.portfolio_service import find_valuations, journal_path, load_depot, load_journal
from infrastructure import paths


def _lies(f: Path) -> dict:
    return json.loads(f.read_text(encoding="utf-8"))


def _termine(research: Path) -> list[dict]:
    """Offene Zeilen aus termine.csv."""
    f = research / "termine.csv"
    if not f.exists():
        return []
    with open(f, encoding="utf-8-sig", newline="") as h:
        return [r for r in csv.DictReader(h, delimiter=";") if r.get("status") != "erledigt"]


def lagebild(heute: date | None = None) -> dict:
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

    zeilen = [{"ticker": je_firma[r["firma"]]["ticker"], "firma": r["firma"], "kurs": float(r["kurs_eur"]),
               "p50": float(r["p50_eur"]),
               "potenzial": float(r["p50_eur"]) / float(r["kurs_eur"]) - 1 if r["kurs_eur"] else None,
               "ist_w": float(r["ist_w"]), "ziel_w": float(r["ziel_w"]), "rendite_pa": float(r["rendite_pa"])}
              for r in letzte]
    zeilen.sort(key=lambda z: max(z["ist_w"], z["ziel_w"]), reverse=True)
    depotwert = (sum(float(je_firma[z["firma"]].get("stueck", 0.0)) * z["kurs"] for z in zeilen) + cash
                 if stand else None)
    ziel_rendite = sum(z["ziel_w"] * z["rendite_pa"] for z in zeilen) if stand else None

    aufgaben: list[dict] = []
    if stand:
        table = pd.DataFrame({"Firma": [z["firma"] for z in zeilen], "Ist-Gewicht": [z["ist_w"] for z in zeilen],
                              "Ziel-Gewicht": [z["ziel_w"] for z in zeilen]})
        vals = find_valuations(depot.get("bewertungen_ordner", ""))
        datenstand = {}
        for firma, files in vals.items():
            meta = _lies(files[-1]).get("metadata") or {}
            datenstand[firma] = meta.get("bilanzstichtag") or meta.get("stichtag", "")
        wq = work_queue(table, positions, datenstand, depotwert, research=research, today=heute)
        aufgaben = [{"ticker": je_firma[r["Firma"]]["ticker"], "firma": r["Firma"], "grund": r["Grund"],
                     "betrag": float(r["Betrag €"]), "aktion": r["Aktion"]} for r in wq.to_dict("records")]

    bis = (heute + timedelta(days=14)).isoformat()
    tick = {q["ticker"]: q["firma"] for q in positions}
    termine = sorted(({"datum": t["datum"], "ticker": t["ticker"], "firma": tick[t["ticker"]], "ereignis": t["ereignis"]}
                      for t in _termine(research)
                      if t["ticker"] in tick and heute.isoformat() <= t["datum"] <= bis), key=lambda t: t["datum"])

    return {"stand": stand, "depotwert": depotwert, "ziel_rendite": ziel_rendite, "cash": cash,
            "zeilen": zeilen, "aufgaben": aufgaben, "termine": termine}
