"""Depot-Pflege: Formulareingaben prüfen und als Änderung am rohen depot.json speichern.

Roh heißt: so wie in der Datei, ohne die aus dem Transaktionsbuch abgeleiteten Werte (load_depot). Jede Änderung trägt
die Änderungszeit, die beim Laden galt; hat ein Skript (nach_analyse.py) die Datei inzwischen geschrieben, wird nichts
überschrieben."""
from __future__ import annotations

import json
import os
import re
from datetime import date
from pathlib import Path
from typing import Callable, Mapping

from application.portfolio_service import save_depot
from domain.ledger import TYPEN


class Konflikt(Exception):
    """depot.json hat sich seit dem Laden geändert."""


class Ungueltig(ValueError):
    """Eingabe abgewiesen; die Nachricht ist für den Nutzer."""


def stand(path: str | Path) -> int:
    return os.stat(path).st_mtime_ns


def roh(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def aendere(path: str | Path, stand_alt: int, fn: Callable[[dict], None]) -> None:
    # ponytail: Prüfen und Schreiben nicht atomar zusammen; reicht bei einem Nutzer und seltenen Skriptläufen
    if stand(path) != stand_alt:
        raise Konflikt("depot.json hat sich inzwischen geändert (z. B. durch ein Skript). Nichts gespeichert, "
                       "bitte die Eingabe am frischen Stand wiederholen.")
    depot = roh(path)
    fn(depot)
    save_depot(path, depot)


def _zahl(form: Mapping[str, str], feld: str, name: str) -> float | None:
    s = str(form.get(feld) or "").strip().replace(",", ".")
    if not s:
        return None
    if re.fullmatch(r"\d{1,3}(\.\d{3})+", s):   # „2.000“: Tausenderpunkt oder Dezimalpunkt? Lieber fragen als raten
        raise Ungueltig(f"{name}: „{s}“ ist mehrdeutig. Ohne Tausenderpunkt eingeben (2000 oder 2,5).")
    try:
        v = float(s)
    except ValueError:
        raise Ungueltig(f"{name}: „{s}“ ist keine Zahl.") from None
    if v < 0:
        raise Ungueltig(f"{name} darf nicht negativ sein.")
    return v


def _text(form: Mapping[str, str], feld: str) -> str:
    return str(form.get(feld) or "").strip()


def transaktion(form: Mapping[str, str]) -> dict:
    datum = _text(form, "datum")
    try:
        date.fromisoformat(datum)
    except ValueError:
        raise Ungueltig("Datum fehlt oder ist ungültig.") from None
    typ = _text(form, "typ")
    if typ not in TYPEN:
        raise Ungueltig(f"Typ „{typ}“ unbekannt.")
    ticker = _text(form, "ticker")
    if not ticker:
        raise Ungueltig("Ticker fehlt.")
    return {"datum": datum, "ticker": ticker, "typ": typ, "stueck": _zahl(form, "stueck", "Stück"),
            "kurs_eur": _zahl(form, "kurs_eur", "Kurs"), "betrag_eur": _zahl(form, "betrag_eur", "Dividende"),
            "steuer_eur": _zahl(form, "steuer_eur", "Steuer"), "notiz": _text(form, "notiz")}


def position(form: Mapping[str, str]) -> dict:
    firma, ticker = _text(form, "firma"), _text(form, "ticker")
    if not firma or not ticker:
        raise Ungueltig("Firma und Ticker sind Pflicht.")
    pos = {"firma": firma, "ticker": ticker, "stueck": _zahl(form, "stueck", "Stück") or 0.0,
           "einstand_eur": _zahl(form, "einstand_eur", "Einstand"), "kaufdatum": _text(form, "kaufdatum"),
           "gruppe": _text(form, "gruppe"), "sektor": _text(form, "sektor"), "datei": _text(form, "datei")}
    steuer = _zahl(form, "kaufsteuer_pct", "Kaufsteuer")
    return {**pos, "kaufsteuer_pct": steuer} if steuer else pos


def konto(form: Mapping[str, str]) -> dict:
    return {"cash_eur": _zahl(form, "cash_eur", "Cash") or 0.0,
            "cash_zins_pa": _zahl(form, "cash_zins_pa", "Cash-Zins") or 0.0,
            "verlusttopf_eur": _zahl(form, "verlusttopf_eur", "Verlusttopf") or 0.0,
            "etf_stueck": _zahl(form, "etf_stueck", "ETF-Stück") or 0.0,
            "bewertungen_ordner": _text(form, "bewertungen_ordner")}


def _index(liste: list, i: int, was: str) -> None:
    if not 0 <= i < len(liste):
        raise Ungueltig(f"{was} {i} gibt es nicht (mehr).")


def setze_transaktion(depot: dict, i: int | None, tx: dict) -> None:
    if tx["ticker"] not in {p.get("ticker") for p in depot.get("positionen") or []}:
        raise Ungueltig(f"Zu Ticker {tx['ticker']} gibt es keine Position. Erst die Position anlegen.")
    liste = depot.setdefault("transaktionen", [])
    if i is None:
        liste.append(tx)
    else:
        _index(liste, i, "Transaktion")
        liste[i] = {**liste[i], **tx}   # Felder, die das Formular nicht kennt, bleiben


def loesche_transaktion(depot: dict, i: int) -> None:
    liste = depot.get("transaktionen") or []
    _index(liste, i, "Transaktion")
    del liste[i]


def _gebucht(depot: dict, ticker: str) -> bool:
    return any(t.get("ticker") == ticker for t in depot.get("transaktionen") or [])


def setze_position(depot: dict, i: int | None, pos: dict) -> None:
    liste = depot.setdefault("positionen", [])
    if i is not None:
        _index(liste, i, "Position")
        alt_ticker = liste[i].get("ticker")
        if pos["ticker"] != alt_ticker and _gebucht(depot, alt_ticker):
            raise Ungueltig(f"{alt_ticker} hat Transaktionen; der Ticker lässt sich nicht ändern. "
                            "Neue Position anlegen und die Transaktionen umbuchen.")
    if any(p.get("ticker") == pos["ticker"] for j, p in enumerate(liste) if j != i):
        raise Ungueltig(f"Ticker {pos['ticker']} gibt es schon.")
    if _gebucht(depot, pos["ticker"]):   # Stück, Einstand, Kaufdatum kommen aus dem Buch: bisherigen Rohstand behalten
        alt = liste[i] if i is not None else {}
        pos = {k: v for k, v in pos.items() if k not in ("stueck", "einstand_eur", "kaufdatum")}
        pos.update({k: alt[k] for k in ("stueck", "einstand_eur", "kaufdatum") if k in alt})
    if i is None:
        liste.append(pos)
    else:   # Felder, die das Formular nicht kennt (z. B. aus Skripten), bleiben; geleerte Kaufsteuer fällt weg
        liste[i] = {**{k: v for k, v in liste[i].items() if k != "kaufsteuer_pct"}, **pos}


def loesche_position(depot: dict, i: int) -> None:
    liste = depot.get("positionen") or []
    _index(liste, i, "Position")
    if _gebucht(depot, liste[i].get("ticker")):
        raise Ungueltig(f"{liste[i].get('ticker')} hat Transaktionen. Erst diese löschen.")
    del liste[i]


def setze_konto(depot: dict, k: dict) -> None:
    depot.update(k)
