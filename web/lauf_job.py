"""Orders-Lauf im Hintergrund: ein Lauf je Prozess, Status zum Abfragen per HTMX.

ponytail: Ergebnis nur im Speicher, nach Neustart weg (das Journal hat den Lauf trotzdem); persistieren, wenn es stört.
"""
from __future__ import annotations

import threading
from datetime import datetime
from pathlib import Path

from application.lauf import rechne
from application.portfolio_service import kurs_trigger

_sperre = threading.Lock()
_z: dict = {"laeuft": False, "schritt": "", "fehler": None, "ergebnis": None, "ende": None}


def zustand() -> dict:
    return dict(_z)


def _arbeit(depot_path) -> None:
    try:
        erg = rechne(depot_path, schritt=lambda s: _z.__setitem__("schritt", s))
        _z.update(ergebnis=erg, schritt="Orders stehen · Kursalarme werden berechnet (einige Minuten)")
        # Phase 2: kurs_trigger dauert bei ~140 Titeln Minuten ⇒ einmal hier, nie beim Seitenaufruf
        try:
            a = kurs_trigger(erg["positions"], erg["valuations"], erg["res"].table, erg["p"])
            erg["alarme"] = a.to_dict("records") if not a.empty else []
        except Exception as e:   # Alarme sind Zusatz; ein Fehler darf die Orders nicht verdecken
            erg["alarme"], erg["alarme_fehler"] = [], f"{type(e).__name__}: {e}"
    except Exception as e:  # jeder Fehler landet als Satz auf der Seite, die Sperre wird immer frei
        _z["fehler"] = f"{type(e).__name__}: {e}" if not isinstance(e, ValueError) else str(e)
    finally:
        _z.update(laeuft=False, ende=datetime.now())
        _sperre.release()


def starte(depot_path: str | Path) -> bool:
    """False, wenn schon ein Lauf läuft."""
    if not _sperre.acquire(blocking=False):
        return False
    _z.update(laeuft=True, schritt="0 · Start", fehler=None, ergebnis=None)   # alte Orders nie unter neuem Fehler
    threading.Thread(target=_arbeit, args=(depot_path,), daemon=True).start()
    return True
