"""Wo die privaten Daten liegen (außerhalb des Repos, im Vault 05_PRIVAT/Finanzen). Einzige Stelle mit festen Pfaden.

Jede Angabe ist per Umgebungsvariable überschreibbar und wird bei jedem Aufruf neu gelesen (Tests setzen sie zur
Laufzeit). SOTP_FIN verschiebt alle Standardpfade auf einmal.
"""
from __future__ import annotations

import os
from pathlib import Path

_FIN = r"C:\Users\westphal\Documents\Holzkopf\05_PRIVAT\Finanzen"


def _env(name: str, default: Path) -> Path:
    return Path(os.environ.get(name) or default)


def fin() -> Path:
    """Finanzen-Ordner im Vault."""
    return _env("SOTP_FIN", Path(_FIN))


def data() -> Path:
    """Caches und Labor-Ergebnisse (SEC, erp.json, labor_parameter.json)."""
    return _env("SOTP_DATA", fin() / "sotp-daten")


def depot() -> Path:
    return _env("SOTP_DEPOT", fin() / "depot.json")


def research() -> Path:
    """SOTP-Research: firmen.csv, termine.csv, Dossiers."""
    return _env("SOTP_RESEARCH", fin() / "SOTP-Research")


def bewertungen() -> Path:
    """Kanonische Bewertungs-JSONs, Annahmen-Register, Realisierungen."""
    return _env("SOTP_BEWERTUNGEN", fin() / "SOTP-Monte-Carlo-DCF_Bewertungen")
