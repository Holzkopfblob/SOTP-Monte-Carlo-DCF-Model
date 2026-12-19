"""Einmalige Migration: Mindestkasse aus bridge_nd nach bridge_mk (Spec 2026-12-19-mindestkasse-brueckenfeld, 4.3).

bridge_mk = Fest (mittlerer Wert), alle Lageparameter von bridge_nd um denselben Wert gesenkt: der Wert bleibt gleich,
die Spanne bleibt in bridge_nd, der Hebel (irr.debt_like) zählt die Mindestkasse danach nicht mehr.

Aufruf:  python scripts/migration_mindestkasse.py             Trockenlauf (schreibt nichts)
         python scripts/migration_mindestkasse.py --schreiben nur nach Freigabe durch den Nutzer
"""
from __future__ import annotations

import copy
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from application.portfolio_service import find_valuations  # noqa: E402
from infrastructure import paths  # noqa: E402
from infrastructure.config_io import build_simulation_config  # noqa: E402
from infrastructure.monte_carlo_engine import MonteCarloEngine  # noqa: E402

# Firma → (Mindestkasse in Mio. Berichtswährung, Textstück aus quellen["bridge_nd"]). Von Hand aus den Quellentexten
# vom 19.12.2026: mittlerer Wert (X/Y/Z → Y, A–B → Wert im Modus von bridge_nd, ≈ X → X); nur die Mindestkasse,
# keine Restzahlungen, Hybride oder Rückbau.
TABELLE: dict[str, tuple[float, str]] = {
    "BHP Group Limited": (2_000.0, "Mindestkasse 2 Mrd. ≈"),
    "BP p.l.c.": (5_000.0, "Mindestkasse 5 Mrd. ≈"),
    "Bayerische Motoren Werke AG": (12_000.0, "Mindestliquidität 8–16 Mrd. (wie MBG), Modus 12 Mrd."),
    "Beiersdorf AG": (700.0, "Mindestkasse 700"),
    "Booking Holdings Inc.": (3_000.0, "Mindestliquidität 2/3/4 Mrd. (Kundengelder-Saison) ≈"),
    "Broadcom Inc.": (3_000.0, "Mindestkasse 3 Mrd. (Annahme)"),
    "Chevron Corporation": (4_000.0, "Mindestkasse 4 Mrd. ≈"),
    "Daimler Truck Holding AG": (4_100.0, "Mindestliquidität 6,5/9,8/13 % des IB-Umsatzes 42.154 (Modus ≈ 4,1 Mrd.)"),
    "Deutsche Lufthansa AG": (5_000.0, "Mindestkasse 3,5/5,0/6,5 Mrd. (Ziel-Liquidität 8–10 Mrd. inkl. RCF 2,6 [Q3])"),
    "Dr. Ing. h.c. F. Porsche AG": (3_000.0, "Mindestkasse 2–4,5 Mrd. (Modus ≈ 3 Mrd.)"),
    "Eli Lilly and Company": (2_000.0, "Mindestkasse 2 Mrd. ≈"),
    "Eni S.p.A.": (3_000.0, "Mindestkasse 3 Mrd. ≈"),
    "EssilorLuxottica SA": (1_000.0, "Mindestkasse 1 Mrd. ≈"),
    "ExxonMobil Holdings Corporation": (4_000.0, "Mindestkasse 4 Mrd. ≈"),
    "Infineon Technologies AG": (1_000.0, "Mindestkasse 1 Mrd. ≈"),
    "Kering SA": (600.0, "Mindestkasse 300/600/1.000"),
    "L'Oréal S.A.": (2_000.0, "Mindestkasse 2.000 (Annahme)"),
    "LVMH Moët Hennessy Louis Vuitton SE": (2_000.0, "Mindestkasse 2 Mrd. ≈"),
    "Linde plc": (1_000.0, "Mindestkasse 1 Mrd. ≈"),
    "Marvell Technology, Inc.": (1_000.0, "Mindestkasse 1 Mrd."),
    "McDonald's Corporation": (1_000.0, "Mindestkasse 1 Mrd. ≈"),
    "Medtronic plc": (1_000.0, "Mindestkasse 1 Mrd. ≈"),
    "Mercedes-Benz Group AG": (12_000.0, "Mindestliquidität 8–16 Mrd., Modus 12 Mrd."),
    "Repsol, S.A.": (2_000.0, "Mindestkasse 2 Mrd. ≈"),
    "Salesforce, Inc.": (3_000.0, "Mindestkasse 3 Mrd."),
    "Shell plc": (5_000.0, "Mindestkasse 5 Mrd. ≈"),
    "Stellantis N.V.": (14_000.0, "Mindestliquidität 9/14/19 Mrd. (MBG-Verhältnis; Stellantis-Ziel verfügbare "
                                  "Liquidität 25–30 % Umsatz inkl. 13,9 Mrd. Kreditlinien [Q2])"),
    "TRATON SE": (4_200.0, "Mindestliquidität 6,5/9,8/13 % des Operations-Umsatzes 43.289 = 2.800/4.200/5.600"),
    "Toyota Motor Corporation": (4_700_000.0, "Mindestliquidität 3,5/4,7/6,0 Bio. ¥ (≈ 10 % Auto-Umsatz wie "
                                               "GM/Ford-Zielkasse) ≈"),
    "Union Pacific Corporation": (1_000.0, "Mindestkasse 1 Mrd. ≈"),
    "Volkswagen AG": (20_000.0, "Mindestliquidität 13.300/20.000/26.500 (6,5/9,8/13 % Umsatz Core + Progressive)"),
    "thyssenkrupp AG": (2_300.0, "Mindestkasse 1,5/2,3/3,1 Mrd. (Vertragsverbindlichkeiten 3.927, davon überwiegend "
                                 "TKMS-Anzahlungen; 30.09. ist der Kassenhöchststand)"),
}

_LAGE = {"Fest (Deterministisch)": ("fixed",), "Normalverteilung": ("n_mu",),
         "Dreiecksverteilung": ("tri_lo", "tri_mo", "tri_hi"), "Gleichverteilung": ("uni_lo", "uni_hi"),
         "PERT-Verteilung": ("pert_lo", "pert_mo", "pert_hi")}
ZUSATZ = " | ohne Mindestkasse (→ bridge_mk, Migration 2026-12)"
_MK_TEXT = re.compile(r"[Mm]indest(kasse|liquidit)")


def migriere(cfg: dict, mk: float, text: str) -> dict:
    """Neue Config mit bridge_mk = Fest *mk* und bridge_nd − *mk*; *cfg* bleibt unverändert."""
    neu = copy.deepcopy(cfg)
    b = neu["ui_state"]["bridge"]
    if any(k.startswith("bridge_mk_") for k in b):
        raise ValueError("bridge_mk schon vorhanden (bereits migriert?)")
    typ = b.get("bridge_nd_dtype", "Fest (Deterministisch)")
    if typ not in _LAGE:
        raise ValueError(f"{typ}: nicht exakt verschiebbar (Lognormal), von Hand entscheiden")
    for k in _LAGE[typ]:
        b[f"bridge_nd_{k}"] = float(b[f"bridge_nd_{k}"]) - mk
    b["bridge_mk_dtype"], b["bridge_mk_fixed"] = "Fest (Deterministisch)", float(mk)
    b["setup_ext_bridge"] = True
    neu["ui_state"]["setup"]["setup_ext_bridge"] = True
    q = neu.setdefault("quellen", {})
    q["bridge_mk"] = f"{text} (aus bridge_nd, Migration 2026-12)"
    q["bridge_nd"] = str(q.get("bridge_nd", "")) + ZUSATZ
    return neu


def _preise(cfg: dict) -> np.ndarray:
    return MonteCarloEngine(build_simulation_config(cfg)).run().price_per_share


def pruefe_gleich(alt: dict, neu: dict) -> bool:
    """Wert je Aktie gleich bis auf Rundung der Gleitkommazahlen (relativ 1e-9, Ruling statt bitgleich)."""
    a, n = _preise(alt), _preise(neu)
    return bool(np.allclose(a, n, rtol=1e-9, atol=1e-9))


def main() -> None:
    schreiben = "--schreiben" in sys.argv
    vals = find_valuations(paths.bewertungen())
    ok, abbruch = [], []
    for firma, (mk, text) in TABELLE.items():
        if firma not in vals:
            abbruch.append(f"{firma}: keine Bewertung im Archiv")
            continue
        f = Path(vals[firma][-1])
        alt = json.loads(f.read_text(encoding="utf-8"))
        try:
            neu = migriere(alt, mk, text)
        except ValueError as e:
            abbruch.append(f"{firma}: {e}")
            continue
        if not pruefe_gleich(alt, neu):
            abbruch.append(f"{firma}: Wert nicht gleich, nicht geschrieben")
            continue
        b0, b1 = alt["ui_state"]["bridge"], neu["ui_state"]["bridge"]
        lage = _LAGE[b0.get("bridge_nd_dtype", "Fest (Deterministisch)")]
        print(f"{firma[:34]:34s} nd {'/'.join(f'{b0[f"bridge_nd_{k}"]:,.0f}' for k in lage)} → "
              f"{'/'.join(f'{b1[f"bridge_nd_{k}"]:,.0f}' for k in lage)}  mk {mk:,.0f}  gleich")
        ok.append((f, neu))
    for firma, fs in vals.items():          # Mindestkasse im Text, aber nicht in der Tabelle
        if firma not in TABELLE:
            q = json.loads(Path(fs[-1]).read_text(encoding="utf-8")).get("quellen") or {}
            if _MK_TEXT.search(str(q.get("bridge_nd", ""))):
                abbruch.append(f"{firma}: Mindestkasse im Text, fehlt in TABELLE")
    print(f"\n{len(ok)} gleich, {len(abbruch)} Abbrüche" + ("" if schreiben else " (Trockenlauf, nichts geschrieben)"))
    for a in abbruch:
        print("  ABBRUCH", a)
    if schreiben:
        for f, neu in ok:
            f.write_text(json.dumps(neu, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"{len(ok)} Dateien geschrieben")


if __name__ == "__main__":
    main()
