"""KI-Investitionskette: passen die Lieferanten-Umsätze zu den Investitionen der Kunden? Nur lesend.

Aufruf (aus dem Repo, mit .venv):  python scripts/ki_kette.py <depot.json> [--bericht <datei.md>]
                                   python scripts/ki_kette.py --selbsttest
Pfade deterministisch aus den repräsentativen Werten der jüngsten Bewertung (gleiche Abkling-Logik wie die Engine).
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402

from application.portfolio_service import find_valuations, load_depot  # noqa: E402
from domain.checks import _rep, _year1_params  # noqa: E402
from domain.valuation import compute_fcff_vectors  # noqa: E402
from infrastructure.config_io import build_simulation_config  # noqa: E402

JAHRE = 5
GELDGEBER = {"MSFT": 789019, "AMZN": 1018724, "GOOGL": 1652044, "META": 1326801}   # Ticker → SEC CIK
# Käufer ohne Bewertung: nur Ist-Capex, Pfad = Annahme (konstant bzw. bis J5 verdoppelt)
OHNE_BEWERTUNG = {"ORCL": 1341439, "CRWV": 1769628}
# Zeile → [(Ticker, Segmentnamen-Anfang)]; "" = alle Segmente
CHIPS = [("NVDA", "Data Center · Hyperscale"), ("AVGO", "Semiconductor"), ("MRVL", "Data Center")]
UEBRIGE = {
    "NVIDIA Rechenzentrum außerhalb Hyperscaler": [("NVDA", "Data Center · ACIE")],
    "KI-Anbieter: Anthropic": [("ANT", "")],
    "KI-Anbieter: xAI (in SpaceX)": [("SPCX", "Super Intelligence")],
    "Ausrüstung: ASML": [("ASML.AS", "")],
    "Strom: GE Vernova (ohne Wind)": [("GEV", "Power"), ("GEV", "Electrification")],
    "Strom: Siemens Energy (Gas, Netz)": [("ENR.DE", "Gas Services"), ("ENR.DE", "Grid")],
    "Strom: Eaton Electrical": [("ETN", "Electrical")],
    "Strom: Infineon Power Systems": [("IFX.DE", "Power Systems")],
    "Handel: Arrow": [("ARW", "")],
}


def ltm_aus_fakten(rows: list[dict]) -> float:
    """Letzte 12 Monate aus XBRL-Zeiträumen: direkt berichtet, sonst GJ + laufendes YTD − Vorjahres-YTD."""
    w = {(date.fromisoformat(r["start"]), date.fromisoformat(r["end"])): r["val"] for r in rows}
    tage = lambda k: (k[1] - k[0]).days  # noqa: E731
    ende = max(e for _, e in w)
    direkt = [k for k in w if k[1] == ende and 350 <= tage(k) <= 380]
    if direkt:
        return w[direkt[0]]
    gj = max((k for k in w if 350 <= tage(k) <= 380), key=lambda k: k[1])
    ytd = next(k for k in w if k[1] == ende and k[0] == gj[1] + timedelta(days=1))
    alt = next(k for k in w if k[0] == gj[0] and abs(tage(k) - tage(ytd)) <= 7)
    return w[gj] + w[ytd] - w[alt]


def capex_ist(cik: int) -> tuple[float, str]:
    req = urllib.request.Request(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json",
                                 headers={"User-Agent": "SOTP-Research-Tool contact@sotp-research.invalid"})
    fakten = json.load(urllib.request.urlopen(req, timeout=60))["facts"]["us-gaap"]
    reihen = [[r for r in fakten[t]["units"]["USD"] if r["form"] in ("10-Q", "10-K")]
              for t in ("PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets") if t in fakten]
    rows = max(reihen, key=lambda rs: max(r["end"] for r in rs))     # der Tag, den die Firma aktuell benutzt
    return ltm_aus_fakten(rows) / 1000 / 1000, max(r["end"] for r in rows)


def pfade(datei: Path) -> list[tuple[str, float, np.ndarray, np.ndarray]]:
    """Je Segment: (Name, LTM-Umsatz, Umsatz Jahr 1–5, Capex Jahr 1–5) in Bewertungswährung, Mio."""
    out = []
    for s in build_simulation_config(json.loads(datei.read_text(encoding="utf-8"))).segments:
        p = _year1_params(s)
        _, _, umsatz = compute_fcff_vectors(
            s.base_revenue, s.forecast_years, np.array([_rep(s.revenue_growth)]), p["em"], p["da"], p["tx"], p["cpr"],
            p["dcx"], growth_mode=s.revenue_growth_mode, terminal_growth=np.array([_rep(s.terminal_growth_rate)]),
            fade_speed=s.fade_speed)
        u = umsatz[0, :JAHRE]
        # Brutto-Capex = D&A + Wachstumskapital c·ΔUmsatz + Dauer-Capex d (alles in Mio.)
        je_jahr = lambda a: (lambda v: v[:JAHRE] if v.size >= JAHRE else np.full(JAHRE, v[0]))(np.atleast_2d(a)[0])  # noqa: E731
        vor = np.concatenate([[s.base_revenue], u[:-1]])
        out.append((s.name, s.base_revenue, u, u * (je_jahr(p["da"]) + je_jahr(p["dcx"])) + je_jahr(p["cpr"]) * (u - vor)))
    return out


def selbsttest() -> None:
    r = lambda s, e, v: {"start": s, "end": e, "val": v}  # noqa: E731
    rows = [r("2025-01-01", "2025-12-31", 100), r("2025-01-01", "2025-09-30", 70), r("2026-01-01", "2026-09-30", 90)]
    assert ltm_aus_fakten(rows) == 120
    assert ltm_aus_fakten(rows + [r("2025-10-01", "2026-09-30", 121)]) == 121
    print("Selbsttest ok")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("depot", nargs="?")
    ap.add_argument("--bericht")
    ap.add_argument("--selbsttest", action="store_true")
    a = ap.parse_args()
    if a.selbsttest:
        return selbsttest()

    depot = load_depot(a.depot)
    vals = find_valuations(depot["bewertungen_ordner"])
    ordner = Path(depot["bewertungen_ordner"])
    datei = {p["ticker"]: ordner / p["datei"] if p.get("datei") else Path(vals[p["firma"]][-1])
             for p in depot["positionen"]}
    cache: dict[str, list] = {}

    def summe(auswahl):
        ltm, u, cx = 0.0, np.zeros(JAHRE), np.zeros(JAHRE)
        for ticker, anfang in auswahl:
            segs = cache.setdefault(ticker, pfade(datei[ticker]))
            treffer = [s for s in segs if s[0].startswith(anfang)]
            assert treffer, f"{ticker}: kein Segment beginnt mit '{anfang}' ({[s[0] for s in segs]})"
            for _, basis, umsatz, capex in treffer:
                ltm, u, cx = ltm + basis, u + umsatz, cx + capex
        return ltm, u, cx

    ist = {t: capex_ist(c) for t, c in GELDGEBER.items()}
    capex_ltm = sum(v for v, _ in ist.values())
    je_firma = {t: summe([(t, "")])[2] for t in GELDGEBER}
    capex = sum(je_firma.values())
    chip_ltm, chip, _ = summe(CHIPS)

    mrd = lambda x: f"{x / 1000:,.0f}".replace(",", ".")  # noqa: E731
    mal = lambda x: f"{x:.2f}×".replace(".", ",")  # noqa: E731
    kopf = "| | Ist LTM | " + " | ".join(f"J{i}" for i in range(1, JAHRE + 1)) + " |"
    strich = "|---" * (JAHRE + 2) + "|"
    zeile = lambda n, l, v: f"| {n} | {l} | " + " | ".join(v) + " |"  # noqa: E731
    z = [f"# KI-Investitionskette, Stand {date.today():%d.%m.%Y}", "",
         "Deterministisch aus den jüngsten Bewertungen. Mrd. USD, Jahr 1 = die zwölf Monate nach dem Bilanzstichtag.", "",
         "## Kunden gegen Chiplieferanten", "", kopf, strich]
    for t, (v, bis) in ist.items():
        z.append(zeile(f"Capex {t} (Ist bis {bis})", mrd(v), [mrd(x) for x in je_firma[t]]))
    z.append(zeile("**Capex Geldgeber**", f"**{mrd(capex_ltm)}**", [f"**{mrd(x)}**" for x in capex]))
    z.append(zeile("**Chipumsatz** (NVDA Hyperscale, AVGO Halbleiter, MRVL DC)", f"**{mrd(chip_ltm)}**",
                   [f"**{mrd(x)}**" for x in chip]))
    quote_ltm = chip_ltm / capex_ltm
    quote = chip / capex
    z.append(zeile("**Chipumsatz je Capex-Dollar**", f"**{quote_ltm:.0%}**", [f"**{q:.0%}**" for q in quote]))
    # Weiter Käuferkreis. NVIDIAs ACIE enthält die Neoclouds, deshalb Käufer und Chips gemeinsam erweitern.
    extra = {t: capex_ist(c)[0] for t, c in OHNE_BEWERTUNG.items()}
    neu = summe([("SPCX", "Super Intelligence")])[2] + summe([("ANT", "")])[2]
    acie_ltm, acie, _ = summe([("NVDA", "Data Center · ACIE")])
    doppelt = 2.0 ** (np.arange(1, JAHRE + 1) / JAHRE)
    z += ["", "## Erweiterter Käuferkreis: Chipumsatz je Capex-Dollar", "",
          f"Ist-Capex LTM: Oracle {mrd(extra['ORCL'])}, CoreWeave {mrd(extra['CRWV'])}. xAI und Anthropic aus den Bewertungen "
          "(ohne Ist-Wert). Oracle/CoreWeave ohne Bewertung: Pfad angenommen.", "", kopf, strich]
    for name, f in (("konstant", np.ones(JAHRE)), ("verdoppelt bis J5", doppelt)):
        eng = capex + extra["ORCL"] * f
        weit = eng + extra["CRWV"] * f + neu
        z.append(zeile(f"A: Hyperscale-Chips; vier + Oracle ({name})", f"{chip_ltm / (capex_ltm + extra['ORCL']):.0%}",
                       [f"{q:.0%}" for q in chip / eng]))
        z.append(zeile(f"B: + NVIDIA ACIE; + CoreWeave, xAI, Anthropic ({name})", "–",
                       [f"{q:.0%}" for q in (chip + acie) / weit]))
    z += ["", "## Übrige Kette: Vielfaches des heutigen Umsatzes", "",
          "| | Basis (Mio., Bewertungswährung) | " + " | ".join(f"J{i}" for i in range(1, JAHRE + 1)) + " |", strich]
    z.append(zeile("Capex Geldgeber (Modell)", mrd(capex_ltm) + " Mrd. Ist", [mal(x / capex_ltm) for x in capex]))
    for name, auswahl in UEBRIGE.items():
        ltm, u, _ = summe(auswahl)
        z.append(zeile(name, f"{ltm:,.0f}".replace(",", "."), [mal(x / ltm) for x in u]))
    z += ["", "## Verwendete Bewertungen", ""] + [f"- {t}: {datei[t].name}" for t in sorted(cache)]
    z += ["", "## Grenzen", "",
          "- Broadcom-Halbleiter enthält Nicht-KI-Geschäft; NVIDIAs „Hyperscale“ ist nicht auf die vier Konzerne begrenzt.",
          "- Es fehlen u. a. weitere Neoclouds, Staaten, China, Unternehmen, Speicher und Serverbauer.",
          "- Capex ist der gesamte Konzern (bei Amazon auch Logistik). Geschäftsjahre sind nicht kalendergleich.",
          "- Punktschätzung ohne Streuung.",
          "- Bewertungspfade wie in depot_run (seit 19.12.2026 ohne Verschiebung Richtung Basisrate)."]
    text = "\n".join(z) + "\n"
    print(text)
    if a.bericht:
        Path(a.bericht).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
