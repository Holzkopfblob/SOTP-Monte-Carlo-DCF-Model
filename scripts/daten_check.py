"""Datenprüfung SOTP-Research: Depot, Bewertungsarchiv, firmen/termine/fakten/kandidaten.csv, Annahmen-Register.

Prüft die Quellen gegeneinander (nicht die Bewertungen selbst). Ausgabe: FEHLER (falsch, beheben) und HINWEIS
(unvollständig, bei Gelegenheit). Exit-Code 1, wenn es Fehler gibt.

Aufruf (aus dem Repo):  .venv/Scripts/python.exe scripts/daten_check.py [depot.json]
"""
from __future__ import annotations

import csv
import json
import re
import sys
from collections import Counter
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from application.portfolio_service import STALE_DAYS, SUPPORTED_CCY, find_valuations  # noqa: E402
from domain.base_rates import GRUPPEN, SEKTOREN  # noqa: E402
from domain.beta import DAMODARAN_CSV  # noqa: E402
from infrastructure import paths  # noqa: E402
from infrastructure.market_data import DE_LISTING  # noqa: E402

FIN = paths.fin()
DOCS = Path.home() / "Documents"          # Analyse-Ordner <TICKER>-SOTP-JJJJ-MM
SEKTOR_OK = {n for *_, n in SEKTOREN} | {"Sonstige"}
KAUFSTEUER = {".PA": 0.4, ".MI": 0.1, ".MC": 0.2}      # FR/IT/ES (Regel 19.11.)
TERMIN_STATUS = {"offen", "geschätzt", "fest", "erledigt"}
PRUEF_STATUS = {"primär geprüft", "sekundär", "ungeprüft", "Annahme"}


def read_csv(name: str) -> list[dict]:
    with open(FIN / "SOTP-Research" / name, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter=";"))


def mindestkasse_hinweis(t: str, cfg: dict) -> str | None:
    """Mindestkasse gehört in bridge_mk (zählt nicht in den Hebel), nicht in bridge_nd."""
    text = str((cfg.get("quellen") or {}).get("bridge_nd", ""))
    if not re.search(r"[Mm]indest(kasse|liquidit)", text):
        return None
    b = (cfg.get("ui_state") or {}).get("bridge") or {}
    if any(isinstance(v, (int, float)) and v for k, v in b.items() if k.startswith("bridge_mk_")):
        return None
    return f"Bewertung {t}: Mindestkasse in bridge_nd ohne bridge_mk (zählt sonst als Fremdkapital im Hebel)"


def branchen_fehler(kandidaten: list[dict]) -> list[str]:
    """Branche muss wörtlich in der Damodaran-Tabelle stehen, sonst findet die Analyse kein Beta."""
    with open(DAMODARAN_CSV, encoding="utf-8-sig", newline="") as f:
        ok = {r["branche"] for r in csv.DictReader(f)}
    return [f"kandidaten.csv {r['ticker']}: Branche „{r['branche']}“ nicht in {DAMODARAN_CSV.name}"
            for r in kandidaten if r["branche"] not in ok]


def gruppen_fehler(quelle: str, zeilen: list[dict]) -> list[str]:
    """Schreibvarianten teilen eine Gruppe und hebeln die Gruppengrenze aus. Leer meldet check() beim Depot selbst."""
    return [f"{quelle} {r['ticker']}: Gruppe „{r['gruppe']}“ unbekannt (Liste: GRUPPEN in domain/base_rates.py)"
            for r in zeilen if r.get("gruppe") and r["gruppe"] not in GRUPPEN]


def check(depot_path: Path, today: date | None = None) -> tuple[list[str], list[str]]:
    today = today or date.today()
    fehler, hinweis = [], []
    depot = json.loads(depot_path.read_text(encoding="utf-8"))
    pos = depot["positionen"]
    folder = Path(depot["bewertungen_ordner"])
    vals = find_valuations(folder)
    firmen = read_csv("firmen.csv")
    termine = read_csv("termine.csv")
    fakten = read_csv("fakten.csv")
    kandidaten = read_csv("kandidaten.csv")
    fm = {r["ticker"]: r for r in firmen}

    # ── Depot ──
    for t, n in Counter(p["ticker"] for p in pos).items():
        if n > 1:
            fehler.append(f"Depot: Ticker {t} {n}× vorhanden")
    meta = {}
    for p in pos:
        t, firma = p["ticker"], p["firma"]
        if p.get("datei"):
            f = folder / p["datei"]
            if not f.is_file():
                fehler.append(f"Depot {t}: fest verlinkte Datei fehlt ({p['datei']})")
                continue
        elif firma not in vals:
            fehler.append(f"Depot {t}: keine Bewertung mit metadata.company = „{firma}“ im Archiv")
            continue
        else:
            f = Path(vals[firma][-1])
        cfg = json.loads(f.read_text(encoding="utf-8"))
        m = cfg.get("metadata") or {}
        if (mk := mindestkasse_hinweis(t, cfg)):
            hinweis.append(mk)
        meta[t] = m
        ccy = m.get("report_currency", "")
        if ccy not in SUPPORTED_CCY:
            fehler.append(f"Depot {t}: Bewertungswährung {ccy or '–'} nicht unterstützt")
        if not p.get("gruppe"):
            fehler.append(f"Depot {t}: Gruppe fehlt (Gruppengrenze greift nicht)")
        if p.get("sektor") and p["sektor"] not in SEKTOR_OK:
            fehler.append(f"Depot {t}: Sektor „{p['sektor']}“ unbekannt (erlaubt: {', '.join(sorted(SEKTOR_OK))})")
        for suf, satz in KAUFSTEUER.items():
            if t.endswith(suf) and p.get("kaufsteuer_pct") is None:
                hinweis.append(f"Depot {t}: kaufsteuer_pct fehlt (erwartet {satz} %)")
        if ccy == "USD" and "." not in t and t not in DE_LISTING:
            hinweis.append(f"Depot {t}: kein deutscher Ticker in DE_LISTING (Kurs bei geschlossener US-Börse veraltet)")
        if (p.get("stueck") or 0) > 0 and p.get("einstand_eur") is None:
            hinweis.append(f"Depot {t}: Bestand ohne Einstandskurs")
        try:
            stand = m.get("bilanzstichtag") or m.get("stichtag", "")   # Datenstand, nicht Rechendatum
            alter = (today - date.fromisoformat(stand)).days
            if alter > STALE_DAYS:
                hinweis.append(f"Depot {t}: Datenstand der Bewertung {alter} Tage alt ({stand})")
        except ValueError:
            fehler.append(f"Depot {t}: Stichtag fehlt/ungültig in {f.name}")

    # ── firmen.csv ──
    for t, n in Counter(r["ticker"] for r in firmen).items():
        if n > 1:
            fehler.append(f"firmen.csv: Ticker {t} {n}×")
    for p in pos:
        t = p["ticker"]
        r = fm.get(t)
        if r is None:
            hinweis.append(f"firmen.csv: Depot-Titel {t} fehlt")
            continue
        if r["firma"] != p["firma"]:
            fehler.append(f"firmen.csv {t}: Firma „{r['firma']}“ ≠ Depot „{p['firma']}“")
        if t in meta and r["waehrung"] != meta[t].get("report_currency"):
            fehler.append(f"firmen.csv {t}: Währung {r['waehrung']} ≠ Bewertung {meta[t].get('report_currency')}")
        if r["gruppe"] != p.get("gruppe"):
            fehler.append(f"firmen.csv {t}: Gruppe „{r['gruppe']}“ ≠ Depot „{p.get('gruppe')}“")
        if r["analyseordner"] and not (DOCS / r["analyseordner"].removeprefix("Documents/")).is_dir():
            fehler.append(f"firmen.csv {t}: Analyseordner fehlt ({r['analyseordner']})")
    for t in fm:
        if not (FIN / "SOTP-Research" / "Firmen" / f"{t}.md").is_file():
            fehler.append(f"Dossier fehlt: Firmen/{t}.md")
    depot_t = {p["ticker"] for p in pos}
    for t in fm:
        if t not in depot_t:
            hinweis.append(f"firmen.csv: {t} nicht im Depot (Beobachtung fehlt?)")
    leer = {k: [t for t, r in fm.items() if not r[k]] for k in ("isin", "ir_url")}
    leer["sec_cik"] = [t for t, r in fm.items() if not r["sec_cik"] and r["waehrung"] == "USD"]
    for k, ts in leer.items():
        if ts:
            hinweis.append(f"firmen.csv: {k} leer bei {len(ts)}: {', '.join(sorted(ts))}")

    # ── termine.csv ──
    offen = Counter()
    for r in termine:
        t = r["ticker"]
        if t not in fm:
            fehler.append(f"termine.csv: unbekannter Ticker {t} ({r['ereignis']})")
        if r["status"] not in TERMIN_STATUS:
            fehler.append(f"termine.csv {t}: Status „{r['status']}“ ungültig (Zeile kaputt?)")
            continue
        if r["status"] != "erledigt":
            offen[t] += 1
            try:
                if date.fromisoformat(r["datum"]) < today:
                    hinweis.append(f"termine.csv {t}: überfällig seit {r['datum']} – {r['ereignis']}")
            except ValueError:
                fehler.append(f"termine.csv {t}: Datum „{r['datum']}“ ungültig")
    for t in fm:
        if not offen[t]:
            fehler.append(f"termine.csv: {t} ohne offenen Termin (Regel: jede bewertete Firma braucht einen)")

    # ── fakten.csv ──
    for r in fakten:
        t = r["ticker"]
        if t not in fm:
            fehler.append(f"fakten.csv: unbekannter Ticker {t}")
        try:
            float(r["wert"])
        except ValueError:
            fehler.append(f"fakten.csv {t}: Wert „{r['wert']}“ keine Zahl ({r['feld']})")
        if r["pruefstatus"] not in PRUEF_STATUS:
            fehler.append(f"fakten.csv {t}: Prüfstatus „{r['pruefstatus']}“ ungültig")
    dup = Counter((r["ticker"], r["periode"], r["segment"], r["feld"]) for r in fakten)
    for k, n in dup.items():
        if n > 1:
            hinweis.append(f"fakten.csv: {n}× {k}")

    # ── kandidaten.csv ──
    for k, n in Counter(r["rang"] for r in kandidaten).items():
        if n > 1:
            fehler.append(f"kandidaten.csv: Rang {k} {n}×")
    fehler += branchen_fehler(kandidaten)

    # ── Gruppennamen ──
    for quelle, zeilen in (("Depot", pos), ("firmen.csv", firmen), ("kandidaten.csv", kandidaten)):
        fehler += gruppen_fehler(quelle, zeilen)

    # ── Annahmen-Register: jede aktuelle Bewertung eingetragen ──
    with open(folder / "annahmen_register.csv", encoding="utf-8-sig", newline="") as f:
        reg = {r["datei"] for r in csv.DictReader(f)}
    for p in pos:
        f = folder / p["datei"] if p.get("datei") else (Path(vals[p["firma"]][-1]) if p["firma"] in vals else None)
        if f is not None and f.name not in reg:
            hinweis.append(f"Register: {f.name} nicht eingetragen ({p['ticker']})")

    # ── Entscheidungsjournal (neben depot.json): Titel, die nicht mehr im Depot stehen, fallen aus der Auswertung ──
    journal = depot_path.parent / "depot_journal.csv"
    if journal.exists():
        with open(journal, encoding="utf-8", newline="") as f:
            weg = sorted({r["ticker"] for r in csv.DictReader(f, delimiter=";")} - depot_t)
        if weg:
            hinweis.append("Journal: Ticker nicht mehr im Depot (fehlen in der Auswertung): " + ", ".join(weg))
    return fehler, hinweis


if __name__ == "__main__":
    fehler, hinweis = check(Path(sys.argv[1]) if len(sys.argv) > 1 else paths.depot())
    for titel, xs in (("FEHLER", fehler), ("HINWEIS", hinweis)):
        print(f"\n{titel} ({len(xs)})")
        for x in xs:
            print("  " + x)
    sys.exit(1 if fehler else 0)
