"""Research-Index: hält die Firmen-Dossiers aktuell und listet fällige Termine.

Ablage (Vault, $SOTP_RESEARCH): firmen.csv (Ticker = ID), fakten.csv (Ist-Zahlen je Quartal mit Quelle),
termine.csv (Nachverfolgung), kandidaten.csv (wer als Nächstes), Firmen/<TICKER>.md (These, Auslöser, Entscheidungslog). Dieses Skript schreibt in
jedem Dossier nur die Blöcke zwischen den Markern <!-- historie:start/end --> und <!-- termine:start/end -->
(aus annahmen_register.csv bzw. termine.csv); alles andere im Dossier gehört dem Menschen.
In Analyseplan.md schreibt es die Blöcke faellig, abdeckung und kandidaten.
Für gehaltene Titel ohne Dossier legt es ein Gerüst an.

Aufruf:  python scripts/research_index.py [--tage 21]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from application.holdings_service import ruhende, termin_zaehlt  # noqa: E402
from application.portfolio_service import journal_path, load_journal  # noqa: E402

FIN = Path(r"C:\Users\westphal\Documents\Holzkopf\05_PRIVAT\Finanzen")
RESEARCH = Path(os.environ.get("SOTP_RESEARCH", FIN / "SOTP-Research"))
REGISTER = Path(os.environ.get("SOTP_BEWERTUNGEN", FIN / "SOTP-Monte-Carlo-DCF_Bewertungen")) / "annahmen_register.csv"
DEPOT = Path(os.environ.get("SOTP_DEPOT", FIN / "depot.json"))
HOME = Path.home()
ALT_TAGE = 120          # Bewertung älter ⇒ Hinweis im Analyseplan (≈ ein Quartal + Puffer)

GERUEST = """# {firma} ({ticker})

Sektor {sektor} · Gruppe {gruppe} · Währung {waehrung} · Analyseordner `{analyseordner}`

## These
_Warum unterbewertet? Was muss eintreten, damit der Markt es sieht?_

## Auslöser
- Nachkaufen, wenn …
- Verkaufen, wenn … (These widerlegt, nicht Kurs gefallen)

## Bewertungshistorie
<!-- historie:start -->
<!-- historie:end -->

## Termine
<!-- termine:start -->
<!-- termine:end -->

## Entscheidungslog
| Datum | Entscheidung | Grund |
|---|---|---|

## Offene Punkte
"""


def _read(path: Path, delim: str) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter=delim))


def _num(x: str) -> float | None:
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def historie(register: list[dict], firma: str) -> str:
    """Eine Zeile je Bewertungsversion (Firma, Datum, Stand) mit Kurs, P5/P50/P95, Lücke und IRR-P50."""
    versions: dict[tuple, dict] = {}
    for r in register:
        if r["firma"] != firma:
            continue
        v = versions.setdefault((r["datum"], r["stand"]), {"kurs": r["kurs"], "p5": r["p5"], "p50": r["p50"],
                                                           "p95": r["p95"], "irr": None})
        if r.get("bereich") == "IRR":
            v["irr"] = _num(r.get("mode"))
    if not versions:
        return "_Noch keine Bewertung im Register._"
    lines = ["| Datum | Stand | Kurs | P5 / P50 / P95 | P50/Kurs | IRR P50 |", "|---|---|---|---|---|---|"]
    for (dt, stand), v in sorted(versions.items()):
        k, p50 = _num(v["kurs"]), _num(v["p50"])
        gap = f"{p50 / k - 1:+.0%}" if k and p50 else ""
        irr = f"{v['irr']:.1f} %" if v["irr"] is not None else ""
        lines.append(f"| {dt} | {stand} | {v['kurs']} | {_fmt(v['p5'])} / {_fmt(v['p50'])} / {_fmt(v['p95'])} | {gap} | {irr} |")
    return "\n".join(lines)


def _fmt(x: str) -> str:
    n = _num(x)
    return f"{n:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".") if n is not None else ""


def termine_block(termine: list[dict], ticker: str) -> str:
    rows = [t for t in termine if t["ticker"] == ticker and t["status"] != "erledigt"]
    if not rows:
        return "_Keine offenen Termine._"
    return "\n".join(f"- {t['datum']} · {t['ereignis']}: {t['aktion']} ({t['status']})" for t in sorted(rows, key=lambda t: t["datum"]))


def replace_block(text: str, name: str, body: str) -> str:
    pat = re.compile(rf"(<!-- {name}:start -->\n).*?(<!-- {name}:end -->)", re.S)
    return pat.sub(lambda m: m.group(1) + body + "\n" + m.group(2), text) if pat.search(text) else text


def analyseplan(firmen: list[dict], termine: list[dict], register: list[dict], kandidaten: list[dict],
                heute: date, ruhend: frozenset[str] | set[str] = frozenset()) -> dict[str, str]:
    """Blöcke für Analyseplan.md: fällige Analysen (bewertete Firmen nach nächstem offenen Termin), Abdeckung je
    Gruppe, offene Kandidaten nach Rang. Erledigt = Ticker steht in firmen.csv (nichts doppelt pflegen)."""
    letzte = {}
    for r in register:
        letzte[r["firma"]] = max(letzte.get(r["firma"], ""), r["datum"])
    offen = {}
    for t in sorted((t for t in termine if t["status"] != "erledigt" and termin_zaehlt(t["ereignis"], t["ticker"] in ruhend)),
                    key=lambda t: t["datum"]):
        offen.setdefault(t["ticker"], t)
    zeilen = []
    for f in firmen:
        t, lz = offen.get(f["ticker"]), letzte.get(f["firma"], "")
        hinweis = ["ruht (nur Jahresabschluss)"] if f["ticker"] in ruhend else []
        if not t and f["ticker"] not in ruhend:
            hinweis.append("⚠ kein Termin")
        elif t and date.fromisoformat(t["datum"]) < heute:
            hinweis.append("**überfällig**")
        if lz and (heute - date.fromisoformat(lz)).days > ALT_TAGE:
            hinweis.append(f"⚠ Bewertung > {ALT_TAGE} Tage")
        zeilen.append((t["datum"] if t else "9999", f"| {t['datum'] if t else '–'} | {f['ticker']} | {f['firma']} | "
                       f"{f['gruppe'] or '–'} | {(t['ereignis'] + ' (' + t['status'] + ')') if t else '–'} | {lz} | "
                       f"{' '.join(hinweis)} |"))
    faellig = "\n".join(["| Nächste Analyse | Ticker | Firma | Gruppe | Anlass | Letzte Bewertung | Hinweis |",
                         "|---|---|---|---|---|---|---|"] + [z for _, z in sorted(zeilen)])

    bewertet = {f["ticker"] for f in firmen}
    offen_k = sorted((k for k in kandidaten if k["ticker"] not in bewertet), key=lambda k: int(k["rang"]))
    gruppen: dict[str, list[int]] = {}
    for f in firmen:
        if f["gruppe"]:
            gruppen.setdefault(f["gruppe"], [0, 0])[0] += 1
    for k in offen_k:
        gruppen.setdefault(k["gruppe"], [0, 0])[1] += 1
    abdeckung = "\n".join(["| Gruppe | bewertet | offene Kandidaten |", "|---|---|---|"] + [
        f"| {g} | {b or '**0**'} | {o} |" for g, (b, o) in sorted(gruppen.items(), key=lambda x: (x[1][0], x[0]))])

    def ab(k):
        s = " ".join(x for x in (f"ab {k['ab']}" if k["ab"] else "", k["sperre"]) if x)
        return s or "–"
    kand = "\n".join([f"{len(kandidaten) - len(offen_k)} von {len(kandidaten)} erledigt, {len(offen_k)} offen.", "",
                      "| Rang | Ticker | Firma | Gruppe | Branche | Quelle | Sperre | Warum |",
                      "|---|---|---|---|---|---|---|---|"] + [
        f"| {k['rang']} | {k['ticker']} | {k['firma']} | {k['gruppe']} | {k['branche']} | {k['quelle']} | {ab(k)} | "
        f"{k['warum']} |" for k in offen_k])
    return {"faellig": faellig, "abdeckung": abdeckung, "kandidaten": kand}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tage", type=int, default=21)
    a = ap.parse_args()
    firmen = _read(RESEARCH / "firmen.csv", ";")
    termine = _read(RESEARCH / "termine.csv", ";")
    register = _read(REGISTER, ",")
    held = {p["ticker"] for p in json.loads(DEPOT.read_text(encoding="utf-8"))["positionen"]
            if float(p.get("stueck") or 0) > 0} if DEPOT.exists() else set()
    (RESEARCH / "Firmen").mkdir(parents=True, exist_ok=True)

    for f in firmen:
        path = RESEARCH / "Firmen" / f"{f['ticker']}.md"
        if not path.exists() and f["ticker"] not in held:
            continue
        text = path.read_text(encoding="utf-8") if path.exists() else GERUEST.format(**f)
        text = replace_block(text, "historie", historie(register, f["firma"]))
        text = replace_block(text, "termine", termine_block(termine, f["ticker"]))
        path.write_text(text, encoding="utf-8")
        if f.get("analyseordner") and not (HOME / f["analyseordner"]).exists():
            print(f"⚠ {f['ticker']}: Analyseordner fehlt: {f['analyseordner']}")

    ruhend = set()
    if DEPOT.exists():
        ruhend = ruhende(json.loads(DEPOT.read_text(encoding="utf-8")), load_journal(journal_path(DEPOT)))
    print(f"{len(ruhend)} Titel ruhen (nur Jahresabschluss)")
    plan = RESEARCH / "Analyseplan.md"
    if plan.exists():
        text = plan.read_text(encoding="utf-8")
        for name, body in analyseplan(firmen, termine, register, _read(RESEARCH / "kandidaten.csv", ";"),
                                      date.today(), ruhend).items():
            text = replace_block(text, name, body)
        plan.write_text(text, encoding="utf-8")

    known = {f["ticker"] for f in firmen}
    for t in held - known:
        print(f"⚠ {t}: im Depot gehalten, fehlt in firmen.csv")
    today, horizon = date.today(), date.today() + timedelta(days=a.tage)
    due = sorted((t for t in termine if t["status"] != "erledigt" and date.fromisoformat(t["datum"]) <= horizon
                  and termin_zaehlt(t["ereignis"], t["ticker"] in ruhend)),
                 key=lambda t: t["datum"])
    print(f"Termine bis {horizon} ({len(due)}):")
    for t in due:
        tag = "ÜBERFÄLLIG " if date.fromisoformat(t["datum"]) < today else ""
        print(f"  {tag}{t['datum']} {t['ticker']:8} {t['ereignis']}: {t['aktion']}")


if __name__ == "__main__":
    main()
