"""Monatlicher Labor-Lauf (Nutzerentscheid 18.11.2026): SEC-Daten auffrischen, abgeschlossene Jahrgänge bewerten,
k und σ_x neu kalibrieren, nach Plausibilitätsprüfung in <SOTP_DATA>/labor_parameter.json übernehmen.

Abgeschlossen ist Jahrgang t, wenn der Börsenwert zum 30.06.t+5 gemeldet ist: das 10-K dazu kommt bis ~März t+6
⇒ ab April des Jahres J gilt t ≤ J − 6. Unvollständige Jahrgänge würden noch nicht meldende Firmen als Abgänge zählen.
Neue Werte nur, wenn plausibel (application.labor.GRENZEN); sonst bleiben die alten. Verlauf: labor_parameter_historie.csv.

Aufruf:  python scripts/labor_monat.py [--ohne-auffrischen]
"""
from __future__ import annotations

import json
import subprocess
import sys
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from application.labor import (PARAMETER_DATEI, SEKTOR_FELDER, kalibriere, kalibriere_gamma, plausibel,  # noqa: E402
                             plausibel_sektor, sektor_zeilen)
from application.live_k import live_k_lauf  # noqa: E402
from infrastructure.sec_xbrl import build_lab_panel, build_panel, data_dir  # noqa: E402
from scripts.labor_auswertung import faelle_mit_ergebnis  # noqa: E402


def letzter_jahrgang(heute: date) -> int:
    return heute.year - 6 if heute.month >= 4 else heute.year - 7


def auffrischen(heute: date) -> None:
    """Frames der letzten zwei Jahre neu holen (neue/korrigierte 10-K), Panels neu bauen (ältere Jahre aus dem Cache)."""
    d = data_dir()
    for f in (d / "frames").glob("*.parquet"):
        if any(f"CY{y}" in f.name for y in (heute.year - 2, heute.year - 1, heute.year)):
            f.unlink()
    alt = {n: d / n for n in ("panel.parquet", "labor_panel.parquet")}
    for n, f in alt.items():                  # sichern statt löschen: bei Fehler zurückspielen (App braucht das Panel)
        if f.exists():
            f.replace(d / (n + ".vorher"))
    try:
        build_panel().to_parquet(d / "panel.parquet")
        build_lab_panel()
    except Exception:
        for n, f in alt.items():
            if (d / (n + ".vorher")).exists():
                (d / (n + ".vorher")).replace(f)
        raise


def prognosen_nachziehen() -> None:
    """Prognosen einfrieren (Netz unter nach_analyse.py) und gemeldete Ist-Werte als Vorschlag holen. Steht vorn und
    kippt den Laborlauf nie: Ein verpasster Stand vor einer Meldung ist nicht nachholbar."""
    for skript in ("prognosen_einfrieren.py", "realisierungen_sec.py"):
        r = subprocess.run([sys.executable, "-X", "utf8", str(ROOT / "scripts" / skript)], capture_output=True, text=True,
                           encoding="utf-8", errors="replace")
        print(f"{skript}: " + (r.stdout.strip() if r.returncode == 0 else f"FEHLER {r.stdout[-300:]} {r.stderr[-300:]}"), flush=True)


def main() -> None:
    heute = date.today()
    prognosen_nachziehen()
    t1 = letzter_jahrgang(heute)
    print(f"{heute}: abgeschlossene Jahrgänge 2014–{t1}", flush=True)
    if "--ohne-auffrischen" not in sys.argv:
        auffrischen(heute)
    subprocess.run([sys.executable, "-u", str(ROOT / "scripts" / "labor_run.py"), "--jahre", f"2014-{t1}"], check=True)
    p = kalibriere(faelle_mit_ergebnis(3), faelle_mit_ergebnis(5))
    p["stand"] = heute.isoformat()
    sek = {k: p.pop(k) for k in SEKTOR_FELDER if k in p}      # σ je Sektor: eigene Prüfung, eigene Historie
    fehler_sek = plausibel_sektor(sek)
    fehler = plausibel(p)
    f = data_dir() / PARAMETER_DATEI
    alt = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    if fehler_sek:
        print("σ je Sektor NICHT übernommen (Depot nutzt global):", "; ".join(fehler_sek), flush=True)
    if sek.get("sigma_idio_sektor"):
        hs = data_dir() / "labor_sigma_sektor_historie.csv"
        sektor_zeilen(sek, p["stand"], not fehler and not fehler_sek).to_csv(
            hs, mode="a", header=not hs.exists(), index=False, sep=";")
    if fehler:
        print("NICHT übernommen (alte Werte bleiben):", "; ".join(fehler), flush=True)
    else:
        f.write_text(json.dumps({**p, **({} if fehler_sek else sek)}, ensure_ascii=False, indent=1), encoding="utf-8")
        print("übernommen:", {k: p[k] for k in ("k_vorsprung", "sigma_idio_5j", "idio_exponent")},
              "vorher:", {k: alt.get(k) for k in ("k_vorsprung", "sigma_idio_5j", "idio_exponent")}, flush=True)
    h = data_dir() / "labor_parameter_historie.csv"
    zeile = pd.DataFrame([{**p, "jahrgaenge": f"{min(p['jahrgaenge'])}–{max(p['jahrgaenge'])}",
                           "uebernommen": not fehler, "fehler": "; ".join(fehler)}])
    zeile.to_csv(h, mode="a", header=not h.exists(), index=False, sep=";")
    # Live-k (Spec 2026-12-14): γ aus dem Labor, dann Posterior aus eigenen Bewertungen ⇒ live_k.json
    # γ-Test ist gesperrt (live_k.PROGNOSE_KANAL_FREIGEGEBEN); hier nur SE von k für den Prior.
    try:
        g = kalibriere_gamma(faelle_mit_ergebnis(5))
        lab = json.loads(f.read_text(encoding="utf-8"))
        r = live_k_lauf(heute, g, lab["sigma_idio_5j"], lab["idio_exponent"])
    except Exception as e:   # Live-k darf den Labor-Lauf nie kippen; alte live_k.json passt dann nicht mehr zum Prior
        print(f"Live-k FEHLER ({type(e).__name__}: {e}); Depot nutzt Labor-k, falls der Prior sich geändert hat",
              flush=True)
        return
    print(f"Live-k: k_post {r['k_post']:.3f} [{r['lo']:.3f}; {r['hi']:.3f}], angewandt {r['k_angewandt']:.3f}, "
          f"Prognose-Kanal {'aktiv' if r['prognose']['aktiv'] else 'aus'}, "
          f"n Rendite {r['rendite']['n']}, n Prognose {r['prognose']['n']}", flush=True)


if __name__ == "__main__":
    main()
