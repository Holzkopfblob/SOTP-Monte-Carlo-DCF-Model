"""Schritte nach einer Bewertung in fester Reihenfolge (nach build_and_run.py --vault --ui --aufnahme und Dossier):

  1. Annahmen-Register   2. research_index (Historie/Termine/Analyseplan)   3. daten_check (nur FEHLER)
  4. depot_run κ 0,01 (Zeile des Titels + Cash, Lauf ins Journal)   5. App-Neustart + Health-Check (Depot-Überschreib-Fallstrick)

Aufruf (aus dem Repo, mit .venv):
  python scripts/nach_analyse.py <Bewertungs-JSON im Vault (Dateiname genügt)> --stand "nach Q3 2026" [--notiz "…"]
         [--kein-depot] [--kein-neustart]
Exit 1, wenn ein Schritt scheitert (die übrigen laufen trotzdem). App startet immer aus dem Haupt-Checkout
(SOTP_APP_REPO), nie aus einem Worktree.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
APP_REPO = Path(os.environ.get("SOTP_APP_REPO", r"C:\Users\westphal\Repos\Privat\SOTP-Monte-Carlo-DCF-Model"))
FIN = Path(r"C:\Users\westphal\Documents\Holzkopf\05_PRIVAT\Finanzen")
BEW = Path(os.environ.get("SOTP_BEWERTUNGEN", FIN / "SOTP-Monte-Carlo-DCF_Bewertungen"))
DEPOT = Path(os.environ.get("SOTP_DEPOT", FIN / "depot.json"))
ENV = {**os.environ, "PYTHONIOENCODING": "utf-8"}


def py(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-X", "utf8", *args], cwd=REPO, env=ENV, capture_output=True,
                          text=True, encoding="utf-8", errors="replace")


def restart_app() -> bool:
    ps = APP_REPO / "scripts" / "start_app.ps1"
    kill = ("Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match "
            "'start_app\\.ps1|streamlit run app\\.py' -and $_.ProcessId -ne $PID } | ForEach-Object { "
            "Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }")
    # Start-Process statt Popen(DETACHED_PROCESS): ohne Konsole scheitert start_app.ps1 still (Fenstertitel).
    # $PID ausnehmen: diese Kommandozeile enthält selbst „start_app.ps1“. DEVNULL statt capture: die App erbt sonst
    # die Pipe, und run() wartet ewig.
    start = f"Start-Process powershell -WindowStyle Hidden -ArgumentList '-NoProfile','-File','{ps}'"
    subprocess.run(["powershell", "-NoProfile", "-Command", f"{kill}; {start}"],
                   stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60)
    for _ in range(40):
        time.sleep(2)
        try:
            with urllib.request.urlopen("http://localhost:8501/_stcore/health", timeout=3) as r:
                if r.read().decode().strip() == "ok":
                    return True
        except OSError:
            pass
    return False


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("json")
    ap.add_argument("--stand", required=True)
    ap.add_argument("--notiz", default="")
    ap.add_argument("--kein-depot", action="store_true")
    ap.add_argument("--kein-neustart", action="store_true")
    a = ap.parse_args()
    js = Path(a.json) if Path(a.json).is_absolute() else BEW / a.json
    if not js.exists():
        print(f"Bewertung fehlt: {js}")
        return 1
    firma = json.loads(js.read_text(encoding="utf-8"))["metadata"]["company"]
    ok = {}

    r = py(str(BEW / "annahmen_register.py"), str(js), "--stand", a.stand, *(["--notiz", a.notiz] if a.notiz else []))
    ok["Register"] = r.returncode == 0
    print(f"1 Register: {(r.stdout.strip().splitlines() or [r.stderr.strip()])[-1]}")

    r = py("scripts/research_index.py")
    ok["research_index"] = r.returncode == 0
    print(f"2 research_index: {'ok' if ok['research_index'] else r.stderr.strip()[-300:]}")

    r = py("scripts/daten_check.py")
    ok["daten_check"] = r.returncode == 0
    lines = r.stdout.splitlines()
    fehler = lines[: next((i for i, z in enumerate(lines) if z.startswith("HINWEIS")), len(lines))]
    print("3 daten_check: " + ("0 Fehler" if ok["daten_check"] else "\n  " + "\n  ".join(z for z in fehler if z.strip())))

    if not a.kein_depot:
        r = py("scripts/depot_run.py", str(DEPOT), "--kappa", "0.01", "--detail", "0.01", "--journal")
        ok["depot_run"] = r.returncode == 0
        zeilen = [z for z in r.stdout.splitlines() if firma in z or z.lstrip().startswith("Cash (EUR)")]
        print("4 depot_run κ 0,01:\n  " + "\n  ".join(zeilen or [r.stderr.strip()[-300:]]))

    r = py("scripts/wachstum_check.py", str(js))
    ok["wachstum_check"] = r.returncode == 0
    print(r.stdout.strip() or r.stderr.strip()[-300:])

    if not a.kein_neustart:
        ok["App"] = restart_app()
        print(f"5 App-Neustart ({APP_REPO.name}): health {'ok' if ok['App'] else 'FEHLT'}")

    schlecht = [k for k, v in ok.items() if not v]
    print("FERTIG" if not schlecht else f"PROBLEME: {', '.join(schlecht)}")
    return 1 if schlecht else 0


if __name__ == "__main__":
    sys.exit(main())
