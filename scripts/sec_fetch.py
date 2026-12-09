"""SEC-Quellen für eine Analyse holen: Einreichungen listen, Dokumente laden (mit Wiederholung), in Text umwandeln.

Aufruf (aus dem Repo, Netz nötig):
  python scripts/sec_fetch.py <CIK> <zielordner>                       # listet 10-Q/10-K/8-K (+ sub.json)
  python scripts/sec_fetch.py <CIK> <zielordner> --formen 6-K,20-F     # andere Formen (Auslandsemittenten)
  python scripts/sec_fetch.py <CIK> <zielordner> --hole ACC=name [ACC:datei=name ...]
    ACC=name        10-Q/10-K/20-F: Hauptdokument; 8-K/6-K: Exhibit 99.1 (aus index.json)
    ACC:haupt=name  immer das Hauptdokument;  ACC:<datei>=name  genau diese Datei
  Gespeichert als <zielordner>/<name>.htm + .txt (scripts/html_text.py).
DNS wackelt im GAB-Netz ⇒ bis zu 20 Versuche à 5 s je Abruf.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

UA = {"User-Agent": "SOTP-Research-Tool contact@sotp-research.invalid"}
HTML_TEXT = Path(__file__).with_name("html_text.py")


def get(url: str, versuche: int = 20, pause: float = 5.0) -> bytes:
    for i in range(versuche):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                time.sleep(0.2)                      # SEC: max. 10 Abrufe/s
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503) or i == versuche - 1:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if i == versuche - 1:
                raise
        time.sleep(pause)
    raise RuntimeError("unreachable")


def ex99(names: list[str]) -> str | None:
    """Exhibit 99.1 aus den Dateinamen einer Einreichung (SEC-Muster: ex99-1, ex991, dex991, ex99x1)."""
    htm = [n for n in names if n.lower().endswith((".htm", ".html")) and "index" not in n.lower()]
    for key in ("ex99-1", "ex99x1", "ex991", "ex99_1", "ex99.1", "ex99"):
        hit = [n for n in htm if key in n.lower().replace("exhibit", "ex").replace("dex", "ex")]
        if hit:
            return sorted(hit, key=len)[0]
    return None


def filings(cik: str, ordner: Path) -> dict:
    raw = get(f"https://data.sec.gov/submissions/CIK{int(cik):010d}.json")
    (ordner / "sub.json").write_bytes(raw)
    r = json.loads(raw)["filings"]["recent"]
    return {r["accessionNumber"][i]: {k: r[k][i] for k in ("form", "filingDate", "primaryDocument", "items")}
            for i in range(len(r["form"]))}


def hole(cik: str, ordner: Path, acc: str, datei: str | None, name: str, meta: dict) -> Path:
    base = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc.replace('-', '')}"
    form = meta.get(acc, {}).get("form", "")
    if datei in (None, "") and form.startswith(("8-K", "6-K")):
        names = [x["name"] for x in json.loads(get(f"{base}/index.json"))["directory"]["item"]]
        datei = ex99(names)
        if not datei:
            raise SystemExit(f"{acc}: kein Exhibit 99 gefunden ({', '.join(names)}) ⇒ ACC:<datei>=name angeben")
    if datei in (None, "", "haupt"):
        datei = meta[acc]["primaryDocument"]
    ziel = ordner / f"{name}.htm"
    ziel.write_bytes(get(f"{base}/{datei}"))
    subprocess.run([sys.executable, "-X", "utf8", str(HTML_TEXT), str(ziel)], check=True, capture_output=True)
    print(f"  {acc} {form:5} {datei} -> {ziel.name} ({ziel.stat().st_size:,} B) + .txt")
    return ziel


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cik")
    ap.add_argument("ordner", type=Path)
    ap.add_argument("--formen", default="10-Q,10-K,8-K")
    ap.add_argument("--n", type=int, default=80, help="so viele neueste Einreichungen durchsehen")
    ap.add_argument("--hole", nargs="*", default=[], metavar="ACC[:datei]=name")
    a = ap.parse_args()
    a.ordner.mkdir(parents=True, exist_ok=True)
    meta = filings(a.cik, a.ordner)
    if not a.hole:
        formen = set(a.formen.split(","))
        for acc, m in list(meta.items())[: a.n]:
            if m["form"] in formen:
                print(f"{m['filingDate']} {m['form']:5} {acc} {m['primaryDocument']} {m['items']}")
        return
    for spec in a.hole:
        lhs, name = spec.split("=", 1)
        acc, _, datei = lhs.partition(":")
        hole(a.cik, a.ordner, acc, datei or None, name, meta)


if __name__ == "__main__":
    if sys.argv[1:] == ["--selbsttest"]:
        assert ex99(["cvs-20261104.htm", "cvs_ex99x1q3-26.htm", "R1.htm"]) == "cvs_ex99x1q3-26.htm"
        assert ex99(["d148827d8k.htm", "d148827dex991.htm"]) == "d148827dex991.htm"
        assert ex99(["a8-k.htm", "exhibit99-1.htm", "exhibit99-2.htm"]) == "exhibit99-1.htm"
        assert ex99(["abbv-20261031.htm", "abbv-20261031xexhibit991.htm"]) == "abbv-20261031xexhibit991.htm"
        assert ex99(["x8k.htm"]) is None
        print("selbsttest ok")
    else:
        main()
