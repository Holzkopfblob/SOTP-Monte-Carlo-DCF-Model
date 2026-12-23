"""Modellzeugnis Teil 4: Gibt der Wert nach, wo er vom Kurs abweicht? (Spec 2026-12-23-modellzeugnis-design.md, Abschnitt 6)

Liest die gespeicherten Überleitungen, ordnet die Schritte über wertkorrekturen_klassen.csv (datei;nr;klasse) ein und
schreibt wertkorrekturen.csv in den Bewertungsordner. Ändert keine Bewertung.
Aufruf:  .venv/Scripts/python.exe -X utf8 scripts/wertkorrekturen.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from application.labor import lad  # noqa: E402
from infrastructure import paths  # noqa: E402

MIN_FIRMEN, STABIL, SPUERBAR = 20, -0.25, 0.01
IMMER_METHODE = re.compile(r"^(Blume-Anpassung|Beta nach Damodaran|Beta \(Einzelentscheid|ERP |Telko-Konsistenz|Netz-Konsistenz|Frequenzen als dauer)")
ZAHL = re.compile(r"[-+−]?\d[\d.,]*")


def gespeicherter_p50(schritt: str) -> float:
    return float(re.search(r"gespeichert (-?[\d.,]+)", schritt).group(1).replace(",", ""))


def ueberleitungen(ordner: Path) -> tuple[pd.DataFrame, list[str]]:
    """Je Überleitungsschritt eine Zeile, mit Kurs und P50 der Ausgangsversion (gleiche Firma, gespeicherter P50)."""
    alle = []
    for f in sorted(ordner.glob("*.json")):
        c = json.loads(f.read_text(encoding="utf-8"))
        m, e = c.get("metadata") or {}, c.get("ergebnis") or {}
        if m.get("company") and e.get("preis_je_aktie"):
            alle.append((f.name, m, e, str((c.get("ueberleitung") or [{}])[0].get("von") or "")[:10]))
    rows, ohne = [], []
    for name, m, e, von in alle:
        u = e.get("ueberleitung")
        if not u:
            continue
        z = u["zeilen"]
        gespeichert = gespeicherter_p50(z[0]["schritt"])
        a = [x for x in alle if x[1]["company"] == m["company"] and x[0] != name
             and (str(x[1]["stichtag"])[:10] == von if von else str(x[1]["stichtag"]) <= str(m["stichtag"]))
             and abs(x[2]["preis_je_aktie"]["p50"] - gespeichert) < 0.006]
        if not a or not u["schliesst"] or min(x["p50"] for x in z) <= 0:   # negativer Wert ⇒ kein Logarithmus
            ohne.append(name)
            continue
        am = max(a, key=lambda x: str(x[1]["stichtag"]))[1]
        for i in range(1, len(z)):
            rows.append({"firma": m["company"], "datei": name, "nr": i, "schritt": z[i]["schritt"], "datum": str(m["stichtag"])[:10],
                         "von": str(am["stichtag"])[:10], "p50_a": z[0]["p50"], "kurs_a": am["kurs_bei_recherche"],
                         "kurs_b": m["kurs_bei_recherche"], "ln": np.log(z[i]["p50"] / z[i - 1]["p50"])})
    return pd.DataFrame(rows), ohne


def klassen(s: pd.DataFrame, datei: Path) -> pd.Series:
    k = pd.read_csv(datei, sep=";") if datei.exists() else pd.DataFrame(columns=["datei", "nr", "klasse"])
    d = {(r.datei, int(r.nr)): r.klasse for r in k.itertuples()}
    return pd.Series([d.get((r.datei, r.nr), "M" if IMMER_METHODE.match(r.schritt) else "") for r in s.itertuples()], index=s.index)


def je_firma(s: pd.DataFrame) -> pd.DataFrame:
    """Firma × Kalenderquartal: Startlücke, Summen je Klasse, Kursbewegung. Nur Einheiten mit I, U oder X."""
    s = s.assign(quartal=pd.PeriodIndex(s["datum"], freq="Q").astype(str)).sort_values(["von", "datum", "datei", "nr"])
    rows = []
    for (firma, q), g in s.groupby(["firma", "quartal"]):
        if not set(g["klasse"]) & {"I", "U", "X"}:
            continue
        erst, letzt = g.iloc[0], g.iloc[-1]
        su = {k: g.loc[g["klasse"] == k, "ln"].sum() for k in "IUMKX"}
        rows.append({"firma": firma, "quartal": q, "luecke": np.log(erst.p50_a / erst.kurs_a), **su, "korrektur": su["I"] + su["U"],
                     "kurs": np.log(letzt.kurs_b / erst.kurs_a), "gemischt": "X" in set(g["klasse"])})
    return pd.DataFrame(rows)


def auswertung(t: pd.DataFrame, n_boot: int = 2000) -> dict:
    rng = np.random.default_rng(42)
    firmen = t["firma"].unique()
    grp = {f: g[["luecke", "korrektur"]].to_numpy() for f, g in t.groupby("firma")}
    boot = []
    for _ in range(n_boot if len(firmen) >= 3 else 0):
        x = np.vstack([grp[f] for f in rng.choice(firmen, len(firmen))])
        boot.append(lad(x[:, 0], x[:, 1])[1])
    lo, hi = np.nanpercentile(boot, [5, 95]) if boot else (np.nan, np.nan)
    if len(firmen) < MIN_FIRMEN:
        urteil = f"kein Urteil (unter {MIN_FIRMEN} Firmen)"
    else:
        urteil = "Wert läuft zum Kurs" if hi < 0 else "stabil" if lo > STABIL and lo <= 0 <= hi else "offen"
    sp = t[t["korrektur"].abs() >= SPUERBAR]
    return {"n": len(firmen), "b": lad(t["luecke"].to_numpy(), t["korrektur"].to_numpy())[1] if len(firmen) >= 3 else np.nan, "lo": lo, "hi": hi, "urteil": urteil,
            "spuerbar": len(sp), "zum_kurs": int((np.sign(sp["korrektur"]) == -np.sign(sp["luecke"])).sum())}


def main() -> None:
    ordner = paths.bewertungen()
    s, ohne = ueberleitungen(ordner)
    s["klasse"] = klassen(s, ordner / "wertkorrekturen_klassen.csv")
    offen = s[s["klasse"] == ""]
    if len(offen):
        print("Noch einzuordnen (Zahlen maskiert, Firma bleibt draußen):")
        for r in offen.itertuples():
            print(f"  {r.datei};{r.nr};  {ZAHL.sub('#', r.schritt)[:150]}")
    if ohne:
        print("Schritte fehlen (keine Ausgangsversion, Überleitung offen oder P50 ≤ 0):", ", ".join(ohne))
    t = je_firma(s[~s["firma"].isin(offen["firma"])])
    t.round(4).to_csv(ordner / "wertkorrekturen.csv", sep=";", index=False)
    p = t.assign(**{c: (100 * t[c]).round(1) for c in ["luecke", "I", "U", "M", "K", "X", "korrektur", "kurs"]})
    print(p.sort_values("luecke").to_string(index=False))
    for name, d in (("Haupt (ohne X)", t[~t["gemischt"]]), ("Sensitivität (X als Korrektur)", t.assign(korrektur=t["korrektur"] + t["X"]))):
        r = auswertung(d)
        print(f"{name}: n {r['n']}  b {r['b']:+.2f} [{r['lo']:+.2f}; {r['hi']:+.2f}]  zum Kurs {r['zum_kurs']} von {r['spuerbar']}  ⇒ {r['urteil']}")


if __name__ == "__main__":
    main()
