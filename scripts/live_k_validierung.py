"""Live-k: Validierung vor dem ersten Anwenden (Spec 2026-12-14, Abschnitt 3) ⇒ docs/live-k-validierung.md.

Simulation (1.000 Läufe je wahrem k auf der echten Intervallstruktur), Placebo (200 Permutationen der Vorsprünge auf
den echten Intervallen), Power (SE nach 3/12/36 Monaten). Prognose-Kanal laut Labor aus (H1 und H2 nicht bestanden),
daher prüft die Validierung den Rendite-Kanal und den Posterior.

Aufruf:  python scripts/live_k_validierung.py
"""
from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from application.live_k import live_daten, posterior, rendite_kanal, sigma_x  # noqa: E402
from infrastructure.sec_xbrl import data_dir  # noqa: E402

TAU, N_SIM, N_PLACEBO = 0.10, 1000, 200


def simuliere(iv: pd.DataFrame, k: float, rng, sigma5: float, e: float) -> pd.DataFrame:
    """Künstliche Überrenditen: Monatsschock N(0; 0,1) + k·v + N(0; σ_x(h))."""
    monat = {m: rng.normal(0, .1) for m in iv.startmonat.unique()}
    y = iv.startmonat.map(monat) + k * iv.v + rng.normal(0, sigma_x(iv.h.to_numpy(), sigma5, e))
    return iv.assign(y=y)


def main() -> None:
    heute = date.today()
    lab = json.loads((data_dir() / "labor_parameter.json").read_text(encoding="utf-8"))
    k_lab, s5, e = lab["k_vorsprung"], lab["sigma_idio_5j"], lab["idio_exponent"]
    se_lab = json.loads((data_dir() / "live_k_gamma_2026-12-14.json").read_text(encoding="utf-8"))["se_k"]
    iv, _ = live_daten(heute)
    rng = np.random.default_rng(20261214)
    zeilen, ok_alle = [], True
    print(f"{len(iv)} Intervalle, {iv.firma.nunique()} Firmen, h Median {iv.h.median() * 365.25:.0f} Tage", flush=True)

    # 1. Simulation: Schätzer des Rendite-Kanals bei festem k (Abdeckung 90 %, Verzerrung) …
    for k in (0.0, 0.14, 0.3):
        est = np.array([rendite_kanal(simuliere(iv, k, rng, s5, e), s5, e)[:2] for _ in range(N_SIM)])
        abd = float(np.mean(np.abs(est[:, 0] - k) <= 1.645 * np.sqrt(est[:, 1])))
        bias, mc = float(est[:, 0].mean() - k), float(est[:, 0].std() / np.sqrt(N_SIM))
        ok = 0.85 <= abd <= 0.95
        ok_alle &= ok
        zeilen.append(("Simulation Rendite-Kanal, k = " + f"{k:.2f}, Abdeckung", f"{abd:.1%}", ok))
        # Verzerrung < 0,02 ist bei MC-SE ≫ 0,02 nicht prüfbar (Spec-Log 14.12.); nur berichtet
        zeilen.append(("… Verzerrung (nicht prüfbar bei dieser MC-Genauigkeit)", f"{bias:+.3f} (MC-SE {mc:.3f})", None))
    # … und Posterior bei k aus dem Prior (bayessche Kalibrierung)
    sd_prior = (TAU ** 2 + se_lab ** 2) ** .5
    treffer = []
    for _ in range(N_SIM):
        k = float(rng.normal(k_lab, sd_prior))       # ungekappt: Kappung auf [0, 1] würde Treffer bei 0 erzwingen
        kr, vr, _ = rendite_kanal(simuliere(iv, k, rng, s5, e), s5, e)
        p = posterior(k_lab, se_lab, kr, vr, 0.0, float("inf"), TAU, 0.0)
        k_roh = k_lab + p["beitrag_rendite"] + p["beitrag_prognose"]
        treffer.append(abs(k - k_roh) <= 1.645 * p["se"])
    abd = float(np.mean(treffer))
    ok = 0.85 <= abd <= 0.95
    ok_alle &= ok
    zeilen.append(("Simulation Posterior, k aus dem Prior (heute ≈ Prior, daher wenig aussagekräftig)",
                   f"Abdeckung 90-%-Intervall {abd:.1%}", ok))

    # 2. Placebo auf echten Intervallen
    d = []
    for _ in range(N_PLACEBO):
        perm = iv.assign(v=rng.permutation(iv.v.to_numpy()))
        kr, vr, _ = rendite_kanal(perm, s5, e)
        p = posterior(k_lab, se_lab, kr, vr, 0.0, float("inf"), TAU, 0.0)
        d.append((p["k"] - k_lab, p["se"]))
    d = np.array(d)
    ok = abs(d[:, 0].mean()) < 0.5 * d[:, 1].mean()
    ok_alle &= ok
    zeilen.append(("Placebo (Vorsprünge permutiert)", f"Mittel δ̂ {d[:, 0].mean():+.4f}, SE {d[:, 1].mean():.3f}", ok))

    # 3. Power: gleiche Bewertungen, Haltedauer verlängert
    for m in (0, 3, 12, 36):
        lang = iv.assign(h=iv.h + m / 12)
        _, vr, _ = rendite_kanal(lang.assign(y=0.0), s5, e)
        p = posterior(k_lab, se_lab, 0.0 if np.isfinite(vr) else float("nan"), vr, 0.0, float("inf"), TAU, 0.0)
        zeilen.append((f"Power: SE(k_post) nach weiteren {m} Monaten",
                       f"SE Rendite-Kanal {vr ** .5:.3f}, SE Posterior {p['se']:.3f}", None))

    txt = ["# Live-k: Validierung", "", f"Lauf {heute.isoformat()} · {len(iv)} Intervalle aus {iv.firma.nunique()} "
           f"Firmen · Prior k {k_lab} (SE {se_lab:.3f}), τ {TAU} · Prognose-Kanal aus (H1, H2 nicht bestanden)", "",
           "| Prüfung | Ergebnis | Kriterium |", "|---|---|---|"]
    txt += [f"| {a} | {b} | {'–' if c is None else ('bestanden' if c else '**verfehlt**')} |" for a, b, c in zeilen]
    txt += ["", f"**Gesamt: {'bestanden' if ok_alle else 'verfehlt, kein Einsatz'}**", ""]
    (ROOT / "docs" / "live-k-validierung.md").write_text("\n".join(txt), encoding="utf-8", newline="\n")
    print("\n".join(txt))


if __name__ == "__main__":
    main()
