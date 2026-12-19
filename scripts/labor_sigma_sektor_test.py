"""Einmaliger Prüftest σ je Sektor (Spec docs/superpowers/specs/2026-12-19-sigma-je-sektor-design.md, Abschnitt 3).

Aufruf (nur nach Freigabe durch den Nutzer):  python scripts/labor_sigma_sektor_test.py [--zweiter-versuch]
--zweiter-versuch (Abweichungs-Log 19.12.): Filter re_p95 ≤ 100 % p. a., 95-%-Intervall, zusätzlich Median-Δ < 0;
schreibt pruefung_2.json/.md.
Schreibt pruefung.json und pruefung.md nach ~/Documents/KALIBRIERUNG-2026-12/sigma_sektor/. Ändert keine Konstante:
SIGMA_SEKTOR_FREIGEGEBEN setzt danach ein Commit nach der Vorab-Regel, das Ergebnis kommt ins Abweichungs-Log der Spec.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from application.labor import FILTER_P95_SEKTOR, pruefe  # noqa: E402
from scripts.labor_auswertung import faelle_mit_ergebnis  # noqa: E402

ZIEL = Path.home() / "Documents" / "KALIBRIERUNG-2026-12" / "sigma_sektor"


def main() -> None:
    zwei = "--zweiter-versuch" in sys.argv
    r = pruefe(faelle_mit_ergebnis(5), **(dict(filter_p95=FILTER_P95_SEKTOR, niveau=0.95, robust=True) if zwei else {}))
    name = "pruefung_2" if zwei else "pruefung"
    ZIEL.mkdir(parents=True, exist_ok=True)
    (ZIEL / f"{name}.json").write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
    zeilen = [f"| {s} | {v['n_faelle']} | {v['sigma']:.3f} | {v['delta_crps']:+.5f} | {v['abdeckung_basis']:.1%} | "
              f"{v['abdeckung_sektor']:.1%} |" for s, v in sorted(r["je_sektor"].items())]
    md = [
        "# Prüftest σ je Sektor (CRPS)" + (" – zweiter Versuch" if zwei else ""), "",
        f"Gefiltert (re_p95 > {r['filter_p95']}): {r['n_gefiltert']} Fälle." if zwei else "",
        f"Lernen 2014–2017, Prüfen 2018–2020: {r['n_pruef_faelle']} Fälle, {r['n_pruef_firmen']} Firmen.",
        f"σ global (Lernen) {r['sigma_global_lern']:.3f}, bias {r['bias_lern']:+.4f}, τ² {r['schaetzung_lern']['tau2']}.", "",
        f"**Δ CRPS (Sektor − global) {r['delta']:+.5f}, {r['niveau']:.0%}-Intervall [{r['lo']:+.5f}; {r['hi']:+.5f}] ⇒ "
        f"{'BESTANDEN' if r['bestanden'] else 'NICHT bestanden'}**", "",
        f"Median Δ je Fall {r['median_delta']:+.6f}{' (muss < 0 sein)' if zwei else ''}. "
        f"Mitberichtet: Δ ungeschrumpft {r['delta_ungeschrumpft']:+.5f}; CRPS global {r['crps_basis']:.5f}, "
        f"Sektor {r['crps_sektor']:.5f}.", "",
        "| Sektor | n Fälle | σ̃ (Lernen) | Δ CRPS | Abdeckung global | Abdeckung Sektor |", "|---|---|---|---|---|---|",
        *zeilen,
    ]
    (ZIEL / f"{name}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
