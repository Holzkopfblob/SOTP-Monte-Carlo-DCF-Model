"""Ist → Ziel: gehaltene Kleinpositionen bleiben sichtbar (Orange 0,26 % am 02.12.2026), Beobachtungen ohne Ziel nicht."""
import pandas as pd

from presentation.charts.portfolio import dumbbell_chart


def test_gehaltene_immer_beobachtungen_nur_mit_ziel():
    t = pd.DataFrame({"Firma": ["Orange S.A.", "Beobachtung", "Neu im Ziel"],
                      "Ist-Gewicht": [0.0026, 0.0, 0.0], "Ziel-Gewicht": [0.0026, 0.0, 0.03]})
    namen = {y for tr in dumbbell_chart(t).data for y in (tr.y or []) if y}
    assert any("Orange" in n for n in namen) and any("Neu im Ziel" in n for n in namen)
    assert not any("Beobachtung" in n for n in namen)
