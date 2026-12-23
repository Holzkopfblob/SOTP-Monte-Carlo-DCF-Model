import numpy as np
import pandas as pd
import pytest

from scripts.wertkorrekturen import auswertung, gespeicherter_p50, je_firma, klassen


def _schritte():
    k = dict(datum="2026-12-10", von="2026-11-01", p50_a=150.0, kurs_a=100.0, kurs_b=110.0, datei="a.json")
    return pd.DataFrame([{**k, "firma": "A", "nr": 1, "schritt": "LTM", "ln": -.1, "klasse": "I"},
                         {**k, "firma": "A", "nr": 2, "schritt": "ERP 4 %", "ln": -.3, "klasse": "M"},
                         {**k, "firma": "B", "nr": 1, "schritt": "ERP 4 %", "ln": -.3, "klasse": "M"}])


def test_methode_zaehlt_nicht_als_korrektur():
    t = je_firma(_schritte())
    assert list(t["firma"]) == ["A"]
    assert t["korrektur"][0] == pytest.approx(-.1) and t["luecke"][0] == pytest.approx(np.log(1.5))


def test_unbekannter_schritt_bleibt_offen(tmp_path):
    assert list(klassen(_schritte(), tmp_path / "fehlt.csv")) == ["", "M", "M"]


@pytest.mark.parametrize("b,n,urteil", [(-.5, 30, "Wert läuft zum Kurs"), (0., 30, "stabil"), (-.5, 10, "kein Urteil (unter 20 Firmen)")])
def test_urteil(b, n, urteil):
    r = np.random.default_rng(1)
    L = r.normal(0, .4, n)
    t = pd.DataFrame({"firma": [f"F{i}" for i in range(n)], "luecke": L, "korrektur": b * L + r.normal(0, .02, n)})
    assert auswertung(t, 200)["urteil"] == urteil


def test_tausenderkomma():
    assert gespeicherter_p50("A auf heutigem Modell (gespeichert 1,128.06)") == 1128.06


def test_startluecke_aus_der_fruehesten_ausgangsversion():
    s = _schritte()[:2].reset_index(drop=True)
    s.loc[1, ["von", "datum", "p50_a", "klasse"]] = ["2026-10-01", "2026-12-20", 200.0, "I"]
    assert je_firma(s)["luecke"][0] == pytest.approx(np.log(2))
