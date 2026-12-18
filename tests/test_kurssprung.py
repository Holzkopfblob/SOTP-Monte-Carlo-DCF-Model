import pandas as pd

from application.holdings_service import kurssprung, work_queue


def _reihe(*werte):
    return pd.Series(werte, index=pd.bdate_range("2026-12-01", periods=len(werte)), dtype=float)


def test_kurssprung_schwellen():
    assert kurssprung(_reihe(100, 100, 100, 100, 100, 88), "2026-12-01") == "Kurs −12 % in 5 Tagen"
    assert kurssprung(_reihe(100, 105, 110, 115, 120, 120, 120, 120, 125, 125), "2026-12-01") == "Kurs +25 % seit Bewertung 01.12."
    assert kurssprung(_reihe(100, 100, 100, 100, 100, 91), "2026-12-01") == ""
    assert kurssprung(_reihe(), "2026-12-01") == ""


def test_work_queue_nimmt_sprung_auf(tmp_path):
    table = pd.DataFrame({"Firma": ["A AG"], "Ist-Gewicht": [0.1], "Ziel-Gewicht": [0.0]})
    q = work_queue(table, [{"firma": "A AG", "ticker": "A"}], {"A AG": "2026-12-01"}, 1000.0, research=tmp_path,
                   spruenge={"A": "Kurs −12 % in 5 Tagen"})
    assert q["Grund"].tolist() == ["Kurs −12 % in 5 Tagen"]
