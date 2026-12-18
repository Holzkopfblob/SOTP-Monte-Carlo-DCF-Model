import pandas as pd
import pytest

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


def test_margenpuffer():
    from web.daten import margenpuffer
    assert margenpuffer(10.06, -7.69, 2.52 / 10.06) == pytest.approx(1.27, abs=0.01)   # Stellantis 18.12.
    assert margenpuffer(240.39, 176.93, 163.40 / 240.39) == pytest.approx(3.64, abs=0.01)
    assert margenpuffer(100.0, 70.0, 1.1) == pytest.approx(-1.0)                        # Kurs über Wert
    assert margenpuffer(100.0, 99.0, 0.5) is None                                       # Margen fast ohne Wirkung


def test_sturz_vor_der_bewertung_zaehlt_nicht():
    r = _reihe(100, 100, 100, 100, 100, 88)                    # 01.12.–08.12.
    assert kurssprung(r, "2026-12-08") == ""                   # nach dem Sturz neu bewertet
    assert kurssprung(_reihe(100, 100, 100, 100, 100, 88, 77), "2026-12-08") == "Kurs −12 % seit Bewertung 08.12."
