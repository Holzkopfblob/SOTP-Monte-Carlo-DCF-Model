"""FRED-Ausfall: letzte gespeicherte Reihe statt Abbruch; ohne Reihe bleibt der Fehler sichtbar."""
import io

import pytest

import scripts.labor_run as lr


def test_zins_rueckfall(tmp_path, monkeypatch):
    monkeypatch.setenv("SOTP_DATA", str(tmp_path))
    csv = "observation_date,DGS10\n" + "".join(f"{y}-06-28,{y - 2010}.0\n" for y in range(2013, 2026))

    def weg(*a, **k):
        raise OSError("403")
    monkeypatch.setattr(lr.urllib.request, "urlopen", weg)
    with pytest.raises(OSError):
        lr.rf_am_stichtag()
    monkeypatch.setattr(lr.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(csv.encode()))
    erst = lr.rf_am_stichtag()
    monkeypatch.setattr(lr.urllib.request, "urlopen", weg)
    assert lr.rf_am_stichtag() == erst and erst[2020] == pytest.approx(0.10)
