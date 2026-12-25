"""Einfrieren: Prüfsummen erkennen Änderungen, vorhandene Stände bleiben, nächster Termin stimmt."""
import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

import scripts.prognosen_einfrieren as pe


@pytest.fixture
def ordner(tmp_path, monkeypatch):
    b, r = tmp_path / "bew", tmp_path / "res"
    b.mkdir(), r.mkdir()
    (b / "A.json").write_text(json.dumps({"metadata": {"company": "A AG", "stichtag": "2026-12-01", "bilanzstichtag": "2026-09-30"},
                                          "ergebnis": {"x": 1}}), encoding="utf-8")
    (tmp_path / "depot.json").write_text(json.dumps({"positionen": [{"firma": "A AG", "ticker": "A"}, {"firma": "Ohne", "ticker": "O"}]}), encoding="utf-8")
    (r / "termine.csv").write_text("ticker;datum;ereignis;aktion;status\nA;2026-12-10;10-Q Q3;;erledigt\nA;2027-01-14;Bewertung prüfen;;offen\n"
                                   "A;2027-02-03;10-K GJ 2026;;offen\n", encoding="utf-8")
    for k, v in {"SOTP_BEWERTUNGEN": b, "SOTP_RESEARCH": r, "SOTP_DEPOT": tmp_path / "depot.json"}.items():
        monkeypatch.setenv(k, str(v))
    monkeypatch.setattr(pe, "year1_distributions", lambda p: {"Konzern": {"marge": np.linspace(0, 1, 101)}})
    monkeypatch.setattr(pe, "parallel", lambda fn, items: ((i, fn(i)) for i in items))
    return b / "prognosen"


def test_einfrieren_und_pruefen(ordner, capsys):
    ziel = pe.einfrieren(date(2026, 12, 25))
    z = pd.read_csv(ziel, sep=";").iloc[0]
    assert (z.p5, z.p50, z.p95, z.naechster_termin) == (5, 50, 95, "2027-02-03")
    assert "Ohne: keine Bewertung" in capsys.readouterr().out and pe.pruefen(ordner) == []
    with pytest.raises(SystemExit):
        pe.einfrieren(date(2026, 12, 25))
    ziel.write_text(ziel.read_text(encoding="utf-8").replace("50.0", "51.0"), encoding="utf-8")
    assert pe.pruefen(ordner) == ["2026-12-25.csv"]
