"""web/daten.py gegen das Test-Vault aus conftest.py."""
from __future__ import annotations

import json
from datetime import date

import pytest

from web.daten import lagebild

HEUTE = date(2026, 12, 12)


def test_lagebild_kennzahlen_und_nur_aktuelle_positionen(vault):
    lb = lagebild(heute=HEUTE)
    assert lb["stand"] == "2026-12-11"
    assert {z["firma"] for z in lb["zeilen"]} == {"A AG", "C AG"}          # X AG verkauft ⇒ nicht da
    assert lb["depotwert"] == pytest.approx(2 * 10.0 + 1 * 20.0 + 1000.0)
    assert lb["ziel_rendite"] == pytest.approx(0.05 * 0.12 + 0.01 * 0.08)
    a = next(z for z in lb["zeilen"] if z["ticker"] == "A")
    assert a["potenzial"] == pytest.approx(0.2) and lb["zeilen"][0]["ticker"] == "A"   # sortiert nach max(Ist, Ziel)


def test_lagebild_rechtecke_band_und_abweichung(vault):
    lb = lagebild(heute=HEUTE)
    fig = json.loads(lb["rechtecke"])
    assert [t["name"] for t in fig["data"]] == ["Ist", "Ziel"] and "Cash" in fig["data"][0]["labels"]
    a = next(z for z in lb["zeilen"] if z["ticker"] == "A")
    lo, mitte, hi = a["band"]
    assert mitte == pytest.approx(a["p50"] / a["kurs"]) and lo < mitte < hi
    assert next(z for z in lb["zeilen"] if z["ticker"] == "C")["band"] is None   # ohne Bewertung
    u = next(x for x in lb["unter"] if x["ticker"] == "A")
    assert u["betrag"] == pytest.approx((u["ziel_w"] - u["ist_w"]) * lb["depotwert"])


def test_termine_offen_bis_14_tage_ueberfaellige_bleiben(vault):
    t = lagebild(heute=HEUTE)["termine"]
    assert [(x["datum"], x["ueberfaellig"]) for x in t] == [("2026-11-05", True), ("2026-12-15", False)]


def test_aufgaben_aus_work_queue(vault):
    auf = lagebild(heute=HEUTE)["aufgaben"]
    assert [a["ticker"] for a in auf] == ["A", "C"]          # A: Meldung nach Datenstand; C: keine Bewertung
    assert "Q3" in auf[0]["grund"] and "unbekannt" in auf[1]["grund"]


def test_ohne_journal(vault_ohne_journal):
    lb = lagebild(heute=HEUTE)
    assert lb["stand"] is None and lb["zeilen"] == [] and lb["termine"]   # Termine trotzdem da


def test_firma_daten_versionen_dossier_register(vault):
    from web.daten import firma
    f = firma("a", heute=HEUTE)
    assert [v["stichtag"] for v in f["versionen"]] == ["2026-08-01", "2026-11-01"]
    assert f["jetzt"]["p50"] == 12.0 and f["jetzt"]["szenarien"]["zeilen"][0]["name"] == "WACC +1 pp"
    assert f["these"].startswith("A verdient") and "Entwurf" not in f["these"]
    assert f["entscheidungslog"] == ["01.11. Bewertung angehoben", "05.11. Q3 geprüft"]
    assert [a["text"] for a in f["annahmen"]] == ["Wachstum"]                  # nur die jüngste Datei
    assert [(t["ereignis"], t["ueberfaellig"]) for t in f["termine"]] == [
        ("Q3 Zahlen", True), ("HV", False), ("Q4 Zahlen", False)]                # offen, auch überfällige, nach Datum
    assert firma("ZZZ") is None
