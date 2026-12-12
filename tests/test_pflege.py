"""Depot-Pflege im Pult (web/pflege.py): Eingaben prüfen, nichts Fremdes überschreiben."""
from __future__ import annotations

import json
import os

import pytest

from application.portfolio_service import save_depot
from web import pflege

TX_A = {"datum": "2026-12-12", "ticker": "A", "typ": "kauf", "stueck": 1.0, "kurs_eur": 10.0,
        "betrag_eur": None, "steuer_eur": None, "notiz": ""}


def _bytes(vault):
    return (vault / "depot.json").read_bytes()


def test_transaktion_parst_komma_und_leer():
    t = pflege.transaktion({"datum": "2026-12-12", "ticker": "A", "typ": "kauf", "stueck": "1,5",
                            "kurs_eur": "12,50", "betrag_eur": "", "steuer_eur": "", "notiz": "x"})
    assert t["stueck"] == 1.5 and t["kurs_eur"] == 12.5 and t["betrag_eur"] is None and t["notiz"] == "x"


@pytest.mark.parametrize("feld,wert", [("datum", "12.12.2026"), ("typ", "tausch"), ("stueck", "-1"),
                                       ("kurs_eur", "abc"), ("ticker", "")])
def test_transaktion_ungueltig(feld, wert):
    form = {"datum": "2026-12-12", "ticker": "A", "typ": "kauf", "stueck": "1", "kurs_eur": "10"}
    with pytest.raises(pflege.Ungueltig):
        pflege.transaktion({**form, feld: wert})


def test_aendere_haengt_an_und_behaelt_fremde_felder(vault):
    p = vault / "depot.json"
    d = json.loads(p.read_text("utf-8"))
    d.update(etf_stueck=3.0, zukunft=1)
    p.write_text(json.dumps(d), "utf-8")
    pflege.aendere(p, pflege.stand(p), lambda dep: pflege.setze_transaktion(dep, None, TX_A))
    neu = json.loads(p.read_text("utf-8"))
    assert neu["transaktionen"] == [TX_A] and neu["etf_stueck"] == 3.0 and neu["zukunft"] == 1


def test_aendere_veralteter_stand_schreibt_nichts(vault):
    p = vault / "depot.json"
    vorher = _bytes(vault)
    with pytest.raises(pflege.Konflikt):
        pflege.aendere(p, pflege.stand(p) - 1, lambda dep: pflege.setze_transaktion(dep, None, TX_A))
    assert _bytes(vault) == vorher


def test_tx_ticker_ohne_position_abgewiesen(vault):
    p = vault / "depot.json"
    vorher = _bytes(vault)
    with pytest.raises(pflege.Ungueltig):
        pflege.aendere(p, pflege.stand(p), lambda dep: pflege.setze_transaktion(dep, None, {**TX_A, "ticker": "ZZ"}))
    assert _bytes(vault) == vorher


def test_tx_bearbeiten_und_loeschen(vault):
    p = vault / "depot.json"
    pflege.aendere(p, pflege.stand(p), lambda dep: pflege.setze_transaktion(dep, None, TX_A))
    pflege.aendere(p, pflege.stand(p), lambda dep: pflege.setze_transaktion(dep, 0, {**TX_A, "stueck": 2.0}))
    assert pflege.roh(p)["transaktionen"][0]["stueck"] == 2.0
    pflege.aendere(p, pflege.stand(p), lambda dep: pflege.loesche_transaktion(dep, 0))
    assert pflege.roh(p)["transaktionen"] == []
    with pytest.raises(pflege.Ungueltig):
        pflege.aendere(p, pflege.stand(p), lambda dep: pflege.loesche_transaktion(dep, 5))


POS_D = {"firma": "A AG", "ticker": "D", "stueck": 0.0, "einstand_eur": None, "kaufdatum": "", "gruppe": "",
         "sektor": "", "datei": ""}


def test_position_form():
    pos = pflege.position({"firma": "A AG", "ticker": " D ", "stueck": "", "einstand_eur": "", "kaufdatum": "",
                           "gruppe": "Auto", "sektor": "", "kaufsteuer_pct": "0,4", "datei": ""})
    assert pos["ticker"] == "D" and pos["stueck"] == 0.0 and pos["gruppe"] == "Auto" and pos["kaufsteuer_pct"] == 0.4
    assert "kaufsteuer_pct" not in pflege.position({"firma": "A AG", "ticker": "D", "kaufsteuer_pct": "0"})
    with pytest.raises(pflege.Ungueltig):
        pflege.position({"firma": "", "ticker": "D"})


def test_position_doppelter_ticker_abgewiesen(vault):
    p = vault / "depot.json"
    with pytest.raises(pflege.Ungueltig):
        pflege.aendere(p, pflege.stand(p), lambda dep: pflege.setze_position(dep, None, {**POS_D, "ticker": "A"}))
    pflege.aendere(p, pflege.stand(p), lambda dep: pflege.setze_position(dep, None, POS_D))
    assert pflege.roh(p)["positionen"][-1]["ticker"] == "D"


def test_position_mit_buch_schreibt_keine_abgeleiteten_werte(vault):
    p = vault / "depot.json"
    pflege.aendere(p, pflege.stand(p), lambda dep: pflege.setze_transaktion(dep, None, TX_A))
    alt = pflege.roh(p)["positionen"][0]
    pflege.aendere(p, pflege.stand(p), lambda dep: pflege.setze_position(
        dep, 0, {**POS_D, "ticker": "A", "stueck": 99.0, "einstand_eur": 5.0, "kaufdatum": "2020-01-01", "gruppe": "G"}))
    neu = pflege.roh(p)["positionen"][0]
    assert neu["gruppe"] == "G"
    assert (neu.get("stueck"), neu.get("einstand_eur"), neu.get("kaufdatum")) == \
        (alt.get("stueck"), alt.get("einstand_eur"), alt.get("kaufdatum"))


def test_position_mit_transaktionen_nicht_loeschbar(vault):
    p = vault / "depot.json"
    pflege.aendere(p, pflege.stand(p), lambda dep: pflege.setze_transaktion(dep, None, TX_A))
    with pytest.raises(pflege.Ungueltig):
        pflege.aendere(p, pflege.stand(p), lambda dep: pflege.loesche_position(dep, 0))
    pflege.aendere(p, pflege.stand(p), lambda dep: pflege.loesche_position(dep, 1))   # C ohne Buchung
    assert [x["ticker"] for x in pflege.roh(p)["positionen"]] == ["A", "RHM.DE"]


def test_konto(vault):
    p = vault / "depot.json"
    k = pflege.konto({"cash_eur": "2000", "cash_zins_pa": "0,02", "verlusttopf_eur": "", "etf_stueck": "1,5",
                      "bewertungen_ordner": " X "})
    assert k == {"cash_eur": 2000.0, "cash_zins_pa": 0.02, "verlusttopf_eur": 0.0, "etf_stueck": 1.5,
                 "bewertungen_ordner": "X"}
    pflege.aendere(p, pflege.stand(p), lambda dep: pflege.setze_konto(dep, k))
    assert pflege.roh(p)["cash_eur"] == 2000.0


def test_save_depot_atomar(tmp_path, monkeypatch):
    p = tmp_path / "depot.json"
    p.write_text('{"alt": 1}', "utf-8")

    def kaputt(*a):
        raise OSError("voll")
    monkeypatch.setattr(os, "replace", kaputt)
    with pytest.raises(OSError):
        save_depot(p, {"neu": 1})
    assert p.read_text("utf-8") == '{"alt": 1}' and [f.name for f in tmp_path.iterdir()] == ["depot.json"]


# ── Abschluss-Review ─────────────────────────────────────────────────────────

def test_tickerwechsel_bei_gebuchter_position_abgewiesen(vault):
    p = vault / "depot.json"
    pflege.aendere(p, pflege.stand(p), lambda dep: pflege.setze_transaktion(dep, None, TX_A))
    vorher = _bytes(vault)
    with pytest.raises(pflege.Ungueltig):
        pflege.aendere(p, pflege.stand(p), lambda dep: pflege.setze_position(dep, 0, {**POS_D, "ticker": "AX"}))
    assert _bytes(vault) == vorher


def test_bearbeiten_behaelt_unbekannte_felder_im_eintrag(vault):
    p = vault / "depot.json"
    pflege.aendere(p, pflege.stand(p), lambda dep: pflege.setze_transaktion(dep, None, {**TX_A}))
    d = json.loads(p.read_text("utf-8"))
    d["transaktionen"][0]["isin"] = "X1"
    d["positionen"][1].update(isin="Y2", kaufsteuer_pct=0.4)
    p.write_text(json.dumps(d), "utf-8")
    pflege.aendere(p, pflege.stand(p), lambda dep: pflege.setze_transaktion(dep, 0, {**TX_A, "stueck": 3.0}))
    pflege.aendere(p, pflege.stand(p), lambda dep: pflege.setze_position(dep, 1, {**POS_D, "firma": "C AG", "ticker": "C"}))
    neu = pflege.roh(p)
    assert neu["transaktionen"][0]["isin"] == "X1" and neu["transaktionen"][0]["stueck"] == 3.0
    assert neu["positionen"][1]["isin"] == "Y2" and "kaufsteuer_pct" not in neu["positionen"][1]   # geleert ⇒ weg


@pytest.mark.parametrize("wert", ["2.000", "1.234.567"])
def test_tausenderpunkt_abgewiesen(wert):
    with pytest.raises(pflege.Ungueltig):
        pflege.konto({"cash_eur": wert})


def test_dezimalpunkt_bleibt_erlaubt():
    assert pflege.konto({"cash_eur": "2.5"})["cash_eur"] == 2.5 and pflege.konto({"cash_eur": "1234.50"})["cash_eur"] == 1234.5
