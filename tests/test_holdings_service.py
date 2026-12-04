"""Bestandssicht: Gewinn, Aktion, Kandidaten, Termine und These aus der Research-Ablage."""
from datetime import date

import numpy as np
import pandas as pd
import pytest

from application.holdings_service import holdings, next_events, thesis, work_queue


def test_arbeitsliste_meldung_nach_datenstand_und_alt(tmp_path):
    (tmp_path / "termine.csv").write_text(
        "ticker;datum;ereignis;aktion;status\n"
        "A;2026-08-05;Q2-Zahlen;x;offen\n"                     # A Datenstand 30.06.: Q2 eingearbeitet ⇒ nicht neu
        "A;2026-11-05;Q3-Zahlen;A neu bewerten;offen\n"        # (a) spätere Periode ⇒ Gruppe 1
        "B;2026-11-05;Q3-Zahlen;x;offen\n"                     # (b) B Datenstand 30.09.: Q3 eingearbeitet
        "C;2026-11-05;Q3-Zahlen;x;offen\n"                     # (c) C: Ist 0, Ziel 0 ⇒ nicht drauf
        "D;2026-11-05;Q3-Zahlen;x;erledigt\n"                  # (d) erledigt ⇒ nicht drauf
        "D;2026-12-20;Q4-Zahlen;x;geschätzt\n",                # Zukunft ⇒ nicht drauf
        encoding="utf-8")
    t = pd.DataFrame({"Firma": ["A", "B", "C", "D", "E", "F", "Cash (EUR)"],
                      "Ist-Gewicht": [0.05, 0.2, 0.0, 0.1, 0.3, 0.01, 0.34],
                      "Ziel-Gewicht": [0.02, 0.2, 0.0, 0.1, 0.1, 0.0, 0.58]})
    pos = [{"firma": f, "ticker": f} for f in "ABCDEF"]
    stand = {"A": "2026-06-30", "B": "2026-09-30", "C": "2026-06-30", "D": "2026-06-30", "E": "2026-01-31"}   # F fehlt
    q = work_queue(t, pos, stand, 1000.0, research=tmp_path, today=date(2026, 12, 2))
    assert list(q["Firma"]) == ["A", "E", "F"]                        # (f) Gruppe 1 vor 2, Gruppe 2 nach Betrag
    assert q.loc[0, "Grund"] == "Meldung 05.11. Q3-Zahlen" and q.loc[0, "Aktion"] == "A neu bewerten"
    assert q.loc[0, "Datenstand"] == "2026-06-30" and q.loc[0, "Betrag €"] == pytest.approx(50.0)
    assert q.loc[1, "Grund"] == "Datenstand 305 Tage alt"            # (e)
    assert q.loc[2, "Grund"] == "Datenstand unbekannt"
    q2 = work_queue(t, pos, {**stand, "B": "2026-03-31"}, 1000.0, research=tmp_path, today=date(2026, 12, 2))
    assert list(q2["Firma"]) == ["B", "A", "E", "F"]                  # B jetzt überholt, 200 € vor A 50 €


def _table():
    return pd.DataFrame({
        "Firma": ["A", "B", "C", "Cash (EUR)"], "Kurs €": [12.0, 50.0, 20.0, np.nan],
        "Ist-Gewicht": [0.4, 0.3, 0.0, 0.3], "Ziel-Gewicht": [0.0, 0.3, 0.1, 0.6],
        "Wert P50 €": [10.0, 80.0, 30.0, np.nan], "Upside P50": [-0.17, 0.6, 0.5, np.nan],
        "Rendite p. a.": [0.05, 0.12, 0.10, np.nan], "Beta": [1.0, 0.5, 0.8, np.nan],
        "Vorsprung p. a.": [-0.02, 0.06, 0.03, np.nan], "Order €": [-120.0, 0.0, 0.0, np.nan],
        "Umsetzung": ["Order", "", "Sparplan", np.nan], "Sparplan €/Monat": [np.nan, np.nan, 5.0, np.nan],
        "Stand": ["s1", "s2", "s3", np.nan]})


def test_bestand_gewinn_aktion_und_kandidaten(tmp_path):
    (tmp_path / "Firmen").mkdir()
    (tmp_path / "termine.csv").write_text("ticker;datum;ereignis;aktion;status\nB;2026-12-01;Q4;x;offen\n"
                                          "B;2026-11-20;CMD;y;fest\nA;2026-10-01;alt;z;offen\nA;2026-09-01;e;z;erledigt\n",
                                          encoding="utf-8")
    (tmp_path / "Firmen" / "B.md").write_text("# B\n\n## These\n_Entwurf, bitte prüfen._\n\nB ist billig. Weil X.\n\n"
                                              "## Auslöser\n", encoding="utf-8")
    pos = [{"firma": "A", "ticker": "A", "stueck": 10, "einstand_eur": 10.0, "kaufdatum": "2026-11-08"},
           {"firma": "B", "ticker": "B", "stueck": 2, "einstand_eur": None, "kaufdatum": ""},
           {"firma": "C", "ticker": "C", "stueck": 0, "einstand_eur": None, "kaufdatum": ""}]
    held, new, tot = holdings(_table(), pos, 100.0, today=date(2026, 11, 18), research=tmp_path)
    a = held.set_index("Firma")
    assert a.loc["A", "Gewinn €"] == pytest.approx(20.0) and a.loc["A", "Gewinn %"] == pytest.approx(0.2)
    assert a.loc["A", "Aktion"] == "Alles verkaufen" and a.loc["B", "Aktion"] == "Halten"
    assert a.loc["A", "Haltedauer (Tage)"] == 10
    assert a.loc["B", "Nächster Termin"] == "20.11. CMD" and a.loc["A", "Nächster Termin"].startswith("⚠")
    assert a.loc["B", "These"] == "B ist billig."
    assert list(new["Firma"]) == ["C"] and new.loc[0, "Aktion"] == "Sparplan 5 €/Monat"
    assert tot["wert"] == pytest.approx(220.0) and tot["gesamt"] == pytest.approx(320.0)
    assert tot["einstand"] == pytest.approx(100.0) and tot["ohne_einstand"] == ["B"]


def test_ohne_ablage_leer(tmp_path):
    assert next_events(tmp_path) == {} and thesis("X", tmp_path) == ""


def test_bestand_mit_transaktionsbuch_und_geschlossener_position(tmp_path):
    from application.holdings_service import closed_positions
    tx = [{"datum": "2026-11-01", "ticker": "A", "typ": "kauf", "stueck": 10, "kurs_eur": 10.0, "gebuehr_eur": 1.0},
          {"datum": "2026-11-10", "ticker": "A", "typ": "dividende", "betrag_eur": 3.0},
          {"datum": "2026-10-01", "ticker": "Z", "typ": "kauf", "stueck": 2, "kurs_eur": 50.0, "gebuehr_eur": 1.0},
          {"datum": "2026-11-05", "ticker": "Z", "typ": "verkauf", "stueck": 2, "kurs_eur": 60.0, "gebuehr_eur": 1.0}]
    pos = [{"firma": "A", "ticker": "A", "stueck": 10, "einstand_eur": 10.1, "kaufdatum": "2026-11-01"},
           {"firma": "Zeta", "ticker": "Z", "stueck": 0, "einstand_eur": None, "kaufdatum": ""}]
    t = _table().iloc[[0, 3]].reset_index(drop=True)
    held, _, tot = holdings(t, pos, 0.0, today=date(2026, 11, 18), research=tmp_path, transaktionen=tx)
    a = held.set_index("Firma").loc["A"]
    assert a["Dividenden €"] == 3.0 and "Gebühren €" not in a.index
    assert a["Ergebnis gesamt €"] == pytest.approx((12.0 - 10.1) * 10 + 3.0)
    assert tot["realisiert"] == pytest.approx(2 * 60 - 1 - 101) and tot["dividenden"] == 3.0
    c = closed_positions(pos, tx)
    assert list(c["Firma"]) == ["Zeta"] and c.loc[0, "Ergebnis €"] == pytest.approx(18.0)


def test_depot_verlauf_zeitgewichtet_und_etf_schatten():
    """Kauf 10 × 100 (+1 € Gebühr), Kurs 110, Zukauf 10 × 110 am Hoch, Kurs fällt auf 99, alles verkauft zu 99.
    Modified Dietz je Tag: exakter €-Gewinn / (Vortageswert + halber Fluss)."""
    from application.holdings_service import depot_verlauf, kurse_je_stueck
    idx = pd.bdate_range("2026-11-02", periods=4)                    # Mo–Do
    kurse = pd.DataFrame({"A": [100.0, 110.0, 99.0, 99.0]}, index=idx)
    etf = pd.Series([50.0, 55.0, 55.0, 55.0], index=idx)
    tx = [{"datum": "2026-11-01", "ticker": "A", "typ": "kauf", "stueck": 10, "kurs_eur": 100.0, "gebuehr_eur": 1.0},
          {"datum": "2026-11-03", "ticker": "A", "typ": "kauf", "stueck": 10, "kurs_eur": 110.0},   # So ⇒ Mo zählt
          {"datum": "2026-11-05", "ticker": "A", "typ": "verkauf", "stueck": 20, "kurs_eur": 99.0}]
    v = depot_verlauf(tx, kurse, etf)
    assert list(v["Depot €"]) == pytest.approx([1000.0, 2200.0, 1980.0, 0.0])
    assert v["Netto investiert €"].iloc[-1] == pytest.approx(1001.0 + 1100.0 - 1980.0)      # = Verlust 121 €
    r = [-1 / 500.5, 100 / (1000 + 550), -220 / 2200, 0.0]          # Gewinn €: −1 (Gebühr), +100, −220, 0
    assert v["Depot %"].iloc[-1] == pytest.approx(np.prod([1 + x for x in r]) - 1)
    # Ergebnis €: −1, +99, −121, −121 ⇒ Rückgang vom Hoch (99) bis −220 € auf 2101 € netto eingesetzt
    assert v["Rückgang vom Hoch €"].min() == pytest.approx(-220.0)
    assert list(v["Rückgang vom Hoch"]) == pytest.approx([-1 / 1001, 0.0, -220 / 2101, -220 / 2101])   # nach Verkauf
    # Basis bleibt 2101 (höchstes netto eingesetztes Geld), nicht die 121 € nach dem Verkauf
    # ETF-Schatten: 1001 € zu 50 + 1100 € zu 55 = 40,02 Anteile, Verkauf 1980 € zu 55 = 36 ⇒ 4,02 × 55
    assert v["ETF gleiche Käufe €"].iloc[-1] == pytest.approx((1001 / 50 + 1100 / 55 - 1980 / 55) * 55)
    # ETF % = dieselbe Rechnung auf den ETF mit gleichen Käufen: Tag 2 Gewinn (1001/50 + 20) · 55 − 1001 − 1100
    assert v["ETF %"].iloc[-1] == pytest.approx((40.02 * 55 - 2101) / (1001 + 550))
    # ADR: SHEL in USD, 2 Aktien je ADR ⇒ € je Stück = Kurs / EURUSD / 2
    roh = pd.DataFrame({"SHEL": [70.0], "SAP.DE": [200.0], "EURUSD=X": [1.4]})
    k = kurse_je_stueck(roh, ["SHEL", "SAP.DE", "FEHLT"])
    assert list(k.columns) == ["SHEL", "SAP.DE"] and k["SHEL"].iloc[0] == pytest.approx(25.0)


def test_beitrag_gewichte_geldgewichtet():
    """Zwei Titel: A Gewinn +100 € (verkauft), B Verlust −50 € (gehalten). Beiträge summieren zum Depotergebnis,
    Gewichte je Gruppe summieren zu 1, geldgewichtet = Ergebnis / mittleres Kapital."""
    from application.holdings_service import beitrag_je_titel, depot_verlauf, geldgewichtet, gewichte_verlauf, werte_je_titel
    idx = pd.bdate_range("2026-11-02", periods=3)
    kurse = pd.DataFrame({"A": [100.0, 110.0, 110.0], "B": [100.0, 100.0, 95.0]}, index=idx)
    etf = pd.Series(100.0, index=idx)
    tx = [{"datum": "2026-11-02", "ticker": "A", "typ": "kauf", "stueck": 10, "kurs_eur": 100.0},
          {"datum": "2026-11-02", "ticker": "B", "typ": "kauf", "stueck": 10, "kurs_eur": 100.0},
          {"datum": "2026-11-04", "ticker": "A", "typ": "verkauf", "stueck": 10, "kurs_eur": 110.0}]
    werte, fluss = werte_je_titel(tx, kurse)
    b = beitrag_je_titel(werte, fluss)
    assert b.to_dict() == pytest.approx({"A": 100.0, "B": -50.0})
    v = depot_verlauf(tx, kurse, etf)
    assert b.sum() == pytest.approx(v["Depot €"].iloc[-1] - v["Netto investiert €"].iloc[-1])
    w = gewichte_verlauf(werte, {"A": "Tech"})                       # B ohne Gruppe
    assert list(w.columns) == ["Ohne Gruppe", "Tech"] and np.allclose(w.sum(axis=1), 1.0)
    assert w["Tech"].iloc[1] == pytest.approx(1100 / 2100) and w["Tech"].iloc[-1] == 0.0
    # Kapital je Tag: 0 + 2000/2 = 1000, 2000 + 0 = 2000, 2100 − 1100/2 = 1550 ⇒ Mittel 1516,67
    g = geldgewichtet(v)
    assert g["Depot"] == pytest.approx(50 / ((1000 + 2000 + 1550) / 3)) and g["ETF"] == pytest.approx(0.0)

