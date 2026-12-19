import pandas as pd

from application.holdings_service import ruhende, termin_zaehlt


def test_ruhende():
    depot = {"positionen": [{"ticker": "A", "stueck": 1}, {"ticker": "B", "stueck": 0}, {"ticker": "C"}, {"ticker": "D"},
                            {"ticker": "E"}]}
    zeile = lambda d, t, kurs, ziel=0.0: {"datum": d, "ticker": t, "kurs_eur": kurs, "p50_eur": 100.0, "ziel_w": ziel}  # noqa: E731
    j = pd.DataFrame([zeile("2026-12-01", "E", 200),                                        # älterer Lauf zählt nicht
                      zeile("2026-12-02", "A", 200), zeile("2026-12-02", "B", 131),
                      zeile("2026-12-02", "C", 129), zeile("2026-12-02", "D", 200, 0.01), zeile("2026-12-02", "E", 100)])
    assert ruhende(depot, j) == {"B"}          # A gehalten, C unter 30 %, D mit Zielgewicht
    assert ruhende(depot, j.iloc[:0]) == set()


def test_ruhende_nur_jahresabschluss():
    assert not termin_zaehlt("Q1 GJ 2027", True) and not termin_zaehlt("Q3 GJ 26/27 Trading Update", True)
    assert not termin_zaehlt("Abschluss ContiTech-Verkauf", True)
    assert all(termin_zaehlt(e, True) for e in ("Q4/GJ 2026 + Ausblick 2027", "GJ 2026", "Q4 FY27", "Jahresergebnis 2026"))
    assert termin_zaehlt("Q1 GJ 2027", False)
