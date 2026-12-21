from scripts.daten_check import branchen_fehler, gruppen_fehler, mindestkasse_hinweis


def _cfg(text, bridge):
    return {"quellen": {"bridge_nd": text}, "ui_state": {"bridge": bridge}}


def test_warnt_bei_mindestkasse_in_bridge_nd_ohne_bridge_mk():
    h = mindestkasse_hinweis("X", _cfg("Schulden − Kasse + Mindestkasse 1 Mrd. ≈", {}))
    assert h is not None and h.startswith("Bewertung X: Mindestkasse in bridge_nd")
    assert mindestkasse_hinweis("X", _cfg("… − Mindestliquidität 9/14/19 Mrd.", {})) is not None


def test_kein_hinweis_mit_bridge_mk_oder_ohne_text():
    mk = {"bridge_mk_dtype": "Fest (Deterministisch)", "bridge_mk_fixed": 1000.0}
    assert mindestkasse_hinweis("X", _cfg("Mindestkasse 1 Mrd.", mk)) is None
    assert mindestkasse_hinweis("X", _cfg("Schulden − Kasse", {})) is None
    null = {"bridge_mk_dtype": "Fest (Deterministisch)", "bridge_mk_fixed": 0.0}
    assert mindestkasse_hinweis("X", _cfg("Mindestkasse 1 Mrd.", null)) is not None


def test_unbekannte_branche_ist_fehler():
    f = branchen_fehler([{"ticker": "A", "branche": "Retail (General)"}, {"ticker": "B", "branche": "Retail (Online)"}])
    assert len(f) == 1 and f[0].startswith("kandidaten.csv B:")


def test_unbekannte_gruppe_ist_fehler():
    f = gruppen_fehler("Depot", [{"ticker": "A", "gruppe": "Konsum Alltag"}, {"ticker": "B", "gruppe": "Konsum"},
                                 {"ticker": "C", "gruppe": ""}])
    assert len(f) == 1 and f[0].startswith("Depot B:")
