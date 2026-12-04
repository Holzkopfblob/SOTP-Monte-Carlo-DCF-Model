"""Portfolio-Seite: Klick auf „Zielgewichte berechnen“ erreicht rebalance mit allen Eingaben (Regressionstest für den
NameError etf_stueck vom 18.11.2026). Schwere Teile (Simulation, Kurse, Zinsen, Optimierer) sind Attrappen, kein Netz."""
import json

from streamlit.testing.v1 import AppTest


def _page():
    import streamlit as st

    import presentation.pages.portfolio as pf

    def stub_rebalance(positions, valuations, closes, cash, p, **kw):
        raise ValueError(f"stub erreicht: cash={cash} topf={kw.get('verlusttopf_eur')} etf={kw.get('etf_stueck')} "
                         f"ks={[q.get('kaufsteuer_pct') for q in positions]} cz={p.cash_zins} rf={p.rf}")
    pf._bund = lambda: (0.03, "test")
    pf._treasury = lambda: (0.045, "test")
    pf._erp = lambda: (0.0441, "2026-11-01", True)
    pf._simulate_universe = lambda items, mtimes: [{"stichtag": "2026-11-01"} for _ in items]
    pf._simulate = lambda path, mtime: {"stichtag": "2026-11-01"}
    pf._closes = lambda tickers: (None, __import__("datetime").datetime(2026, 12, 2, 14, 30))
    pf.rebalance = stub_rebalance
    pf.render_portfolio(st.container())


def _berechnen(tmp_path, monkeypatch, depot_extra: dict | None = None, **extra) -> list[str]:
    bew = tmp_path / "bewertungen"
    bew.mkdir()
    (bew / "A_2026-11-01.json").write_text(json.dumps(
        {"metadata": {"company": "A AG", "stichtag": "2026-11-01"}, "ergebnis": {"preis_je_aktie": {"p50": 1.0}}}))
    depot = tmp_path / "depot.json"
    depot.write_text(json.dumps({
        "bewertungen_ordner": str(bew), "cash_eur": 1000.0, "verlusttopf_eur": 50.0, "etf_stueck": 2.0,
        **(depot_extra or {}),
        "positionen": [{"firma": "A AG", "ticker": "A", "stueck": 1.0, "datei": "", "einstand_eur": None,
                        "kaufdatum": "", "gruppe": "", "sektor": "", **extra}], "transaktionen": []}))
    monkeypatch.setenv("SOTP_DEPOT", str(depot))
    at = AppTest.from_function(_page, default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    next(b for b in at.button if "Zielgewichte" in b.label).click()
    at.run()
    assert not at.exception, at.exception
    return [e.value for e in at.error]


def test_berechnen_reicht_alle_eingaben_an_rebalance(tmp_path, monkeypatch):
    err = _berechnen(tmp_path, monkeypatch)
    assert any("stub erreicht: cash=1000.0 topf=50.0 etf=2.0 ks=[None]" in e for e in err), err


def test_externe_aenderung_wird_nachgeladen(tmp_path, monkeypatch):
    """Regression 02.12.2026: aufnahme() ergänzte depot.json, die App hielt den alten Stand und „Depot speichern“
    überschrieb die neue Position."""
    import os
    _berechnen(tmp_path, monkeypatch)
    depot = tmp_path / "depot.json"
    d = json.loads(depot.read_text())
    d["positionen"].append({**d["positionen"][0], "firma": "B AG", "ticker": "B", "stueck": 0.0})
    depot.write_text(json.dumps(d))
    st_ = os.stat(depot)
    os.utime(depot, (st_.st_atime, st_.st_mtime + 5))  # mtime-Auflösung des Dateisystems sicher überspringen
    at = AppTest.from_function(_page, default_timeout=60)
    at.run()
    at.session_state.pf_loaded = (str(depot), st_.st_mtime - 5)  # Stand „vor der externen Änderung“
    at.run()
    assert not at.exception, at.exception
    assert [p["ticker"] for p in at.session_state.pf_depot["positionen"]] == ["A", "B"]
    assert any("von außen geändert" in w.value for w in at.warning)
    at.run()
    assert not any("von außen geändert" in w.value for w in at.warning)


def test_annahmen_kopfzeile_meldet_abweichung(tmp_path, monkeypatch):
    _berechnen(tmp_path, monkeypatch)
    at = AppTest.from_function(_page, default_timeout=60)
    at.run()
    assert any("Annahmen: Standard" in c.value for c in at.caption)
    at.slider(key="pf_set_fraction").set_value(0.6).run()
    assert any("Abweichend vom Standard: Kelly 0,60" in c.value for c in at.caption)
    assert not any(w.value.startswith("Ungespeicherte") for w in at.warning)   # Regler sind keine Depot-Änderung
    at.number_input(key="pf_set_rf").set_value(0.05).run()
    assert any("Bund 10 J. 5,00 % (live 3,00 %)" in c.value for c in at.caption)


def test_kaufsteuer_kommt_bei_rebalance_an(tmp_path, monkeypatch):
    """Regression 19.11.2026: die Seite baute Positionen aus fester Spaltenliste, kaufsteuer_pct fiel weg."""
    err = _berechnen(tmp_path, monkeypatch, kaufsteuer_pct=0.4)
    assert any("ks=[0.4]" in e for e in err), err


def test_cash_zins_aus_depot_getrennt_vom_messlatten_zins(tmp_path, monkeypatch):
    """Nutzerentscheid 04.12.2026: Cash verzinst mit dem TR-Satz aus depot.json, die Messlatte mit dem Bund (hier 3 %)."""
    err = _berechnen(tmp_path, monkeypatch, depot_extra={"cash_zins_pa": 0.021})
    assert any("cz=0.021 rf=0.03" in e for e in err), err
