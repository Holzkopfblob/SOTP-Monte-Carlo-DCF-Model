"""Research-Kit: Quartal rollen (Zeitverschiebung des Fade-Pfads), Plan-Check, Aktualisierung mit Überleitung."""
import math

import pytest

from application.research_kit import (
    FEST, NORM, PERT, build_config, d, fade_start, plan_check, roll_quarter, segment, set_, state_of, update_config,
)
from application.scenario_service import apply_ops

LAM = 0.45


def _cfg(g1=70.0, tvg=3.0, rev=1000.0):
    g0 = fade_start(g1, tvg, LAM)
    seg = segment(0, "A", rev, 10, LAM, (PERT, g0 - 20, g0, g0 + 20), (FEST, 30.0), (FEST, 30.0), (FEST, 1.0),
                  (FEST, 1.0), (FEST, 20.0), (FEST, 20.0), (FEST, 2.0), (FEST, 2.0), (FEST, 10.0), (FEST, 10.0),
                  (NORM, 9.0, 0.5), (PERT, 2.5, tvg, 3.5))
    bridge = {**d("bridge_cc", FEST, 0.0), **d("bridge_cd", FEST, 9.0), **d("bridge_nd", FEST, 0.0),
              **d("bridge_sh", FEST, 100.0), "setup_ext_bridge": True}
    return build_config(company="Test AG", ccy="EUR", kurs=10.0, stichtag="2026-11-01", stand="t", basis="LTM",
                        bilanz="2026-09-30", segments=[seg], bridge=bridge, corr={}, quellen={}, qv={}, szenarien=[], kd=(0.0, 25.0))


def _g(cfg, t):
    s = cfg["ui_state"]["segments"][0]
    g0, gt = s["s0_rg_pert_mo"], s["s0_tvg_pert_mo"]
    return gt + (g0 - gt) * math.exp(-LAM * t)


def test_roll_quarter_ist_zeitverschiebung():
    old = _cfg()
    name, ops = roll_quarter(old)
    st, _ = apply_ops(state_of(old), ops)
    new_g0 = st["s0_rg_pert_mo"]
    gt = old["ui_state"]["segments"][0]["s0_tvg_pert_mo"]
    for t in (1, 2, 5):                                   # g'(t) = g(t + ¼), bis auf Rundung des Δ auf 0,1
        assert gt + (new_g0 - gt) * math.exp(-LAM * t) == pytest.approx(_g(old, t + 0.25), abs=0.05)
    assert st["s0_rg_pert_hi"] - st["s0_rg_pert_lo"] == pytest.approx(40.0)   # Form der Verteilung bleibt
    assert "70→63 %" in name


def test_plan_check_null_bei_basis_auf_plan():
    old = _cfg(g1=70.0)
    exp_ = 1000.0 * 1.70 ** 0.25
    (_, bo, ex, bn, dv), = plan_check(old, [1000.0], [exp_])
    assert ex == pytest.approx(exp_) and dv == pytest.approx(0.0)


def test_update_config_schreibt_ueberleitung_und_metadaten():
    old = _cfg()
    cfg = update_config(old, [("b) Basis", set_(seg_0_basrev=1200.0))], stichtag="2026-11-18", kurs=11.0,
                        stand="nach Q3", quellen={"seg_0_basrev": "neu"})
    assert cfg["ui_state"]["segments"][0]["seg_0_basrev"] == 1200.0
    assert cfg["ueberleitung"][0]["von"] == "2026-11-01" and cfg["metadata"]["kurs_bei_recherche"] == 11.0
    assert old["ui_state"]["segments"][0]["seg_0_basrev"] == 1000.0           # alte Version unverändert


@pytest.mark.parametrize("stichtag, metadata", [("2026-10-31", {}), ("2026-11-18", {"bilanz": "2026-09-30"})])
def test_update_config_lehnt_falsche_metadaten_ab(stichtag, metadata):
    with pytest.raises(ValueError):
        update_config(_cfg(), [], stichtag=stichtag, kurs=11.0, stand="x", metadata=metadata)


def test_evaluate_reicht_ist_fcff_an_c11(capsys):
    from application.research_kit import evaluate
    cfg = evaluate(_cfg(), 10.0, ist_fcff=1.0, rdcf=[("WACC", None, -2.0, 2.0)])
    c11 = [z for z in capsys.readouterr().out.splitlines() if " C11 " in z]
    assert cfg["metadata"]["ist_fcff_jahr1"] == 1.0
    assert c11 and "vs. Ist" in c11[0] and "eintragen" not in c11[0]


def test_ui_check_ohne_streamlit_gleich_pult(tmp_path, monkeypatch):
    """ui_check rechnet über denselben Weg wie die Firmenseite des Pults und braucht kein Streamlit."""
    import json as _json
    import sys as _sys
    from pathlib import Path as _P

    import numpy as _np

    from application import research_kit
    from web import daten
    cfg = _json.loads(_P("examples/airbus_sotp_config.json").read_text(encoding="utf-8"))
    cfg["simulation"]["n_simulations"] = cfg["ui_state"]["setup"]["setup_n_sim"] = 2000
    p = tmp_path / "airbus.json"
    p.write_text(_json.dumps(cfg), encoding="utf-8")
    monkeypatch.setitem(_sys.modules, "streamlit", None)   # Import von streamlit schlägt fehl
    monkeypatch.setitem(_sys.modules, "streamlit.testing.v1", None)
    erwartet = float(_np.median(daten.simuliere(str(p), p.stat().st_mtime).price_per_share))
    assert research_kit.ui_check(p) == erwartet


def _seg_args():
    return (0, "S", 1000, 5, 0.5, (FEST, 5), (FEST, 20), (FEST, 20), (FEST, 4), (FEST, 4), (FEST, 25), (FEST, 25))


def test_segment_schreibt_neue_kuerzel():
    s = segment(*_seg_args(), None, None, None, None, (FEST, 8), (FEST, 2), cpr=(FEST, 0.8), ronic=(FEST, 12))
    assert "s0_cpr_dtype" in s and "s0_ronic_dtype" in s and "s0_dcx_dtype" in s and "s0_cx_dtype" not in s
    assert s["s0_dcx_fixed"] == 0.0 and "s0_nwc_dtype" not in s


def test_segment_mischform_ist_fehler():
    with pytest.raises(ValueError):
        segment(*_seg_args(), (FEST, 6), None, None, None, (FEST, 8), (FEST, 2), cpr=(FEST, 0.8))


def test_segment_alt_unveraendert_und_szenario_kapitalbedarf():
    from application.research_kit import standard_szenarien
    alt = segment(*_seg_args(), (FEST, 6), (FEST, 6), (FEST, 2), (FEST, 2), (FEST, 8), (FEST, 2))
    assert "s0_cx_dtype" in alt and "s0_cpr_dtype" not in alt
    assert len(standard_szenarien(1)) == 4
    n = standard_szenarien(1, cpr=True)
    assert n[-1] == ("Kapitalbedarf +25 %", [{"muster": "s*_cpr", "op": "*", "wert": 1.25}])


def test_segment_dcx_t_schreibt_endwert():
    s = segment(*_seg_args(), None, None, None, None, (FEST, 8), (FEST, 2), cpr=(FEST, 0.8), ronic=(FEST, 12),
                dcx=(FEST, 1.0), dcx_t=(FEST, 0.5))
    assert s["s0_dcx_term_dtype"] == FEST and s["s0_dcx_term_fixed"] == 0.5
    assert "s0_dcx_term_dtype" not in segment(*_seg_args(), None, None, None, None, (FEST, 8), (FEST, 2),
                                             cpr=(FEST, 0.8), ronic=(FEST, 12))
