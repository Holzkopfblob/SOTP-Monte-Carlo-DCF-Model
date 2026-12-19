"""Migration Mindestkasse: bridge_nd → bridge_nd − X + bridge_mk X, Wert gleich (Spec 2026-12-19, Abschnitt 4.3)."""
import copy

import pytest

from application.research_kit import FEST, NORM, PERT, build_config, d, segment
from scripts.migration_mindestkasse import migriere, pruefe_gleich


def _cfg(nd: dict, ext=True, extra=None):
    seg = segment(0, "A", 1000.0, 5, 0.45, (PERT, 2.0, 5.0, 8.0), (FEST, 30.0), (FEST, 30.0), (FEST, 1.0),
                  (FEST, 1.0), (FEST, 20.0), (FEST, 20.0), (FEST, 2.0), (FEST, 2.0), (FEST, 10.0), (FEST, 10.0),
                  (NORM, 9.0, 0.5), (PERT, 1.5, 2.0, 2.5))
    bridge = {**d("bridge_cc", FEST, 0.0), **d("bridge_cd", FEST, 9.0), **nd, **d("bridge_sh", FEST, 100.0),
              **(extra or {}), "setup_ext_bridge": ext}
    cfg = build_config(company="T", ccy="EUR", kurs=10.0, stichtag="2026-12-01", stand="t", basis="LTM",
                       bilanz="2026-09-30", segments=[seg], bridge=bridge, corr={},
                       quellen={"bridge_nd": "Schulden 3.000 + Mindestkasse 1 Mrd. ≈"}, qv={}, szenarien=[],
                       kd=(1.0, 25.0), n_sim=2000)
    cfg["ui_state"]["setup"]["setup_ext_bridge"] = ext
    return cfg


def test_migriere_fest_gleich():
    alt = _cfg(d("bridge_nd", FEST, 3000.0))
    neu = migriere(alt, 1000.0, "Mindestkasse 1 Mrd. ≈")
    b = neu["ui_state"]["bridge"]
    assert b["bridge_nd_fixed"] == 2000.0 and b["bridge_mk_fixed"] == 1000.0 and b["bridge_mk_dtype"] == FEST
    assert pruefe_gleich(alt, neu)


def test_migriere_pert_gleich():
    alt = _cfg(d("bridge_nd", PERT, 2000.0, 3000.0, 4500.0))
    b = migriere(alt, 1000.0, "x")["ui_state"]["bridge"]
    assert (b["bridge_nd_pert_lo"], b["bridge_nd_pert_mo"], b["bridge_nd_pert_hi"]) == (1000.0, 2000.0, 3500.0)
    assert pruefe_gleich(alt, migriere(alt, 1000.0, "x"))


def test_migriere_normal_gleich():
    alt = _cfg(d("bridge_nd", NORM, 3000.0, 300.0))
    neu = migriere(alt, 1000.0, "x")
    assert neu["ui_state"]["bridge"]["bridge_nd_n_mu"] == 2000.0 and neu["ui_state"]["bridge"]["bridge_nd_n_sig"] == 300.0
    assert pruefe_gleich(alt, neu)


def test_migriere_lognormal_bricht_ab():
    alt = _cfg({"bridge_nd_dtype": "Lognormalverteilung", "bridge_nd_ln_mu": 3000.0, "bridge_nd_ln_sig": 300.0})
    with pytest.raises(ValueError, match="Lognormal"):
        migriere(alt, 1000.0, "x")


def test_altwerte_bei_ext_aus_fallen_auf():
    alt = _cfg(d("bridge_nd", FEST, 3000.0), ext=False, extra=d("bridge_no", FEST, 500.0))
    assert not pruefe_gleich(alt, migriere(alt, 1000.0, "x"))


def test_quellen_aufgeteilt_und_original_unveraendert():
    alt = _cfg(d("bridge_nd", FEST, 3000.0))
    vorher = copy.deepcopy(alt)
    neu = migriere(alt, 1000.0, "Mindestkasse 1 Mrd. ≈")
    assert neu["quellen"]["bridge_mk"].startswith("Mindestkasse 1 Mrd. ≈")
    assert "→ bridge_mk, Migration 2026-12" in neu["quellen"]["bridge_nd"]
    assert alt == vorher
    assert neu["ui_state"]["setup"]["setup_ext_bridge"] is True


def test_schon_migriert_bricht_ab():
    neu = migriere(_cfg(d("bridge_nd", FEST, 3000.0)), 1000.0, "x")
    with pytest.raises(ValueError, match="bridge_mk"):
        migriere(neu, 1000.0, "x")
