"""
Shared fixtures for the SOTP Monte-Carlo DCF test suite.

All fixtures are deterministic (seeded RNG) so tests are reproducible.
"""
from __future__ import annotations

import sys

import numpy as np
import pytest

from domain.models import (
    CorporateBridgeConfig,
    DistributionConfig,
    DistributionType,
    RevenueGrowthMode,
    SegmentConfig,
    SimulationConfig,
    TerminalValueMethod,
)


# ── Seiten-Attrappen zurücksetzen ─────────────────────────────────────────

@pytest.fixture(autouse=True)
def _seitenmodul_zuruecksetzen():
    """AppTest-Skripte ersetzen Funktionen direkt am Seitenmodul (pf.rebalance = stub …), monkeypatch reicht dort nicht
    hinein. Ohne Rücksetzen erbte der nächste Test die Attrappe (test_portfolio_page vor test_portfolio_next)."""
    name = "presentation.pages.portfolio"
    vorher = dict(vars(sys.modules[name])) if name in sys.modules else None
    yield
    if name in sys.modules:
        if vorher is None:
            del sys.modules[name]
        else:
            vars(sys.modules[name]).update(vorher)


# ── RNG ───────────────────────────────────────────────────────────────────

@pytest.fixture
def rng() -> np.random.Generator:
    """Deterministic numpy RNG for reproducible tests."""
    return np.random.default_rng(42)


# ── Distribution configs ─────────────────────────────────────────────────

@pytest.fixture
def fixed_config() -> DistributionConfig:
    return DistributionConfig(dist_type=DistributionType.FIXED, fixed_value=0.05)


@pytest.fixture
def normal_config() -> DistributionConfig:
    return DistributionConfig(
        dist_type=DistributionType.NORMAL, mean=0.05, std=0.01,
    )


@pytest.fixture
def lognormal_config() -> DistributionConfig:
    return DistributionConfig(
        dist_type=DistributionType.LOGNORMAL, ln_mu=0.0, ln_sigma=0.1,
    )


@pytest.fixture
def triangular_config() -> DistributionConfig:
    return DistributionConfig(
        dist_type=DistributionType.TRIANGULAR, low=0.02, mode=0.05, high=0.08,
    )


@pytest.fixture
def uniform_config() -> DistributionConfig:
    return DistributionConfig(
        dist_type=DistributionType.UNIFORM, low=0.03, high=0.07,
    )


@pytest.fixture
def pert_config() -> DistributionConfig:
    return DistributionConfig(
        dist_type=DistributionType.PERT, low=0.02, mode=0.05, high=0.09,
    )


# ── Segment configs ──────────────────────────────────────────────────────

@pytest.fixture
def simple_segment() -> SegmentConfig:
    """Deterministic single segment for fast tests."""
    return SegmentConfig(
        name="TestSeg",
        base_revenue=1_000.0,
        forecast_years=5,
    )


@pytest.fixture
def stochastic_segment() -> SegmentConfig:
    """Segment with stochastic revenue growth and WACC."""
    return SegmentConfig(
        name="StochSeg",
        base_revenue=2_000.0,
        forecast_years=5,
        revenue_growth=DistributionConfig(
            dist_type=DistributionType.NORMAL, mean=0.08, std=0.02,
        ),
        wacc=DistributionConfig(
            dist_type=DistributionType.NORMAL, mean=0.10, std=0.01,
        ),
    )


@pytest.fixture
def fade_segment() -> SegmentConfig:
    """Segment using the fade revenue growth model."""
    return SegmentConfig(
        name="FadeSeg",
        base_revenue=1_500.0,
        forecast_years=7,
        revenue_growth_mode=RevenueGrowthMode.FADE,
        fade_speed=0.5,
        revenue_growth=DistributionConfig(
            dist_type=DistributionType.FIXED, fixed_value=0.15,
        ),
        terminal_growth_rate=DistributionConfig(
            dist_type=DistributionType.FIXED, fixed_value=0.02,
        ),
    )


# ── Simulation configs ───────────────────────────────────────────────────

@pytest.fixture
def minimal_sim_config(simple_segment) -> SimulationConfig:
    """Minimal simulation config with one deterministic segment."""
    return SimulationConfig(
        n_simulations=500,
        random_seed=42,
        segments=[simple_segment],
        corporate_bridge=CorporateBridgeConfig(
            annual_corporate_costs=50.0,
            corporate_cost_discount_rate=0.09,
            net_debt=200.0,
            shares_outstanding=100.0,
        ),
    )


@pytest.fixture
def full_sim_config(stochastic_segment, fade_segment) -> SimulationConfig:
    """Multi-segment config with stochastic bridge for integration tests."""
    return SimulationConfig(
        n_simulations=2_000,
        random_seed=123,
        segments=[stochastic_segment, fade_segment],
        corporate_bridge=CorporateBridgeConfig(
            annual_corporate_costs=40.0,
            corporate_cost_discount_rate=0.09,
            net_debt=500.0,
            shares_outstanding=150.0,
            minority_interests=50.0,
            pension_liabilities=80.0,
            non_operating_assets=120.0,
            associate_investments=60.0,
        ),
        mid_year_convention=True,
    )




# ── Test-Vault fürs Pult (web/) ─────────────────────────────────────────────

def _bewertung(ordner, datei: str, firma: str, stichtag: str, p50: float, kurs: float, bilanz: str = "") -> None:
    import json
    (ordner / datei).write_text(json.dumps({
        "saved_at": stichtag + "T12:00:00",
        "metadata": {"company": firma, "stichtag": stichtag, "bilanzstichtag": bilanz, "stand": f"Stand {stichtag}",
                     "report_currency": "EUR", "kurs_bei_recherche": kurs},
        "ergebnis": {"preis_je_aktie": {"p5": p50 * 0.7, "p50": p50, "p95": p50 * 1.4, "mean": p50},
                     "szenarien": {"basis": {"p50": p50}, "zeilen": [
                         {"name": "WACC +1 pp", "p5": 1.0, "p50": p50 - 2, "p95": 3.0, "delta": -2.0}]}},
    }), encoding="utf-8")


def _vault(tmp_path, monkeypatch, mit_journal: bool):
    import json
    bew = tmp_path / "bewertungen"
    research = tmp_path / "research"
    (research / "Firmen").mkdir(parents=True)
    bew.mkdir()
    _bewertung(bew, "A_2026-08-01.json", "A AG", "2026-08-01", 11.0, 9.0, "2026-06-30")
    _bewertung(bew, "A_2026-11-01.json", "A AG", "2026-11-01", 12.0, 10.0, "2026-06-30")
    _bewertung(bew, "RHM_2026-11-20.json", "Rheinmetall AG", "2026-11-20", 2000.0, 1500.0, "2026-09-30")
    depot = tmp_path / "depot.json"
    depot.write_text(json.dumps({
        "bewertungen_ordner": str(bew), "cash_eur": 1000.0, "transaktionen": [],
        "positionen": [{"firma": "A AG", "ticker": "A", "stueck": 2.0, "datei": ""},
                       {"firma": "C AG", "ticker": "C", "stueck": 1.0, "datei": ""},
                       {"firma": "Rheinmetall AG", "ticker": "RHM.DE", "stueck": 0.0, "datei": ""}]}),
        encoding="utf-8")
    (research / "termine.csv").write_text(
        "ticker;datum;ereignis;aktion;status\n"
        "A;2026-11-05;Q3 Zahlen;Segmente nachziehen;offen\n"
        "A;2026-12-15;HV;;offen\n"
        "A;2027-01-05;Q4 Zahlen;;offen\n"
        "C;2026-12-14;Q3 Zahlen;;erledigt\n"
        "RHM.DE;2026-12-30;Q4 Zahlen;;offen\n", encoding="utf-8")
    (research / "Firmen" / "A.md").write_text(
        "# A AG\n\n## These\nA verdient mit Pumpen gutes Geld. Zweiter Satz.\n_Entwurf_\n\n"
        "## Entscheidungslog\n- 01.11. Bewertung angehoben\n- 05.11. Q3 geprüft\n\n## Sonstiges\nx\n", encoding="utf-8")
    (bew / "annahmen_register.csv").write_text(
        "firma,datum,stand,datei,kurs,p5,p50,p95,seg,bereich,feld,verteilung,lo,mode,hi,sigma,text,notiz\n"
        "A AG,2026-11-01,s,A_2026-11-01.json,10,8,12,16,0,Segment,s0_rg,pert,0.02,0.05,0.08,,Wachstum,\n"
        "A AG,2026-08-01,s,A_2026-08-01.json,9,8,11,15,0,Segment,s0_rg,pert,0.01,0.04,0.07,,Wachstum alt,\n",
        encoding="utf-8")
    if mit_journal:
        (tmp_path / "depot_journal.csv").write_text(
            "datum;firma;ticker;kurs_eur;p50_eur;rendite_pa;vorsprung_pa;ist_w;ziel_w;order_eur;etf_kurs;kappa;k;band;gebuehr\n"
            "2026-12-01;A AG;A;8.0;12.0;0.10;0.02;0.01;0.02;0;100;0.01;0.14;0.05;1\n"
            "2026-12-11;A AG;A;10.0;12.0;0.12;0.03;0.02;0.05;30;100;0.01;0.14;0.05;1\n"
            "2026-12-11;C AG;C;20.0;25.0;0.08;0.01;0.02;0.01;-10;100;0.01;0.14;0.05;1\n"
            "2026-12-11;X AG;X;5.0;6.0;0.05;0.00;0.00;0.00;0;100;0.01;0.14;0.05;1\n", encoding="utf-8")
    monkeypatch.setenv("SOTP_DEPOT", str(depot))
    monkeypatch.setenv("SOTP_RESEARCH", str(research))
    monkeypatch.setenv("SOTP_BEWERTUNGEN", str(bew))
    return tmp_path


@pytest.fixture
def vault(tmp_path, monkeypatch):
    """Depot A (2 Stück, 2 Bewertungen, Dossier, Register), C (1 Stück, keine Bewertung), RHM.DE (Beobachtung);
    Journal mit Lauf 01.12. und 11.12. (dort auch die verkaufte X AG); termine.csv."""
    return _vault(tmp_path, monkeypatch, mit_journal=True)


@pytest.fixture
def vault_ohne_journal(tmp_path, monkeypatch):
    return _vault(tmp_path, monkeypatch, mit_journal=False)
