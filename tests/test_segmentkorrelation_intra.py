"""Segmentkorrelation muss auch mit Intra-Korrelation wirken (so baut research_kit jede Bewertung)."""
from dataclasses import replace

import numpy as np
import pytest
from scipy.stats import spearmanr

from domain.models import DEFAULT_INTRA_PARAM_CORR, SimulationConfig
from infrastructure.monte_carlo_engine import MonteCarloEngine
import tests.test_fade_korrelation as tfk


def test_segmentkorrelation_wirkt_mit_intra():
    segs = [replace(s, intra_param_correlation=DEFAULT_INTRA_PARAM_CORR) for s in tfk.TestCrossSegmentCorrelation()._two_stochastic_segments()]
    x = MonteCarloEngine(SimulationConfig(n_simulations=16_000, random_seed=1, segments=segs,
                                          segment_correlation=[[1.0, 0.8], [0.8, 1.0]])).run().input_samples
    a, b = (x[f"{s.name} | EBITDA-Marge"] for s in segs)
    assert spearmanr(a, b)[0] == pytest.approx(6 / np.pi * np.arcsin(0.4), abs=0.02)
    # Intra-Struktur bleibt: Marge und WACC im selben Segment wie in der Matrix
    r = np.asarray(DEFAULT_INTRA_PARAM_CORR)[1][6]
    assert spearmanr(a, x[f"{segs[0].name} | WACC"])[0] == pytest.approx(6 / np.pi * np.arcsin(r / 2), abs=0.03)
