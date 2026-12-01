import numpy as np
import pandas as pd
import pytest

from src.features.market import normalize_odds, pick_market_probs
from src.models.baselines import EloLogitBaseline, FrequencyBaseline, MarketBaseline


def test_normalize_odds_removes_margin():
    probs, margin = normalize_odds(np.array([[2.0, 3.5, 4.0]]))
    assert probs.sum() == pytest.approx(1.0)
    assert margin[0] == pytest.approx(0.5 + 1 / 3.5 + 0.25 - 1)
    assert margin[0] > 0


def test_normalize_odds_invalid_rows_are_nan():
    probs, margin = normalize_odds(np.array([[2.0, 3.5, 4.0], [0.9, 3.0, 4.0],
                                             [np.nan, 3.0, 4.0]]))
    assert np.isfinite(probs[0]).all()
    assert np.isnan(probs[1]).all() and np.isnan(probs[2]).all()
    assert np.isnan(margin[1])


def test_pick_market_probs_uses_fallback_prefix():
    df = pd.DataFrame({
        "PSCH": [2.0, np.nan], "PSCD": [3.5, np.nan], "PSCA": [4.0, np.nan],
        "AvgCH": [9.0, 1.8], "AvgCD": [9.0, 3.6], "AvgCA": [9.0, 4.5]})
    p = pick_market_probs(df, ["PSC", "AvgC"])
    assert p[0, 0] == pytest.approx((1 / 2.0) / (1 / 2.0 + 1 / 3.5 + 1 / 4.0))  # PSC prioritaire
    assert p[1, 0] == pytest.approx((1 / 1.8) / (1 / 1.8 + 1 / 3.6 + 1 / 4.5))  # repli AvgC
    assert pick_market_probs(df, ["XYZ"]).shape == (2, 3)
    assert np.isnan(pick_market_probs(df, ["XYZ"])).all()


def test_frequency_baseline():
    y = np.array([0, 0, 0, 1, 2])
    m = FrequencyBaseline().fit(pd.DataFrame(index=range(5)), y)
    p = m.predict_proba(pd.DataFrame(index=range(3)))
    assert p.shape == (3, 3) and p[0] == pytest.approx([0.6, 0.2, 0.2])


def test_elo_logit_is_monotone_and_normalised():
    rng = np.random.default_rng(0)
    diff = rng.normal(0, 150, 4000)
    p_home = 1 / (1 + np.exp(-diff / 200))
    y = np.where(rng.random(4000) < p_home, 0, np.where(rng.random(4000) < 0.4, 1, 2))
    X = pd.DataFrame({"elo_diff": diff})
    m = EloLogitBaseline().fit(X, y)
    grid = pd.DataFrame({"elo_diff": [-300.0, 0.0, 300.0]})
    p = m.predict_proba(grid)
    assert p.sum(axis=1) == pytest.approx([1, 1, 1])
    assert p[0, 0] < p[1, 0] < p[2, 0]            # plus l'écart Elo est grand, plus H est probable
    assert p[0, 2] > p[2, 2]


def test_elo_logit_handles_missing_class_in_training():
    X = pd.DataFrame({"elo_diff": [-50.0, 0.0, 40.0, 80.0]})
    m = EloLogitBaseline().fit(X, np.array([0, 2, 0, 2]))        # aucun nul
    p = m.predict_proba(X)
    assert p.shape == (4, 3) and np.allclose(p[:, 1], 0.0)


def test_market_baseline_returns_nan_without_odds():
    X = pd.DataFrame({"PSCH": [np.nan], "PSCD": [np.nan], "PSCA": [np.nan]})
    p = MarketBaseline(["PSC"], name="m").fit(X, np.array([0])).predict_proba(X)
    assert np.isnan(p).all()
