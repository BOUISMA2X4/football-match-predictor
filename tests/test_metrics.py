import numpy as np
import pytest

from src.evaluation import metrics as M

UNIFORM = np.full((3, 3), 1 / 3)
Y_ALL = np.array([0, 1, 2])


def test_rps_uniform_known_values():
    # H : (2/3)^2 + (1/3)^2 = 5/9, divisé par 2 -> 5/18 ; D : 1/9 ; A : 5/18
    got = M.rps_per_match(UNIFORM, Y_ALL)
    assert got == pytest.approx([5 / 18, 1 / 9, 5 / 18])


def test_rps_perfect_is_zero():
    p = np.eye(3)
    assert M.rps(p, Y_ALL) == pytest.approx(0.0)


def test_rps_penalises_distance():
    # vrai résultat = H : prédire A avec certitude est pire que prédire D avec certitude
    pred_draw = np.array([[0.0, 1.0, 0.0]])
    pred_away = np.array([[0.0, 0.0, 1.0]])
    y = np.array([0])
    assert M.rps(pred_away, y) > M.rps(pred_draw, y)


def test_log_loss_uniform_is_ln3():
    assert M.log_loss(UNIFORM, Y_ALL) == pytest.approx(np.log(3))


def test_log_loss_clips_zero_probability():
    p = np.array([[0.0, 0.5, 0.5]])
    assert np.isfinite(M.log_loss(p, np.array([0])))


def test_brier_uniform_is_two_thirds():
    assert M.brier(UNIFORM, Y_ALL) == pytest.approx(2 / 3)


def test_accuracy():
    p = np.array([[0.6, 0.3, 0.1], [0.2, 0.5, 0.3], [0.1, 0.2, 0.7], [0.5, 0.3, 0.2]])
    assert M.accuracy(p, np.array([0, 1, 2, 2])) == pytest.approx(0.75)


def test_ece_calibrated_is_small_and_overconfident_is_large():
    rng = np.random.default_rng(0)
    n = 20000
    p = rng.dirichlet([2, 1.5, 2], size=n)
    y_cal = np.array([rng.choice(3, p=row) for row in p])          # tirées selon p : calibré
    assert M.ece(p, y_cal) < 0.03
    sharp = np.tile([0.9, 0.05, 0.05], (n, 1))
    y_bad = rng.integers(0, 3, n)                                   # aléatoire : 90 % est faux
    assert M.ece(sharp, y_bad) > 0.4


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        M.rps(np.array([[0.5, 0.5, 0.5]]), np.array([0]))           # somme != 1
    with pytest.raises(ValueError):
        M.rps(np.array([[np.nan, 0.5, 0.5]]), np.array([0]))
    with pytest.raises(ValueError):
        M.rps(UNIFORM, np.array([0, 1, 3]))


def test_reliability_table_counts():
    p = np.array([[0.1, 0.5, 0.4], [0.9, 0.05, 0.05], [0.95, 0.03, 0.02]])
    t = M.reliability_table(p, np.array([1, 0, 0]), cls=0, n_bins=10)
    assert t["n"].sum() == 3
    top = t[t["bin"] == "0.9-1.0"].iloc[0]
    assert top["n"] == 2 and top["observed"] == 1.0


def test_bootstrap_identical_losses_gives_zero():
    a = np.random.default_rng(1).random(200)
    r = M.paired_bootstrap_diff(a, a, n_boot=200)
    assert r["mean_diff"] == 0 and r["ci_low"] == 0 and r["ci_high"] == 0


def test_bootstrap_detects_clear_difference():
    a = np.full(300, 0.20)
    b = np.full(300, 0.25)
    r = M.paired_bootstrap_diff(a, b, n_boot=200)
    assert r["ci_high"] < 0                                         # A nettement meilleur
