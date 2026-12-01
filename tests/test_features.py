import numpy as np

from src.features.elo import compute_elo
from src.features.form import compute_form
from src.features.h2h import compute_h2h


def test_elo_first_match_uses_initial_rating(make_df):
    df = make_df([("2020-08-15", "A", "B", 3, 0), ("2020-08-22", "B", "A", 1, 1)])
    e = compute_elo(df).set_index("match_id")
    first = e.iloc[0]
    assert first["elo_home"] == 1500 and first["elo_away"] == 1500
    second = e.iloc[1]                       # B à domicile, A à l'extérieur
    assert second["elo_home"] < 1500 < second["elo_away"]


def test_elo_expected_in_unit_interval(synthetic_matches):
    e = compute_elo(synthetic_matches)
    assert e["elo_exp_home"].between(0, 1).all()


def test_form_uses_only_past(make_df):
    df = make_df([("2020-08-15", "A", "B", 3, 0), ("2020-08-22", "B", "A", 1, 1)])
    f = compute_form(df).set_index("match_id")
    m1, m2 = f.iloc[0], f.iloc[1]
    assert np.isnan(m1["home_pts_ewm"]) and m1["home_n_prior"] == 0
    assert m2["home_pts_ewm"] == 0           # B a pris 0 point au match 1
    assert m2["away_pts_ewm"] == 3           # A a pris 3 points au match 1
    assert m2["home_gf_ewm"] == 0 and m2["away_gf_ewm"] == 3
    assert m2["home_rest_days"] == 7


def test_h2h_counts_from_current_home_perspective(make_df):
    df = make_df([
        ("2020-08-15", "A", "B", 3, 0),
        ("2020-08-22", "B", "A", 1, 1),
        ("2020-08-29", "A", "B", 0, 2),
    ])
    h = compute_h2h(df).set_index("match_id")
    assert h.iloc[0]["h2h_n"] == 0
    third = h.iloc[2]                        # A à domicile ; passé : victoire, nul
    assert third["h2h_n"] == 2
    assert third["h2h_home_wins"] == 1 and third["h2h_draws"] == 1
    assert third["h2h_away_wins"] == 0
    assert third["h2h_gd_avg"] == 1.5
