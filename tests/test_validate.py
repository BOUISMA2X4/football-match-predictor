import pytest

from src.data.validate import validate


def test_valid_data_passes(synthetic_matches):
    validate(synthetic_matches, today=synthetic_matches["date"].max())


def test_negative_goals_rejected(synthetic_matches):
    df = synthetic_matches.copy()
    df.loc[0, "FTHG"] = -1
    with pytest.raises(ValueError):
        validate(df, today=df["date"].max())


def test_odds_below_one_rejected(synthetic_matches):
    df = synthetic_matches.copy()
    df["B365H"] = 2.0
    df.loc[0, "B365H"] = 0.9
    with pytest.raises(ValueError):
        validate(df, today=df["date"].max())


def test_same_team_twice_same_day_rejected(make_df):
    df = make_df([("2020-08-15", "A", "B", 1, 0), ("2020-08-15", "A", "C", 2, 2)])
    with pytest.raises(ValueError):
        validate(df, today=df["date"].max())


def test_future_date_rejected(make_df):
    df = make_df([("2020-08-15", "A", "B", 1, 0)])
    with pytest.raises(ValueError):
        validate(df, today=pd_ts("2020-01-01"))


def pd_ts(s):
    import pandas as pd
    return pd.Timestamp(s)
