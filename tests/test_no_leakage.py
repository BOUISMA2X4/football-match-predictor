"""Test anti-fuite : modifier le FUTUR ne doit jamais changer les features du PASSÉ."""
import pandas as pd
from pandas.testing import assert_frame_equal

from src.features.build import build_features


def test_features_do_not_depend_on_future(synthetic_matches):
    df = synthetic_matches
    dates = sorted(df["date"].unique())
    cutoff = pd.Timestamp(dates[-6])

    altered = df.copy()
    future = altered["date"] >= cutoff
    altered.loc[future, "FTHG"] = altered.loc[future, "FTHG"] + 3
    altered.loc[future, "FTAG"] = 0
    altered.loc[future, "FTR"] = "H"

    a = build_features(df)
    b = build_features(altered)

    # 1) le passé est strictement identique
    past_a = a[a["date"] < cutoff].reset_index(drop=True)
    past_b = b[b["date"] < cutoff].reset_index(drop=True)
    assert_frame_equal(past_a, past_b)

    # 2) les matchs du jour du cutoff : features (pré-match) identiques aussi
    same_day_a = a[a["date"] == cutoff].reset_index(drop=True)
    same_day_b = b[b["date"] == cutoff].reset_index(drop=True)
    feature_cols = [c for c in a.columns if c not in ("FTHG", "FTAG", "FTR", "y")]
    assert_frame_equal(same_day_a[feature_cols], same_day_b[feature_cols])

    # 3) le test n'est pas vide : les matchs APRÈS le cutoff, eux, ont bien changé
    later_a = a[a["date"] > cutoff]
    later_b = b[b["date"] > cutoff]
    assert not later_a["elo_home"].reset_index(drop=True).equals(
        later_b["elo_home"].reset_index(drop=True))
