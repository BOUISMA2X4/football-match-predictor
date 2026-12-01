import numpy as np
import pandas as pd
import pytest


def _finish(df: pd.DataFrame) -> pd.DataFrame:
    df["FTR"] = np.where(df["FTHG"] > df["FTAG"], "H",
                         np.where(df["FTHG"] == df["FTAG"], "D", "A"))
    df["match_id"] = (df["league"] + "_" + df["date"].dt.strftime("%Y%m%d")
                      + "_" + df["home_id"] + "_" + df["away_id"])
    return df


@pytest.fixture
def make_df():
    """Construit un petit DataFrame depuis des tuples (date, home, away, hg, ag)."""
    def _make(rows):
        df = pd.DataFrame(rows, columns=["date", "home_id", "away_id", "FTHG", "FTAG"])
        df["date"] = pd.to_datetime(df["date"])
        df["league"] = "T0"
        df["season"] = 2020
        df["HST"] = np.nan
        df["AST"] = np.nan
        return _finish(df)
    return _make


@pytest.fixture
def synthetic_matches():
    """3 saisons, 8 équipes, chaque équipe joue au plus une fois par date."""
    rng = np.random.default_rng(42)
    teams = [f"t{i}" for i in range(8)]
    rows = []
    for season in (2020, 2021, 2022):
        start = pd.Timestamp(year=season, month=8, day=15)
        for rnd in range(30):
            perm = [str(t) for t in rng.permutation(teams)]
            date = start + pd.Timedelta(days=7 * rnd)
            for i in range(0, 8, 2):
                rows.append({
                    "date": date, "league": "T0", "season": season,
                    "home_id": perm[i], "away_id": perm[i + 1],
                    "FTHG": int(rng.poisson(1.4)), "FTAG": int(rng.poisson(1.1)),
                    "HST": float(rng.poisson(4)), "AST": float(rng.poisson(3)),
                })
    return _finish(pd.DataFrame(rows))
