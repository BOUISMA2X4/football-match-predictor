"""Elo point-in-time : les ratings renvoyés sont ceux d'AVANT le match."""
from __future__ import annotations

import numpy as np
import pandas as pd


def compute_elo(matches: pd.DataFrame, k: float = 20.0, home_adv: float = 60.0,
                init: float = 1500.0, season_reg: float = 0.25) -> pd.DataFrame:
    df = matches.sort_values(["date", "match_id"]).reset_index(drop=True)
    ratings: dict[str, float] = {}
    rows = []
    current_season = None

    for r in df.itertuples(index=False):
        if r.season != current_season:
            if current_season is not None and season_reg > 0:
                for t, val in ratings.items():          # retour partiel vers la moyenne
                    ratings[t] = val + season_reg * (init - val)
            current_season = r.season

        rh = ratings.get(r.home_id, init)
        ra = ratings.get(r.away_id, init)
        exp_h = 1.0 / (1.0 + 10 ** (-(rh + home_adv - ra) / 400.0))
        rows.append((r.match_id, rh, ra, rh + home_adv - ra, exp_h))

        if r.FTHG > r.FTAG:
            s_h = 1.0
        elif r.FTHG == r.FTAG:
            s_h = 0.5
        else:
            s_h = 0.0
        g = 1.0 + np.log1p(abs(r.FTHG - r.FTAG))
        delta = k * g * (s_h - exp_h)
        ratings[r.home_id] = rh + delta
        ratings[r.away_id] = ra - delta

    return pd.DataFrame(rows, columns=["match_id", "elo_home", "elo_away",
                                       "elo_diff", "elo_exp_home"])
