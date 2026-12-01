"""Forme récente : moyennes exponentielles décalées d'un match (point-in-time)."""
from __future__ import annotations

import numpy as np
import pandas as pd

METRICS = ["gf", "ga", "pts", "sot"]


def _long_format(m: pd.DataFrame) -> pd.DataFrame:
    ftr = m["FTR"].to_numpy()
    h_pts = np.select([ftr == "H", ftr == "D"], [3, 1], 0)
    a_pts = np.select([ftr == "A", ftr == "D"], [3, 1], 0)
    home = pd.DataFrame({"match_id": m["match_id"], "date": m["date"], "team_id": m["home_id"],
                         "is_home": 1, "gf": m["FTHG"], "ga": m["FTAG"],
                         "pts": h_pts, "sot": m["HST"]})
    away = pd.DataFrame({"match_id": m["match_id"], "date": m["date"], "team_id": m["away_id"],
                         "is_home": 0, "gf": m["FTAG"], "ga": m["FTHG"],
                         "pts": a_pts, "sot": m["AST"]})
    return pd.concat([home, away], ignore_index=True)


def compute_form(matches: pd.DataFrame, alpha: float = 0.3) -> pd.DataFrame:
    long = _long_format(matches).sort_values(["team_id", "date", "match_id"]).reset_index(drop=True)

    def ewm_shifted(s: pd.Series) -> pd.Series:
        return s.shift(1).ewm(alpha=alpha, adjust=False).mean()   # shift(1) = passé uniquement

    for c in METRICS:
        long[c] = long[c].astype(float)
        long[f"{c}_ewm"] = long.groupby("team_id")[c].transform(ewm_shifted)
        long[f"{c}_ewm_venue"] = long.groupby(["team_id", "is_home"])[c].transform(ewm_shifted)
    long["n_prior"] = long.groupby("team_id").cumcount()
    long["rest_days"] = long.groupby("team_id")["date"].diff().dt.days

    feats = ([f"{c}_ewm" for c in METRICS] + [f"{c}_ewm_venue" for c in METRICS]
             + ["n_prior", "rest_days"])
    home = long[long["is_home"] == 1][["match_id"] + feats].rename(
        columns={c: f"home_{c}" for c in feats})
    away = long[long["is_home"] == 0][["match_id"] + feats].rename(
        columns={c: f"away_{c}" for c in feats})
    return home.merge(away, on="match_id", validate="one_to_one")
