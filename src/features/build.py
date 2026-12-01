"""Assemble les features et écrit data/gold/features.parquet."""
from __future__ import annotations

import pandas as pd

from src.config import data_dir, load_config
from src.features.elo import compute_elo
from src.features.form import compute_form
from src.features.h2h import compute_h2h

DEFAULT_CFG = {
    "elo": {"k": 20.0, "home_adv": 60.0, "init": 1500.0, "season_reg": 0.25},
    "form": {"alpha": 0.3},
    "h2h": {"max_meetings": 10},
}
BASE_COLS = ["match_id", "league", "season", "date", "home_id", "away_id",
             "FTHG", "FTAG", "FTR"]


def build_features(matches: pd.DataFrame, cfg: dict | None = None) -> pd.DataFrame:
    cfg = cfg or DEFAULT_CFG
    base = matches[BASE_COLS].copy()
    out = (base
           .merge(compute_elo(matches, **cfg["elo"]), on="match_id", validate="one_to_one")
           .merge(compute_form(matches, alpha=cfg["form"]["alpha"]),
                  on="match_id", validate="one_to_one")
           .merge(compute_h2h(matches, max_meetings=cfg["h2h"]["max_meetings"]),
                  on="match_id", validate="one_to_one"))
    out["y"] = out["FTR"].map({"H": 0, "D": 1, "A": 2})
    return out.sort_values(["date", "match_id"]).reset_index(drop=True)


def main() -> None:
    user = load_config("features")
    cfg = {k: {**DEFAULT_CFG[k], **user.get(k, {})} for k in DEFAULT_CFG}
    silver = pd.read_parquet(data_dir() / "silver" / "matches.parquet")
    feats = build_features(silver, cfg)
    out = data_dir() / "gold" / "features.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    feats.to_parquet(out, index=False)
    print(f"OK : {feats.shape[0]} lignes, {feats.shape[1]} colonnes -> {out}")


if __name__ == "__main__":
    main()
