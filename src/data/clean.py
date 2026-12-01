"""Nettoyage : CSV bruts -> data/silver/matches.parquet (team_id, dates ISO, validé)."""
from __future__ import annotations

import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.config import ROOT, data_dir
from src.data.columns import ODDS_COLS, STAT_COLS
from src.data.validate import validate

log = logging.getLogger(__name__)

REQUIRED = {"Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"}


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def load_aliases() -> dict[str, str]:
    with open(ROOT / "configs" / "teams.yaml", encoding="utf-8") as f:
        return (yaml.safe_load(f) or {}).get("aliases", {})


def parse_dates(s: pd.Series) -> pd.Series:
    """Gère les formats jj/mm/aaaa et jj/mm/aa."""
    s = s.astype(str).str.strip()
    d = pd.to_datetime(s, format="%d/%m/%Y", errors="coerce")
    return d.fillna(pd.to_datetime(s, format="%d/%m/%y", errors="coerce"))


def read_raw(path: Path, league: str, season: int) -> pd.DataFrame:
    try:
        df = pd.read_csv(path, encoding="utf-8-sig", on_bad_lines="skip")
    except UnicodeDecodeError:
        df = pd.read_csv(path, encoding="latin-1", on_bad_lines="skip")
    df.columns = [str(c).strip() for c in df.columns]
    missing = REQUIRED - set(df.columns)
    if missing:
        raise ValueError(f"{path.name} : colonnes manquantes {missing}")

    df = df.dropna(subset=list(REQUIRED)).copy()
    df["league"] = league
    df["season"] = season
    for c in STAT_COLS + ODDS_COLS:
        if c not in df.columns:
            df[c] = np.nan
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["FTHG"] = pd.to_numeric(df["FTHG"], errors="coerce")
    df["FTAG"] = pd.to_numeric(df["FTAG"], errors="coerce")
    df["HomeTeam"] = df["HomeTeam"].astype(str).str.strip()
    df["AwayTeam"] = df["AwayTeam"].astype(str).str.strip()
    df["date"] = parse_dates(df["Date"])
    df = df.dropna(subset=["date", "FTHG", "FTAG"])
    return df


def build_silver(raw_dir: Path, aliases: dict[str, str]) -> pd.DataFrame:
    frames = []
    for path in sorted(raw_dir.glob("*/*.csv")):
        league = path.parent.name
        code = path.stem.split("_")[1]                     # 'E0_2324' -> '2324'
        yy = int(code[:2])
        season = 2000 + yy if yy < 50 else 1900 + yy
        df = read_raw(path, league, season)
        log.info("%s : %d matchs", path.name, len(df))
        frames.append(df)
    if not frames:
        raise FileNotFoundError(f"Aucun CSV dans {raw_dir}. Lancez d'abord l'ingestion.")

    df = pd.concat(frames, ignore_index=True)
    names = pd.unique(pd.concat([df["HomeTeam"], df["AwayTeam"]]))
    id_map = {n: slug(aliases.get(n, n)) for n in names}
    df["home_id"] = df["HomeTeam"].map(id_map)
    df["away_id"] = df["AwayTeam"].map(id_map)

    df["FTHG"] = df["FTHG"].astype("int64")
    df["FTAG"] = df["FTAG"].astype("int64")
    # FTR recalculé depuis les buts pour garantir la cohérence
    df["FTR"] = np.where(df["FTHG"] > df["FTAG"], "H",
                         np.where(df["FTHG"] == df["FTAG"], "D", "A"))
    df["match_id"] = (df["league"] + "_" + df["date"].dt.strftime("%Y%m%d")
                      + "_" + df["home_id"] + "_" + df["away_id"])

    cols = (["match_id", "league", "season", "date", "home_id", "away_id",
             "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"] + STAT_COLS + ODDS_COLS)
    return df[cols].sort_values(["date", "match_id"]).reset_index(drop=True)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    df = build_silver(data_dir() / "raw", load_aliases())
    validate(df)
    out = data_dir() / "silver" / "matches.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    teams = sorted(set(df["home_id"]) | set(df["away_id"]))
    print(f"\nOK : {len(df)} matchs, {len(teams)} équipes -> {out}")
    print(df.groupby("season").size().to_string())


if __name__ == "__main__":
    main()
