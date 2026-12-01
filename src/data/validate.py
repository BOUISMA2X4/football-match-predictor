"""Validation des données silver : schéma (pandera) + règles de cohérence."""
from __future__ import annotations

import numpy as np
import pandas as pd

try:
    import pandera.pandas as pa
except ImportError:  # anciennes versions de pandera
    import pandera as pa

from src.data.columns import ODDS_COLS


def _build_schema() -> pa.DataFrameSchema:
    columns = {
        "match_id": pa.Column(unique=True, nullable=False),
        "league": pa.Column(nullable=False),
        "season": pa.Column(int, pa.Check.in_range(1990, 2100), coerce=True),
        "date": pa.Column(pa.DateTime, nullable=False, coerce=True),
        "home_id": pa.Column(nullable=False),
        "away_id": pa.Column(nullable=False),
        "FTHG": pa.Column(int, pa.Check.ge(0), coerce=True),
        "FTAG": pa.Column(int, pa.Check.ge(0), coerce=True),
        "FTR": pa.Column(checks=pa.Check.isin(["H", "D", "A"])),
    }
    for c in ODDS_COLS:
        columns[c] = pa.Column(float, pa.Check.gt(1.0), coerce=True,
                               nullable=True, required=False)
    return pa.DataFrameSchema(columns, strict=False)


SCHEMA = _build_schema()


def validate(df: pd.DataFrame, today: pd.Timestamp | None = None) -> pd.DataFrame:
    """Lève ValueError avec la liste des problèmes. Renvoie df si tout est OK."""
    problems: list[str] = []

    try:
        SCHEMA.validate(df, lazy=True)
    except pa.errors.SchemaErrors as exc:
        problems.append("Schéma :\n" + str(exc.failure_cases.head(20)))

    if (df["home_id"] == df["away_id"]).any():
        problems.append("Une équipe joue contre elle-même.")

    today = today if today is not None else pd.Timestamp.today().normalize()
    n_future = int((pd.to_datetime(df["date"]) > today).sum())
    if n_future:
        problems.append(f"{n_future} match(s) avec une date dans le futur.")

    expected = np.where(df["FTHG"] > df["FTAG"], "H",
                        np.where(df["FTHG"] == df["FTAG"], "D", "A"))
    n_bad = int((df["FTR"].to_numpy() != expected).sum())
    if n_bad:
        problems.append(f"{n_bad} résultat(s) FTR incohérent(s) avec les buts.")

    long = pd.concat([
        df[["date", "home_id"]].rename(columns={"home_id": "team"}),
        df[["date", "away_id"]].rename(columns={"away_id": "team"}),
    ])
    n_dup = int(long.duplicated(["date", "team"]).sum())
    if n_dup:
        problems.append(f"{n_dup} équipe(s) avec plusieurs matchs le même jour.")

    if problems:
        raise ValueError("Validation échouée :\n- " + "\n- ".join(problems))
    return df
