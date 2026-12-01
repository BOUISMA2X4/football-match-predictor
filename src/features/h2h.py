"""Confrontations directes (point-in-time) + lissage bayésien."""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd


def compute_h2h(matches: pd.DataFrame, max_meetings: int = 10) -> pd.DataFrame:
    """Pour chaque match : bilan des rencontres PASSÉES, vu de l'équipe à domicile actuelle."""
    hist: dict[tuple[str, str], list[tuple[str, int, int]]] = defaultdict(list)
    rows = []
    df = matches.sort_values(["date", "match_id"])

    for r in df.itertuples(index=False):
        key = tuple(sorted((r.home_id, r.away_id)))
        past = hist[key][-max_meetings:]
        wins = draws = losses = 0
        gd_sum = 0
        for h, hg, ag in past:
            gf, ga = (hg, ag) if h == r.home_id else (ag, hg)
            gd_sum += gf - ga
            if gf > ga:
                wins += 1
            elif gf == ga:
                draws += 1
            else:
                losses += 1
        n = len(past)
        rows.append((r.match_id, n, wins, draws, losses, gd_sum / n if n else np.nan))
        if pd.notna(r.FTHG) and pd.notna(r.FTAG):          # on ajoute APRÈS avoir calculé
            hist[key].append((r.home_id, int(r.FTHG), int(r.FTAG)))

    return pd.DataFrame(rows, columns=["match_id", "h2h_n", "h2h_home_wins", "h2h_draws",
                                       "h2h_away_wins", "h2h_gd_avg"])


def smooth_h2h(successes, n, p_model, k: float = 15.0):
    """p = (n*f + k*p_modèle)/(n + k) avec n*f = nombre de succès observés."""
    return (successes + k * p_model) / (n + k)
