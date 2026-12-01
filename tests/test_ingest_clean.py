import pandas as pd

from src.data.clean import parse_dates, slug
from src.data.ingest import season_code


def test_season_code():
    assert season_code(2023) == "2324"
    assert season_code(1999) == "9900"


def test_parse_dates_both_formats():
    d = parse_dates(pd.Series(["19/08/2023", "05/01/18"]))
    assert d.iloc[0] == pd.Timestamp("2023-08-19")
    assert d.iloc[1] == pd.Timestamp("2018-01-05")


def test_slug():
    assert slug("Nott'm Forest") == "nott_m_forest"
    assert slug("Man United") == "man_united"
