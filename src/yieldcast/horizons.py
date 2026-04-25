"""Forecast horizons (DOY cutoffs) and modeling-window constants."""

HORIZONS = {
    "jun30": 181,
    "jul31": 212,
    "aug15": 227,
}

MODELING_YEARS = range(2010, 2024)
STATE_FIPS = ["17", "18", "19", "27", "29", "31"]
STATE_NAMES = {
    "17": "IL", "18": "IN", "19": "IA",
    "27": "MN", "29": "MO", "31": "NE",
}

GROW_DOY_START = 129
BASELINE_YIELD_YEARS = range(2000, 2012)
