"""Loaders for shared flashdry data + per-paper output paths."""
from pathlib import Path
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
VENDORED = REPO / "data" / "vendored"   # snapshot copy with SHA-256 manifest, repro-stable
SHARED = REPO / "data" / "shared"       # symlink fallback for fresh derivation
PROCESSED = REPO / "data" / "processed"


def _resolve(rel: str) -> Path:
    """Prefer vendored snapshot (immutable, hash-locked); fall back to live shared symlink."""
    v = VENDORED / rel
    if v.exists():
        return v
    return SHARED / rel


FEATURE_TABLE = _resolve("processed/feature_table.parquet")
ROTATION = _resolve("processed/cdl_rotation_metrics.parquet")
NASS_CORN = _resolve("raw/nass/county_yields_corn_2000_2023.csv")


def load_feature_table() -> pd.DataFrame:
    df = pd.read_parquet(FEATURE_TABLE)
    df["GEOID"] = df["GEOID"].astype(str).str.zfill(5)
    return df


def load_rotation() -> pd.DataFrame:
    df = pd.read_parquet(ROTATION)
    df["GEOID"] = df["GEOID"].astype(str).str.zfill(5)
    df["year"] = df["year"].astype(int)
    return df


def load_yields_corn() -> pd.DataFrame:
    """Headline corn-grain yield only (ALL PRODUCTION PRACTICES).

    NASS QuickStats publishes three rows per irrigated-state county-year:
      ALL PRODUCTION PRACTICES (headline number, weighted across all acres)
      IRRIGATED                 (irrigated acres only)
      NON-IRRIGATED             (rainfed acres only)
    Including IRRIGATED + NON-IRRIGATED creates cartesian-product duplicates
    on (GEOID, year) that inflate the modeling table for NE/MO counties and
    bias all downstream metrics. Filter strictly.
    """
    df = pd.read_csv(NASS_CORN, usecols=[
        "GEOID", "year", "Value_num", "state_alpha",
        "prodn_practice_desc", "county_code",
    ])
    df = df[df["prodn_practice_desc"] == "ALL PRODUCTION PRACTICES"].copy()
    # Drop NASS "OTHER (COMBINED) COUNTIES" ASD-region pseudo-counties (code=998)
    # which collide on synthetic GEOID across ASDs of the same state.
    df = df[df["county_code"] != 998].copy()
    df = df.drop(columns=["prodn_practice_desc", "county_code"])
    df["GEOID"] = df["GEOID"].astype(str).str.zfill(5)
    df["year"] = df["year"].astype(int)
    df = df.rename(columns={"Value_num": "yield_buac"})
    if df.duplicated(["GEOID", "year"]).any():
        raise ValueError("Unexpected duplicate (GEOID, year) after NASS filters")
    return df


def horizon_table_path(horizon_doy: int) -> Path:
    return PROCESSED / f"modeling_table_doy{horizon_doy}.parquet"


def fold_predictions_path(model: str, cv: str, horizon_doy: int, ablation: str = "full") -> Path:
    return PROCESSED / f"fold_predictions_{model}_{cv}_{horizon_doy}_{ablation}.parquet"


def skill_scores_path() -> Path:
    return PROCESSED / "skill_scores.csv"
