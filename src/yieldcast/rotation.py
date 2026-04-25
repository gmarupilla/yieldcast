"""CDL rotation lag joins."""
import pandas as pd

ROTATION_FEATS = [
    "corn_frac",
    "soy_frac",
    "corn_persistence",
    "corn_to_soy_frac",
    "soy_to_corn_frac",
    "rotation_intensity",
]


def lag_rotation(rotation: pd.DataFrame, lag: int) -> pd.DataFrame:
    """Return rotation table with year shifted by +lag, columns suffixed _lagN.

    A row with year=2014, lag=1 becomes a feature for modeling year 2015.
    """
    out = rotation[["GEOID", "year"] + ROTATION_FEATS].copy()
    out["year"] = out["year"] + lag
    suffix = f"_lag{lag}"
    out = out.rename(columns={c: c + suffix for c in ROTATION_FEATS})
    return out


def build_rotation_features(rotation: pd.DataFrame) -> pd.DataFrame:
    """Wide table keyed (GEOID, year) with lag-1 and lag-2 rotation features."""
    lag1 = lag_rotation(rotation, 1)
    lag2 = lag_rotation(rotation, 2)
    return lag1.merge(lag2, on=["GEOID", "year"], how="outer")
