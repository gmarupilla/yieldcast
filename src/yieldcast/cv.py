"""Leave-one-year-out, leave-one-state-out, buffered-LOSO splitters."""
from typing import Iterator, Tuple
import numpy as np
import pandas as pd


def loyo_folds(df: pd.DataFrame) -> Iterator[Tuple[np.ndarray, np.ndarray, int]]:
    """Yield (train_mask, test_mask, held_out_year)."""
    for k in sorted(df["year"].unique()):
        train = (df["year"] != k).to_numpy()
        test = (df["year"] == k).to_numpy()
        yield train, test, int(k)


def loso_folds(df: pd.DataFrame) -> Iterator[Tuple[np.ndarray, np.ndarray, str]]:
    """Yield (train_mask, test_mask, held_out_STATEFP)."""
    for s in sorted(df["STATEFP"].unique()):
        train = (df["STATEFP"] != s).to_numpy()
        test = (df["STATEFP"] == s).to_numpy()
        yield train, test, str(s)


def buffered_loso_folds(
    df: pd.DataFrame,
    county_xy: pd.DataFrame,
    buffer_km: float = 100.0,
) -> Iterator[Tuple[np.ndarray, np.ndarray, str]]:
    """LOSO with TRAIN counties dropped if within buffer_km of held-out state border.

    county_xy: DataFrame with columns GEOID, STATEFP, x_km, y_km (planar coords).
    """
    df_xy = df.merge(county_xy[["GEOID", "x_km", "y_km"]], on="GEOID", how="left")
    for s in sorted(df["STATEFP"].unique()):
        test_mask = (df_xy["STATEFP"] == s).to_numpy()
        test_xy = df_xy.loc[test_mask, ["x_km", "y_km"]].drop_duplicates().to_numpy()

        train_xy = df_xy.loc[~test_mask, ["GEOID", "x_km", "y_km"]].drop_duplicates()
        keep_geoids = []
        for _, row in train_xy.iterrows():
            d = np.hypot(test_xy[:, 0] - row["x_km"], test_xy[:, 1] - row["y_km"]).min()
            if d > buffer_km:
                keep_geoids.append(row["GEOID"])
        train_mask = (~test_mask) & df_xy["GEOID"].isin(keep_geoids).to_numpy()
        yield train_mask, test_mask, str(s)
