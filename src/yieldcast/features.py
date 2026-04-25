"""Build per-(GEOID, year) modeling table at a given forecast horizon DOY."""
import numpy as np
import pandas as pd

from .data_io import load_feature_table, load_rotation, load_yields_corn
from .horizons import BASELINE_YIELD_YEARS, GROW_DOY_START, MODELING_YEARS
from .rotation import build_rotation_features


def _ndvi_slope_30d(g: pd.DataFrame, horizon_doy: int) -> float:
    sub = g[g["doy"] >= horizon_doy - 30][["doy", "NDVI_mean"]].dropna()
    if len(sub) < 2:
        return np.nan
    x = sub["doy"].to_numpy(dtype=float)
    y = sub["NDVI_mean"].to_numpy(dtype=float)
    if x.std() == 0:
        return np.nan
    return float(np.polyfit(x, y, 1)[0])


def _county_baselines(yields: pd.DataFrame) -> pd.DataFrame:
    base_yrs = list(BASELINE_YIELD_YEARS)
    base = (
        yields[yields["year"].isin(base_yrs)]
        .groupby("GEOID", as_index=False)["yield_buac"]
        .mean()
        .rename(columns={"yield_buac": "county_baseline_yield"})
    )
    return base


def build_horizon_table(horizon_doy: int) -> pd.DataFrame:
    """Aggregate features per (GEOID, year) for a given horizon DOY.

    One row per (GEOID, year) for years in MODELING_YEARS. Joins NDVI/weather
    aggregates, NDVI slope (last 30 d to horizon), GDD, CDL rotation lag-1/lag-2,
    NASS yield label, county baseline, STATEFP.
    """
    ft = load_feature_table()
    ft = ft[(ft["doy"] >= GROW_DOY_START) & (ft["doy"] <= horizon_doy)]
    ft = ft[ft["year"].isin(list(MODELING_YEARS))]

    grp = ft.groupby(["GEOID", "STATEFP", "year"], as_index=False)
    agg = grp.agg(
        peak_ndvi=("NDVI_mean", "max"),
        cum_ndvi_anom=("NDVI_anom_z", "sum"),
        mean_ndvi_anom=("NDVI_anom_z", "mean"),
        min_ndvi_anom=("NDVI_anom_z", "min"),
        cum_precip_anom=("precip_m_30d_anom", "sum"),
        min_precip_anom=("precip_m_90d_anom", "min"),
        max_vpd_anom=("VPD_kPa_60d_anom", "max"),
        mean_vpd_anom=("VPD_kPa_30d_anom", "mean"),
        min_swvl1_anom=("swvl1_90d_anom", "min"),
        max_tmax_anom=("Tmax_K_14d_anom", "max"),
        mean_tmax_anom=("Tmax_K_30d_anom", "mean"),
    )

    gdd_daily = (ft["Tmean_C_7d"] - 10).clip(lower=0)
    gdd = (
        ft.assign(_gdd=gdd_daily)
        .groupby(["GEOID", "year"], as_index=False)["_gdd"].sum()
        .rename(columns={"_gdd": "gdd_to_horizon"})
    )
    agg = agg.merge(gdd, on=["GEOID", "year"], how="left")

    slope = (
        ft.groupby(["GEOID", "year"])
        .apply(lambda g: _ndvi_slope_30d(g, horizon_doy), include_groups=False)
        .rename("ndvi_slope_30d")
        .reset_index()
    )
    agg = agg.merge(slope, on=["GEOID", "year"], how="left")

    rot = build_rotation_features(load_rotation())
    agg = agg.merge(rot, on=["GEOID", "year"], how="left")

    yields = load_yields_corn()
    base = _county_baselines(yields)
    agg = agg.merge(base, on="GEOID", how="left")
    agg = agg.merge(
        yields[["GEOID", "year", "yield_buac", "state_alpha"]],
        on=["GEOID", "year"], how="inner",
    )

    agg["horizon_doy"] = horizon_doy
    return agg
