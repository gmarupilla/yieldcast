"""Feature groups for the modeling table."""

NDVI_FEATS = [
    "peak_ndvi",
    "cum_ndvi_anom",
    "mean_ndvi_anom",
    "min_ndvi_anom",
    "ndvi_slope_30d",
]

WEATHER_FEATS = [
    "cum_precip_anom",
    "min_precip_anom",
    "max_vpd_anom",
    "mean_vpd_anom",
    "min_swvl1_anom",
    "max_tmax_anom",
    "mean_tmax_anom",
    "gdd_to_horizon",
]

ROTATION_FEATS = [
    "corn_frac_lag1",
    "soy_frac_lag1",
    "corn_persistence_lag1",
    "corn_to_soy_frac_lag1",
    "soy_to_corn_frac_lag1",
    "rotation_intensity_lag1",
    "corn_frac_lag2",
    "soy_frac_lag2",
    "corn_persistence_lag2",
    "corn_to_soy_frac_lag2",
    "soy_to_corn_frac_lag2",
    "rotation_intensity_lag2",
]

STATIC_FEATS = [
    "county_baseline_yield",
]

CATEGORICAL_FEATS = ["STATEFP"]

ALL_NUMERIC = NDVI_FEATS + WEATHER_FEATS + ROTATION_FEATS + STATIC_FEATS

ABLATIONS = {
    "full":       NDVI_FEATS + WEATHER_FEATS + ROTATION_FEATS + STATIC_FEATS,
    "no_rot":     NDVI_FEATS + WEATHER_FEATS + STATIC_FEATS,
    "no_weather": NDVI_FEATS + ROTATION_FEATS + STATIC_FEATS,
    "ndvi_only":  NDVI_FEATS + STATIC_FEATS,
}
