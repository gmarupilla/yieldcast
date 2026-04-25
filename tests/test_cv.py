"""CV splitter + detrender + conformal quantile sanity tests."""
import numpy as np
import pandas as pd
import pytest

from yieldcast.conformal import coverage, mean_width, split_conformal_quantile
from yieldcast.cv import loso_folds, loyo_folds
from yieldcast.detrend import YearDetrender


@pytest.fixture
def df():
    rng = np.random.default_rng(0)
    rows = []
    for state in ["17", "18", "19", "27", "29", "31"]:
        for county in range(50):
            geoid = f"{state}{county:03d}"
            for year in range(2010, 2024):
                rows.append({
                    "GEOID": geoid,
                    "STATEFP": state,
                    "year": year,
                    "yield_buac": 150 + (year - 2010) * 2 + rng.normal(0, 10),
                })
    return pd.DataFrame(rows)


def test_loyo_fold_count(df):
    assert sum(1 for _ in loyo_folds(df)) == 14


def test_loyo_one_year_held_out(df):
    for train, test, k in loyo_folds(df):
        assert df.loc[test, "year"].nunique() == 1
        assert df.loc[test, "year"].iloc[0] == k
        assert k not in df.loc[train, "year"].unique()


def test_loyo_no_row_leak(df):
    for train, test, _ in loyo_folds(df):
        assert (train & test).sum() == 0
        assert (train | test).sum() == len(df)


def test_loso_fold_count(df):
    assert sum(1 for _ in loso_folds(df)) == 6


def test_loso_one_state_held_out(df):
    for train, test, s in loso_folds(df):
        assert df.loc[test, "STATEFP"].nunique() == 1
        assert df.loc[test, "STATEFP"].iloc[0] == s
        assert s not in df.loc[train, "STATEFP"].unique()


def test_loso_no_row_leak(df):
    for train, test, _ in loso_folds(df):
        assert (train & test).sum() == 0
        assert (train | test).sum() == len(df)


def test_detrender_zero_mean_residual_on_train(df):
    train = df["year"] != 2020
    dt = YearDetrender().fit(df.loc[train, "year"].to_numpy(), df.loc[train, "yield_buac"].to_numpy())
    resid_train = dt.transform(df.loc[train, "year"].to_numpy(), df.loc[train, "yield_buac"].to_numpy())
    assert abs(resid_train.mean()) < 1e-6


def test_detrender_does_not_peek(df):
    """Detrender fit on TRAIN years must not depend on TEST year values."""
    train_only = df["year"] != 2020
    test_only = df["year"] == 2020

    dt_train = YearDetrender().fit(
        df.loc[train_only, "year"].to_numpy(),
        df.loc[train_only, "yield_buac"].to_numpy(),
    )

    df_full = df.copy()
    df_full.loc[test_only, "yield_buac"] += 9999
    dt_with_corrupted_test = YearDetrender().fit(
        df_full.loc[train_only, "year"].to_numpy(),
        df_full.loc[train_only, "yield_buac"].to_numpy(),
    )

    a = dt_train.predict(np.array([2015, 2018, 2020, 2023]))
    b = dt_with_corrupted_test.predict(np.array([2015, 2018, 2020, 2023]))
    np.testing.assert_allclose(a, b)


def test_detrender_inverse_round_trip(df):
    dt = YearDetrender().fit(df["year"].to_numpy(), df["yield_buac"].to_numpy())
    r = dt.transform(df["year"].to_numpy(), df["yield_buac"].to_numpy())
    y = dt.inverse_transform(df["year"].to_numpy(), r)
    np.testing.assert_allclose(y, df["yield_buac"].to_numpy())


def test_conformal_quantile_coverage():
    rng = np.random.default_rng(0)
    n = 5000
    y_true = rng.normal(0, 1, n)
    y_pred = np.zeros(n)
    q = split_conformal_quantile(y_true, y_pred, alpha=0.1)
    lo = y_pred - q
    hi = y_pred + q
    cov = coverage(y_true, lo, hi)
    assert 0.88 <= cov <= 0.92, f"coverage {cov} outside [0.88, 0.92]"
    assert mean_width(lo, hi) > 0
