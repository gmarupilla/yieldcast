"""Within-fold year detrenders. Fit on TRAIN ONLY."""
import numpy as np
from sklearn.linear_model import LinearRegression


class YearDetrender:
    """Linear y ~ year. Default detrender used in main results."""

    def __init__(self) -> None:
        self.model = LinearRegression()

    def fit(self, years: np.ndarray, y: np.ndarray) -> "YearDetrender":
        self.model.fit(np.asarray(years, dtype=float).reshape(-1, 1), np.asarray(y, dtype=float))
        return self

    def predict(self, years: np.ndarray) -> np.ndarray:
        return self.model.predict(np.asarray(years, dtype=float).reshape(-1, 1))

    def transform(self, years: np.ndarray, y: np.ndarray) -> np.ndarray:
        return np.asarray(y, dtype=float) - self.predict(years)

    def inverse_transform(self, years: np.ndarray, y_resid: np.ndarray) -> np.ndarray:
        return np.asarray(y_resid, dtype=float) + self.predict(years)


class PolyYearDetrender:
    """Polynomial y ~ year (degree configurable). Sensitivity check vs. linear."""

    def __init__(self, degree: int = 2) -> None:
        self.degree = degree
        self.coef_ = None

    def fit(self, years, y):
        self.coef_ = np.polyfit(np.asarray(years, dtype=float), np.asarray(y, dtype=float), self.degree)
        return self

    def predict(self, years):
        return np.polyval(self.coef_, np.asarray(years, dtype=float))

    def transform(self, years, y):
        return np.asarray(y, dtype=float) - self.predict(years)

    def inverse_transform(self, years, y_resid):
        return np.asarray(y_resid, dtype=float) + self.predict(years)


class CountyMeanDetrender:
    """Per-(GEOID, year) average yield as the trend baseline. Removes both the
    Corn-Belt-wide trend and per-county climatology in one step.
    """

    def __init__(self) -> None:
        self.county_mean_ = {}
        self.year_mean_ = {}
        self.global_mean_ = 0.0

    def fit(self, geoids, years, y):
        df = {}
        for g, yr, v in zip(geoids, years, y):
            df.setdefault(g, []).append(v)
            df.setdefault(int(yr), []).append(v)
        self.global_mean_ = float(np.mean(y))
        # county
        gdict = {}
        for g, vals in [(k, v) for k, v in df.items() if isinstance(k, str)]:
            gdict[g] = float(np.mean(vals))
        self.county_mean_ = gdict
        return self

    def transform(self, geoids, years, y):
        return np.asarray([
            float(v) - self.county_mean_.get(g, self.global_mean_)
            for g, v in zip(geoids, y)
        ])

    def inverse_transform(self, geoids, years, y_resid):
        return np.asarray([
            float(r) + self.county_mean_.get(g, self.global_mean_)
            for g, r in zip(geoids, y_resid)
        ])
