"""Model factory: ridge, RF, CatBoost (headline)."""
from typing import Sequence
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def make_ridge(alpha: float = 1.0) -> Pipeline:
    return Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=alpha))])


def make_rf(n_estimators: int = 500, random_state: int = 0) -> RandomForestRegressor:
    return RandomForestRegressor(
        n_estimators=n_estimators,
        n_jobs=-1,
        random_state=random_state,
        max_features="sqrt",
    )


def make_catboost(cat_features: Sequence[str], **overrides):
    from catboost import CatBoostRegressor
    params = dict(
        iterations=2000,
        depth=6,
        learning_rate=0.05,
        loss_function="RMSE",
        verbose=False,
        random_seed=0,
        cat_features=list(cat_features),
        early_stopping_rounds=100,
    )
    params.update(overrides)
    return CatBoostRegressor(**params)
