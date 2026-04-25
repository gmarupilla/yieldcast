"""W4: LSTM baseline on daily sequences.

Trains a 2-layer LSTM on per-(county, year) sequences of daily NDVI + weather
features from DOY 129 to the forecast horizon. Predicts detrended yield
residual; adds back trend. Reports under both LOYO + LOSO at Aug 15 only
(single horizon to keep training time bounded). The point is not SOTA --
the point is to test whether the LOYO < LOSO inversion documented for
tabular models survives in a deep architecture.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.preprocessing import StandardScaler

from yieldcast.data_io import (
    PROCESSED, fold_predictions_path, horizon_table_path, load_feature_table,
    load_yields_corn, skill_scores_path,
)
from yieldcast.detrend import YearDetrender
from yieldcast.horizons import HORIZONS, MODELING_YEARS
from yieldcast.metrics import aggregate, per_fold_scores
from yieldcast.training import append_skill_row

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Using device: {DEVICE}")

SEQ_FEATS = [
    "NDVI_mean",
    "precip_m_30d_anom",
    "VPD_kPa_30d_anom",
    "swvl1_30d_anom",
    "Tmax_K_30d_anom",
]
DOY_START = 129
SEED = 0


def build_sequences(horizon_doy: int):
    """Return X (N, T, F), y (N,), keys DataFrame with GEOID/STATEFP/year."""
    ft = load_feature_table()
    ft = ft[(ft["doy"] >= DOY_START) & (ft["doy"] <= horizon_doy)]
    ft = ft[ft["year"].isin(list(MODELING_YEARS))]
    ft = ft.sort_values(["GEOID", "year", "doy"])

    yields = load_yields_corn()
    pivot_keys = ft[["GEOID", "STATEFP", "year"]].drop_duplicates()
    keys = pivot_keys.merge(yields[["GEOID", "year", "yield_buac"]], on=["GEOID", "year"], how="inner")
    keys = keys.dropna(subset=["yield_buac"]).reset_index(drop=True)

    T = horizon_doy - DOY_START + 1
    F = len(SEQ_FEATS)
    X = np.zeros((len(keys), T, F), dtype=np.float32)
    y = keys["yield_buac"].to_numpy(dtype=np.float32)

    ft_idx = ft.set_index(["GEOID", "year", "doy"])
    print(f"Building sequences: {len(keys)} rows, T={T}, F={F}")
    for i, row in keys.iterrows():
        g, yr = row["GEOID"], int(row["year"])
        for d_off, doy_val in enumerate(range(DOY_START, horizon_doy + 1)):
            try:
                vals = ft_idx.loc[(g, yr, doy_val), SEQ_FEATS].to_numpy()
                X[i, d_off, :] = vals
            except KeyError:
                pass
    # Imputation: forward-fill along time for any missing values per (sample, feature)
    for f in range(F):
        for n in range(len(keys)):
            col = X[n, :, f]
            if np.isnan(col).any():
                # forward fill
                last = 0.0
                for t in range(T):
                    if np.isnan(col[t]):
                        col[t] = last
                    else:
                        last = col[t]
                X[n, :, f] = col
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return X, y, keys


class LSTMRegressor(nn.Module):
    def __init__(self, n_feat, hidden=64, layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(n_feat, hidden, num_layers=layers,
                            dropout=dropout if layers > 1 else 0.0,
                            batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden, 32), nn.ReLU(), nn.Dropout(dropout), nn.Linear(32, 1),
        )

    def forward(self, x):
        out, (h, _) = self.lstm(x)
        last = out[:, -1, :]
        return self.head(last).squeeze(-1)


def train_eval(X_tr, y_tr_resid, X_te, n_epochs=80, batch=64, lr=1e-3, patience=10):
    torch.manual_seed(SEED)
    sc = StandardScaler()
    X_tr_2d = X_tr.reshape(-1, X_tr.shape[-1])
    sc.fit(X_tr_2d)
    X_tr_s = sc.transform(X_tr_2d).reshape(X_tr.shape).astype(np.float32)
    X_te_s = sc.transform(X_te.reshape(-1, X_te.shape[-1])).reshape(X_te.shape).astype(np.float32)

    Xt = torch.from_numpy(X_tr_s).to(DEVICE)
    yt = torch.from_numpy(y_tr_resid.astype(np.float32)).to(DEVICE)
    Xev = torch.from_numpy(X_te_s).to(DEVICE)

    n = len(Xt)
    val_n = max(1, int(n * 0.15))
    perm = torch.randperm(n, device=DEVICE)
    val_idx, tr_idx = perm[:val_n], perm[val_n:]
    Xtr_t, ytr_t = Xt[tr_idx], yt[tr_idx]
    Xv, yv = Xt[val_idx], yt[val_idx]

    model = LSTMRegressor(n_feat=X_tr.shape[-1]).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    best_v = float("inf")
    best_state = None
    no_improve = 0
    ds = TensorDataset(Xtr_t, ytr_t)
    dl = DataLoader(ds, batch_size=batch, shuffle=True)

    for epoch in range(n_epochs):
        model.train()
        for xb, yb in dl:
            opt.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            v_loss = loss_fn(model(Xv), yv).item()
        if v_loss < best_v - 1e-4:
            best_v = v_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred_te = model(Xev).cpu().numpy()
    return pred_te


def main() -> int:
    horizon_doy = 227  # Aug 15 only
    print(f"Building sequences for DOY {horizon_doy}...")
    t0 = time.time()
    X, y, keys = build_sequences(horizon_doy)
    print(f"  done in {time.time()-t0:.1f}s, X.shape={X.shape}")

    out_path = skill_scores_path()
    pred_rows = []

    for cv_name, fold_col in [("loyo", "year"), ("loso", "STATEFP")]:
        fold_scores = []
        print(f"\n=== LSTM | doy={horizon_doy} | cv={cv_name} ===")
        for fold_id in sorted(keys[fold_col].unique()):
            train_mask = keys[fold_col] != fold_id
            test_mask = keys[fold_col] == fold_id
            Xt, Xv = X[train_mask.values], X[test_mask.values]
            yt, yv = y[train_mask.values], y[test_mask.values]
            yr_t, yr_v = keys.loc[train_mask, "year"].to_numpy(), keys.loc[test_mask, "year"].to_numpy()

            dt = YearDetrender().fit(yr_t, yt)
            yt_resid = dt.transform(yr_t, yt)

            t0 = time.time()
            pred_resid = train_eval(Xt, yt_resid, Xv)
            pred = dt.inverse_transform(yr_v, pred_resid)
            sc = per_fold_scores(yv, pred)
            sc["fold"] = str(fold_id)
            fold_scores.append(sc)
            elapsed = time.time() - t0
            print(f"  fold={fold_id} n_train={len(yt)} n_test={len(yv)} "
                  f"R²={sc['r2']:.3f} RMSE={sc['rmse']:.2f} ({elapsed:.0f}s)")
            for i in range(len(yv)):
                pred_rows.append({
                    "fold": str(fold_id),
                    "GEOID": keys.loc[test_mask, "GEOID"].iloc[i],
                    "STATEFP": keys.loc[test_mask, "STATEFP"].iloc[i],
                    "year": int(keys.loc[test_mask, "year"].iloc[i]),
                    "y_true": float(yv[i]),
                    "y_pred": float(pred[i]),
                })

        agg = aggregate(fold_scores)
        row = {"model": "lstm", "horizon_doy": horizon_doy, "cv": cv_name,
               "ablation": "seq", **agg}
        append_skill_row(out_path, row)
        print(f"AGG R²={agg['r2_mean']:.3f}±{agg['r2_std']:.3f} "
              f"RMSE={agg['rmse_mean']:.2f}±{agg['rmse_std']:.2f}")

    pred_df = pd.DataFrame(pred_rows)
    cv_split = pred_df.copy()
    cv_split["cv"] = cv_split["fold"].apply(lambda f: "loyo" if f.isdigit() else "loso")
    for cv in ("loyo", "loso"):
        sub = cv_split[cv_split.cv == cv].drop(columns=["cv"])
        sub.to_parquet(fold_predictions_path("lstm", cv, horizon_doy, "seq"), index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
