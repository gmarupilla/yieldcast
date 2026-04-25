# yieldcast

Cross-validation protocol matters more than model choice for in-season county corn yield forecasting — IEEE GRSL submission, May 2026.

571 US Corn Belt counties (IL, IN, IA, MN, MO, NE), 2010–2023. Three forecast horizons (Jun 30, Jul 31, Aug 15). Reports leave-one-year-out (LOYO) **and** leave-one-state-out (LOSO) cross-validation, with two independent buffered-LOSO sensitivities (100 km centroid + county-adjacency-touch), county-cluster bootstrap CI on the gap, fold-pooled R²/NRMSE alongside fold-mean R², and 90% split-conformal prediction intervals.

## Headline

CatBoost, full features, Aug 15:

| Metric | LOYO | LOSO | Gap |
|---|---|---|---|
| R² (fold-mean) | 0.525 ± 0.306 | 0.737 ± 0.106 | +0.21 |
| R² (pooled) | 0.694 | 0.789 | **+0.094** [95% CI +0.083, +0.106] |
| RMSE (bu/ac) | 19.7 | 16.4 | +3.3 [95% CI +2.9, +3.8] |
| NRMSE | 11.6 % | 9.7 % | +2.0 pp |

Two complementary findings:

1. **Fold-mean R² inflates the LOYO-vs-LOSO gap by ~2× via variance partitioning.** The same gap shrinks from 0.21 (fold-mean) to 0.094 (pooled), and the practical RMSE difference is 3.3 bu/ac out of a mean yield of 170 bu/ac. Bootstrap with 2,000 county-cluster resamples: 100% sign-positive at 95% CI.

2. **Even on the honest pooled metric, LOSO > LOYO holds for every (tabular model, horizon) cell.** Per-state LOSO Aug 15 declines smoothly from the Corn Belt heart (IL=0.88) to its irrigation-dominated periphery (NE=0.60) — a 0.28 spread that single-mean LOSO summaries hide.

Robustness:
- Buffered-LOSO at 100 km centroid: 0.737 → 0.714. Adjacency-touch rule: 0.737 → 0.723. LOSO skill is not border autocorrelation.
- Quadratic detrender sensitivity: LOYO/LOSO inversion robust to detrender choice.
- 2-layer LSTM exploratory baseline at this benchmark size (N=6,772): pooled R² ~0.21 under both protocols — no inversion, consistent with deep models underperforming gradient-boosted trees on small tabular datasets. Caveat: the protocol effect documented here is for tabular learners; CNN-RNN/GNN-RNN at adequate training scale should be re-evaluated.
- Conformal 90% interval coverage 0.67–0.75 (sub-nominal under exchangeability violation), worst-fold drops to 0.35–0.50.

## Setup

```bash
python3.10 -m venv .venv
.venv/bin/pip install -e ".[dev]"
```

Shared data is symlinked from a sibling `flashdry/` repo (the JSTARS submission that produced the engineered feature table):

```
data/shared -> ../../flashdry/data
```

If `data/shared/processed/feature_table.parquet` does not resolve, clone flashdry beside this repo.

## Reproduce

```bash
.venv/bin/python scripts/01_build_horizon_tables.py --all
.venv/bin/python scripts/02_baseline_ridge.py
.venv/bin/python scripts/03_train_rf.py
.venv/bin/python scripts/04_train_catboost.py --tune
.venv/bin/python scripts/05_ablation_rotation.py
.venv/bin/python scripts/06_buffered_loso.py
.venv/bin/python scripts/07_conformal.py
.venv/bin/python scripts/08_paper_figures.py --all
.venv/bin/python scripts/09_paper_tables.py
```

## License

MIT (see `LICENSE`).
