# yieldcast

Cross-validation protocol matters more than model choice for in-season county corn yield forecasting — IEEE GRSL submission.

US Corn Belt counties (587 counties × IL, IN, IA, MN, MO, NE), 2010–2023. Three forecast horizons (Jun 30, Jul 31, Aug 15). Reports leave-one-year-out (LOYO) **and** leave-one-state-out (LOSO) cross-validation, with 100 km buffered-LOSO sensitivity and 90% split-conformal prediction intervals.

## Headline

| | Jun 30 | Jul 31 | Aug 15 |
|---|---|---|---|
| CatBoost LOYO R² | 0.318 ± 0.199 | 0.392 ± 0.271 | **0.403 ± 0.258** |
| CatBoost LOSO R² | 0.596 ± 0.218 | 0.671 ± 0.228 | **0.672 ± 0.230** |

**LOSO mean exceeds LOYO mean by 25–30 percentage points across all horizons and all three model classes (ridge, RF, CatBoost).** Per-state LOSO Aug 15 spans IL=0.87 → NE=0.23, exposing irrigation-driven heterogeneity that LOYO hides. Conformal coverage achieves 0.86–0.89 marginal but degrades to 0.37 in worst-shifted folds. Buffered-LOSO at 100 km drops mean R² by only ~2.4 pp, confirming LOSO skill is not border autocorrelation.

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
