# Changes and deviations

- Raw coupon CSV spells the column 'passanger'; it is renamed to 'passenger' on load.
- Audit decisions are computed on Train and confirmed on Val only; the test partition is not read before freezing (the full-data audit table is a pre-split description).
- Q3 group-leakage demo uses a 100-tree RF with max_features=0.33 to save time (same model for both procedures).
- Q3 HistGradientBoostingRegressor (optional extra) is included with default hyperparameters (no tuning).
- Q3 Lasso uses precompute=True (Gram matrix; same objective, max_iter=100000, tol=1e-4) and a warm-started coefficient path: without it single fits on the collinear features took up to ~10 min and the first run was interrupted after ~4 h.
- Q4 misleading-importance add-on uses the tuned RF hyperparameters; random columns are generated with seed SEED+700.
