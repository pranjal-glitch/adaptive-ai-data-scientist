# Phase 2 ML Engine Test Report

**Branch:** `major-project-fixes`  
**Environment:** Python `3.13.5` (`venv`), `pandas==3.0.3`, `scikit-learn==1.8.0`, `streamlit==1.57.0`, `joblib==1.5.3`, `pytest==9.2.0`  
**Verification Commands:**
- `.\venv\Scripts\python.exe -m pytest -v` → **19 passed, 0 failed** (`55.29s`)
- `.\venv\Scripts\python.exe scripts/run_experiments.py` → **14/14 scenarios PASS**

**Raw Result Artifacts:**
- [experiments_summary.json](file:///c:/adaptive-ai-data-scientist/results/experiments_summary.json)
- [experiments_summary.csv](file:///c:/adaptive-ai-data-scientist/results/experiments_summary.csv)
- [model_comparisons.csv](file:///c:/adaptive-ai-data-scientist/results/model_comparisons.csv)

---

## 1. End-to-End Experiment & Edge-Case Matrix (Headless Runner + Pytest)

| # | Test Case | Dataset & Characteristics | Expected Behavior | Actual Observed Output | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | Binary classification (`breast_cancer`) | `sklearn_breast_cancer`: 569 rows × 31 cols, numeric, 0 missing, binary `target` (455 train / 114 test) | Detect binary Classification, run 5-fold CV & all 6 classifiers, select best by weighted F1 | `LogisticRegression` selected: weighted F1 = `0.9825`, accuracy = `0.9825`, 5-fold CV = `0.9780 ± 0.0099`; top feature `worst texture` | **PASS** |
| 2 | Multiclass classification (`wine`) | `sklearn_wine`: 178 rows × 14 cols, numeric, 3 classes (`n_classes=3`), 142 train / 36 test | Detect multiclass Classification, compute weighted + macro metrics & 3×3 confusion matrix | `RandomForestClassifier` selected: accuracy = `1.0000`, weighted F1 = `1.0000`, macro F1 = `1.0000`, 5-fold CV = `0.9793 ± 0.0273` | **PASS** |
| 3a | Regression (`diabetes`) | `sklearn_diabetes`: 442 rows × 11 cols, continuous `target`, 353 train / 89 test | Detect Regression, train all 5 regressors, report MAE/MSE/RMSE/R², select lowest RMSE | `GradientBoostingRegressor` selected: RMSE = `53.8371`, MAE = `44.6033`, MSE = `2898.4367`, R² = `0.4529` | **PASS** |
| 3b | Regression (`house-prices.csv`) | [house-prices.csv](file:///c:/adaptive-ai-data-scientist/datasets/house-prices.csv): 128 rows × 8 cols (`Home` monotonic ID, `Brick`/`Neighborhood` categorical, target `Price`) | Exclude `Home` ID column, one-hot encode `Brick` & `Neighborhood`, select lowest-RMSE model | Excluded `Home`; `LinearRegression` selected: RMSE = `10685.0558`, MAE = `8901.2907`, R² = `0.8063`, 5-fold CV RMSE = `10222.9381` | **PASS** |
| 4a | Mixed numeric + categorical (`titanic.csv`) | [titanic.csv](file:///c:/adaptive-ai-data-scientist/datasets/titanic.csv): 891 rows × 12 cols, 866 missing cells, `PassengerId`/`Name` IDs, `Ticket`/`Cabin` high-card, target `Survived` | Retain all 891 rows (no `dropna()`), exclude `PassengerId` & `Name`, cap `Ticket`/`Cabin` (`max_categories=20`), impute missing values | `rows_used=891` (`712` train / `179` test), `missing_before=866` → `missing_after=0`; `SVC` selected: weighted F1 = `0.8189`, accuracy = `0.8212`, top feature `Sex` | **PASS** |
| 4b | Mixed numeric + categorical (`mixed_adult_sample.csv`) | [mixed_adult_sample.csv](file:///c:/adaptive-ai-data-scientist/data/samples/mixed_adult_sample.csv): 240 rows × 7 cols, 30 missing cells, string target `income` (`<=50K` / `>50K`) | `LabelEncoder` encodes string target only, `inverse_transform` restores original labels on prediction | `SVC` selected: weighted F1 = `0.8750`, accuracy = `0.8750`; predictions returned in `{<=50K, >50K}` | **PASS** |
| 5 | Injected missing values | `breast_cancer` + synthetic categorical `region`: 10 missing targets, 179 missing feature cells (569 raw → 559 used) | Drop only missing-target rows (`10`), keep all `559` remaining rows, impute inside pipeline | `rows_used=559` (`447` train / `112` test), `missing_before=179` → `missing_after=0`, all 6 models `status=ok`, `SVC` weighted F1 = `0.9821` | **PASS** |
| 6 | Duplicate rows | `mixed_adult_sample.csv` + 30 injected duplicate rows (270 rows × 7 cols, 31 exact duplicates detected) | Detect exact duplicate count in profiling and surface insight while training cleanly | `duplicate_rows=31` detected and reported in `profile.insights`; `RandomForestClassifier` selected: weighted F1 = `0.8889` | **PASS** |
| 7 | Invalid targets (`order_item_id`, constant, all-null) | [invalid_targets_sample.csv](file:///c:/adaptive-ai-data-scientist/data/samples/invalid_targets_sample.csv): 60 rows × 7 cols with monotonic `order_item_id`, constant `constant_flag`, all-null `all_null_col` | Reject all three invalid targets with clear blocking messages | All 3 returned `is_valid=False`: ID pattern blocked for `order_item_id`, constant blocked for `constant_flag`, all-null blocked for `all_null_col` | **PASS** |
| 8 | Tiny dataset (`<20` rejection + 24-row rare-class) | (a) 10-row CSV; (b) 24-row dataset with 1-sample rare class `RARE` (`A`=12, `B`=11, `RARE`=1) | (a) Reject `<20` rows clearly; (b) drop 1-sample rare class with message and complete training | (a) Rejected with `"Dataset must have at least 20 rows... (found 10)."`; (b) dropped `RARE` (`rows_used=23`), `DecisionTreeClassifier` weighted F1 = `0.7810` | **PASS** |
| 9 | Unseen category at prediction time + joblib roundtrip | Trained `mixed_adult_sample` bundle serialized via `joblib`, reloaded, tested on unseen `UnseenOrg`/`UnseenDegree`/`UnseenGender` + `NaN`s | `OneHotEncoder(handle_unknown="ignore")` and `SimpleImputer` predict without error; `LabelEncoder` restores string label | Reloaded bundle predicted `>50K` with confidence `0.9441` on unseen-category input and passed missing-value inference test | **PASS** |
| 10 | Datetime column | [invalid_targets_sample.csv](file:///c:/adaptive-ai-data-scientist/data/samples/invalid_targets_sample.csv) (`created_at` timestamps predicting `is_returned`, 60 rows) | Parse `created_at` into `year`, `month`, `dayofweek`, `hour`, drop raw string, map feature importance back to `created_at`, support raw timestamp inference | `created_at` expanded to 4 numeric features; `LogisticRegression` weighted F1 = `1.0000`, `created_at` importance = `0.1497`, inference on raw `created_at` succeeded | **PASS** |
| 11 | String-dtype columns under pandas 3 (`str` + `pd.NA`) | Synthetic 80-row DataFrame using `pandas==3.0.3` `StringDtype` (`"string"`), nullable `Int64`, nullable `boolean`, and `pd.NA` values | `pd.api.types` detects string/numeric/bool dtypes; `sanitize_dataframe_na` prevents `NAType` ambiguity in sklearn | `missing_before=2` → `missing_after=0`; all 6 classifiers `status=ok`, `GradientBoostingClassifier` weighted F1 = `0.6863` | **PASS** |
| 12 | Train/test leakage check | 100-row shifted distribution (`80` rows `x_num=10.0`, `cat='train_dom'`; `20` rows `x_num=1000.0`, `cat='test_only_cat'`) with `NaN`s | Imputer median, scaler mean, and encoder categories inside fitted pipeline must equal `X_train` stats, not full-dataset stats | `fitted_imputer_median=10.0` (`expected_train_median=10.0`), `fitted_scaler_mean=208.0` (`expected_train_mean=208.0` ≠ `full_dataset_mean=198.1`), `no_leakage_verified=True` | **PASS** |

---

## 2. Additional Unit & Integration Coverage (`pytest`)

Verified in [test_validation_and_profiling.py](file:///c:/adaptive-ai-data-scientist/tests/test_validation_and_profiling.py) and [test_ml_engine.py](file:///c:/adaptive-ai-data-scientist/tests/test_ml_engine.py):
- **CSV Validation Guardrails:** Empty files, corrupt UTF-8 bytes, malformed quoted CSVs, `<2` columns, `<20` rows, duplicate column names (detected before pandas header mangling), blank column names, and file-size cap enforcement all raise `DatasetValidationError` with clear user-facing messages.
- **Target Override Warnings:** Regression on `<=10` unique integer values and classification with `>50` classes both set `requires_override=True` with warnings and allow execution only when explicitly overridden.
- **Large Dataset Guardrails:** Tested `21,500`-row dataset → automatically sampled to `20,000` rows for memory safety and skipped `SVC` (`status="skipped"`) above the `10,000`-row cap.
- **Streamlit App Smoke Test:** `AppTest.from_file("app/main.py")` ran with zero exceptions and verified the wired UI entry point renders cleanly.
