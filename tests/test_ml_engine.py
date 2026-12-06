"""End-to-end ML engine tests covering all 12 Phase 2 test cases plus leakage & UI."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_breast_cancer, load_diabetes, load_wine
from streamlit.testing.v1 import AppTest

from app.core.evaluation import (
    load_model_bundle,
    predict_with_bundle,
    serialize_model_bundle,
)
from app.core.models import train_and_evaluate_models
from app.core.preprocessing import prepare_modeling_data, validate_and_detect_target
from app.core.profiling import profile_dataset
from app.core.utils import load_and_validate_csv

REPO_ROOT = Path(__file__).resolve().parent.parent


def _run_df_pipeline(df: pd.DataFrame, target_col: str, task_override: str | None = None):
    prof = profile_dataset(df)
    prep = prepare_modeling_data(
        df, target_column=target_col, profile=prof, task_override=task_override, allow_override=True
    )
    return prof, prep, train_and_evaluate_models(prep)


def test_case_01_binary_classification_breast_cancer():
    ds = load_breast_cancer(as_frame=True)
    df = ds.frame
    _, _, suite = _run_df_pipeline(df, "target")
    assert suite.task_type == "Classification"
    assert suite.best_metrics["f1_weighted"] > 0.90
    assert suite.best_metrics["accuracy"] > 0.90
    assert suite.cv_folds_used == 5
    assert "LogisticRegression" in set(suite.comparison_df["model"])
    assert "SVC" in set(suite.comparison_df["model"])
    assert not suite.feature_importance_df.empty


def test_case_02_multiclass_wine():
    ds = load_wine(as_frame=True)
    df = ds.frame
    _, _, suite = _run_df_pipeline(df, "target")
    assert suite.task_type == "Classification"
    assert suite.best_metrics["n_classes"] == 3
    assert "f1_macro" in suite.best_metrics
    assert suite.best_metrics["f1_weighted"] > 0.90
    assert len(suite.best_metrics["confusion_matrix"]) == 3


def test_case_03_regression_diabetes_and_house_prices():
    ds = load_diabetes(as_frame=True)
    _, _, suite_diab = _run_df_pipeline(ds.frame, "target")
    assert suite_diab.task_type == "Regression"
    assert suite_diab.best_metrics["rmse"] > 0
    assert suite_diab.best_metrics["mae"] > 0
    assert "r2" in suite_diab.best_metrics
    assert not suite_diab.feature_importance_df.empty

    house_df, _ = load_and_validate_csv(REPO_ROOT / "datasets" / "house-prices.csv")
    _, prep_h, suite_h = _run_df_pipeline(house_df, "Price")
    assert "Home" in prep_h.excluded_columns
    assert suite_h.best_metrics["r2"] > 0.70
    assert "XGBoost" not in " ".join(suite_h.recommendations)


def test_case_04_mixed_numeric_categorical_titanic_and_adult():
    titanic_df, _ = load_and_validate_csv(REPO_ROOT / "datasets" / "titanic.csv")
    _, prep_t, suite_t = _run_df_pipeline(titanic_df, "Survived")
    assert suite_t.n_rows_used == 891  # No feature-missing rows dropped
    assert suite_t.missing_before_total == 866
    assert suite_t.missing_after_total == 0
    assert suite_t.best_metrics["accuracy"] > 0.75
    assert "PassengerId" in prep_t.excluded_columns
    assert "Name" in prep_t.excluded_columns

    adult_df, _ = load_and_validate_csv(REPO_ROOT / "data" / "samples" / "mixed_adult_sample.csv")
    _, _, suite_a = _run_df_pipeline(adult_df, "income")
    assert suite_a.task_type == "Classification"
    assert set(suite_a.label_encoder.classes_) == {"<=50K", ">50K"}
    preds = predict_with_bundle(suite_a.bundle, adult_df.head(5))
    assert set(preds["prediction"]).issubset({"<=50K", ">50K"})


def test_case_05_injected_missing_values():
    rng = np.random.default_rng(7)
    ds = load_breast_cancer(as_frame=True)
    df = ds.frame.copy()
    df["cat_group"] = rng.choice(["alpha", "beta", "gamma"], size=len(df))
    # Inject ~20% missing in two features and 10 missing targets
    df.loc[rng.choice(len(df), 100, replace=False), "mean radius"] = np.nan
    df.loc[rng.choice(len(df), 80, replace=False), "cat_group"] = np.nan
    df.loc[:9, "target"] = np.nan

    _, prep, suite = _run_df_pipeline(df, "target")
    assert prep.rows_dropped_missing_target == 10
    assert suite.n_rows_used == len(df) - 10
    assert suite.missing_before_total >= 150
    assert suite.missing_after_total == 0
    assert (suite.comparison_df["status"] == "ok").all()


def test_case_06_duplicate_rows():
    adult_df, _ = load_and_validate_csv(REPO_ROOT / "data" / "samples" / "mixed_adult_sample.csv")
    dup_df = pd.concat([adult_df, adult_df.iloc[:25]], ignore_index=True)
    prof = profile_dataset(dup_df)
    assert prof.duplicate_rows >= 25
    assert any("duplicate" in ins.lower() for ins in prof.insights)
    prep = prepare_modeling_data(dup_df, "income", profile=prof)
    suite = train_and_evaluate_models(prep)
    assert suite.n_rows_used == len(dup_df)


def test_case_07_invalid_targets():
    inv_df, _ = load_and_validate_csv(REPO_ROOT / "data" / "samples" / "invalid_targets_sample.csv")
    prof = profile_dataset(inv_df)
    for col in ("order_item_id", "constant_flag", "all_null_col"):
        check = validate_and_detect_target(inv_df, col, profile=prof)
        assert not check.is_valid
        assert check.blocking_errors


def test_case_08_tiny_valid_dataset_and_rare_classes():
    rng = np.random.default_rng(11)
    # 24 rows, includes a 1-sample rare class 'RARE' that should be dropped cleanly
    df = pd.DataFrame(
        {
            "num1": rng.normal(size=24),
            "num2": rng.uniform(0, 10, size=24),
            "cat1": rng.choice(["X", "Y"], size=24),
            "label": ["A"] * 12 + ["B"] * 11 + ["RARE"],
        }
    )
    prof = profile_dataset(df)
    check = validate_and_detect_target(df, "label", profile=prof)
    assert check.is_valid
    assert "RARE" in check.rare_classes_to_drop
    prep = prepare_modeling_data(df, "label", profile=prof)
    assert prep.rows_dropped_rare_classes == 1
    suite = train_and_evaluate_models(prep)
    assert suite.best_model_name is not None


def test_case_09_unseen_category_and_joblib_roundtrip():
    adult_df, _ = load_and_validate_csv(REPO_ROOT / "data" / "samples" / "mixed_adult_sample.csv")
    _, _, suite = _run_df_pipeline(adult_df, "income")

    raw_bytes = serialize_model_bundle(suite.bundle)
    loaded_bundle = load_model_bundle(raw_bytes)

    unseen_rows = pd.DataFrame(
        [
            {
                "age": 42.0,
                "workclass": "OuterSpaceStartup",  # unseen category
                "education": "PhD_Unseen",        # unseen category
                "hours_per_week": 50.0,
                "capital_gain": 5000.0,
                "sex": "NonBinary_Unseen",        # unseen category
            },
            {
                "age": np.nan,                    # missing numeric at inference
                "workclass": np.nan,              # missing categorical at inference
                "education": "Bachelors",
                "hours_per_week": 40.0,
                "capital_gain": 0.0,
                "sex": "Female",
            },
        ]
    )
    preds = predict_with_bundle(loaded_bundle, unseen_rows)
    assert len(preds) == 2
    assert set(preds["prediction"]).issubset({"<=50K", ">50K"})


def test_case_10_datetime_column_expansion_and_inference():
    inv_df, _ = load_and_validate_csv(REPO_ROOT / "data" / "samples" / "invalid_targets_sample.csv")
    prof, prep, suite = _run_df_pipeline(inv_df, "is_returned")
    assert "created_at" in prof.datetime_columns
    assert "created_at" in prep.datetime_columns
    assert {"created_at_year", "created_at_month", "created_at_dayofweek", "created_at_hour"}.issubset(
        set(prep.X.columns)
    )
    assert "created_at" in set(suite.feature_importance_df["feature"]) or len(suite.feature_importance_df) > 0

    new_row = inv_df[["created_at", "amount", "category"]].head(2).copy()
    preds = predict_with_bundle(suite.bundle, new_row)
    assert len(preds) == 2


def test_case_11_pandas3_string_dtypes_and_pd_na():
    rng = np.random.default_rng(99)
    n = 80
    cat_vals = rng.choice(["red", "green", "blue"], size=n).tolist()
    cat_vals[0] = pd.NA
    cat_vals[5] = pd.NA
    num_vals = rng.integers(10, 50, size=n).tolist()
    num_vals[2] = pd.NA
    targets = ["yes" if (i % 2 == 0) else "no" for i in range(n)]

    df = pd.DataFrame(
        {
            "color": pd.Series(cat_vals, dtype="string"),
            "score": pd.Series(num_vals, dtype="Int64"),
            "flag": pd.Series(rng.choice([True, False], size=n), dtype="boolean"),
            "outcome": pd.Series(targets, dtype="string"),
        }
    )
    assert pd.api.types.is_string_dtype(df["color"].dtype)
    assert pd.api.types.is_string_dtype(df["outcome"].dtype)

    _, prep, suite = _run_df_pipeline(df, "outcome")
    assert suite.missing_after_total == 0
    assert set(suite.label_encoder.classes_) == {"no", "yes"}
    assert (suite.comparison_df["status"] == "ok").all()


def test_case_12_no_train_test_data_leakage():
    # Construct deterministic data where train and test have sharply separated distributions.
    # Random split with seed=42 gives a deterministic train/test partition; verify preprocessor
    # statistics inside the fitted pipeline equal X_train stats, NOT full-dataset stats.
    from sklearn.model_selection import train_test_split

    rng = np.random.default_rng(123)
    n = 100
    x_num = np.concatenate([np.full(80, 10.0), np.full(20, 1000.0)])
    # Introduce missing values in both blocks
    x_num[0] = np.nan
    x_num[99] = np.nan
    x_cat = np.array(["train_dom"] * 80 + ["test_only_cat"] * 20, dtype=object)
    x_cat[1] = None
    y = np.array([0, 1] * 50)

    df = pd.DataFrame({"x_num": x_num, "x_cat": x_cat, "target": y})
    prof = profile_dataset(df)
    prep = prepare_modeling_data(df, "target", profile=prof)
    suite = train_and_evaluate_models(prep)

    # Reconstruct exact train split used by train_and_evaluate_models
    X_train, _, _, _ = train_test_split(
        prep.X, prep.y, test_size=0.2, random_state=42, stratify=prep.y
    )

    logreg_res = next(r for r in suite.model_results if r.model_name == "LogisticRegression")
    pre = logreg_res.pipeline.named_steps["preprocessor"]
    num_pipe = pre.named_transformers_["num"]
    cat_pipe = pre.named_transformers_["low_cat"]

    fitted_median = float(num_pipe.named_steps["imputer"].statistics_[0])
    expected_train_median = float(X_train["x_num"].median())
    full_median = float(prep.X["x_num"].median())
    assert np.isclose(fitted_median, expected_train_median)

    fitted_mean = float(num_pipe.named_steps["scaler"].mean_[0])
    expected_train_mean = float(X_train["x_num"].fillna(expected_train_median).mean())
    full_mean = float(prep.X["x_num"].fillna(full_median).mean())
    assert np.isclose(fitted_mean, expected_train_mean)
    assert not np.isclose(fitted_mean, full_mean)

    fitted_cat_mode = cat_pipe.named_steps["imputer"].statistics_[0]
    expected_train_mode = X_train["x_cat"].dropna().mode().iloc[0]
    assert fitted_cat_mode == expected_train_mode

    ohe_cats = set(cat_pipe.named_steps["onehot"].categories_[0].tolist())
    assert ohe_cats == set(X_train["x_cat"].fillna(expected_train_mode).unique().tolist())


def test_large_dataset_sampling_and_svc_skip():
    rng = np.random.default_rng(42)
    n = 21_500
    df = pd.DataFrame(
        {
            "f1": rng.normal(size=n),
            "f2": rng.normal(size=n),
            "cat": rng.choice(["a", "b", "c"], size=n),
            "target": rng.integers(0, 2, size=n),
        }
    )
    _, _, suite = _run_df_pipeline(df, "target")
    assert suite.n_rows_used == 20_000
    svc_row = suite.comparison_df[suite.comparison_df["model"] == "SVC"].iloc[0]
    assert svc_row["status"] == "skipped"


def test_streamlit_app_renders_cleanly():
    at = AppTest.from_file(str(REPO_ROOT / "app" / "main.py"), default_timeout=15).run()
    assert not at.exception
    assert any("Adaptive AI Data Scientist" in t.value for t in at.title)
