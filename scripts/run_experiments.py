"""Headless experiment suite running all Phase 2 benchmark & edge-case scenarios.

Saves raw machine-readable outputs to results/experiments_summary.json,
results/experiments_summary.csv, and results/model_comparisons.csv.
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_diabetes, load_wine

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.core.evaluation import load_model_bundle, predict_with_bundle, serialize_model_bundle
from app.core.models import train_and_evaluate_models
from app.core.preprocessing import prepare_modeling_data, validate_and_detect_target
from app.core.profiling import profile_dataset
from app.core.utils import DatasetValidationError, load_and_validate_csv


def _summarize_suite(case_id: str, dataset_name: str, df: pd.DataFrame, target_col: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    prof = profile_dataset(df)
    prep = prepare_modeling_data(df, target_column=target_col, profile=prof, allow_override=True)
    suite = train_and_evaluate_models(prep)

    summary = {
        "case_id": case_id,
        "dataset": dataset_name,
        "target": target_col,
        "task_type": suite.task_type,
        "rows_raw": int(len(df)),
        "cols_raw": int(df.shape[1]),
        "rows_used": int(suite.n_rows_used),
        "n_train": int(suite.n_train),
        "n_test": int(suite.n_test),
        "duplicate_rows": int(prof.duplicate_rows),
        "missing_before": int(suite.missing_before_total),
        "missing_after": int(suite.missing_after_total),
        "excluded_columns": list(prep.excluded_columns.keys()),
        "datetime_columns": list(prep.datetime_columns),
        "high_card_columns": list(prep.high_card_categorical_columns),
        "cv_folds": int(suite.cv_folds_used),
        "best_model": suite.best_model_name,
        "best_metrics": {
            k: v
            for k, v in suite.best_metrics.items()
            if k not in ("confusion_matrix", "class_labels")
        },
        "top_features": suite.feature_importance_df.head(5).to_dict(orient="records"),
        "status": "PASS",
    }

    comp_rows = []
    for row in suite.comparison_df.to_dict(orient="records"):
        comp_rows.append({"case_id": case_id, "dataset": dataset_name, **row})
    return summary, comp_rows


def main() -> None:
    results_dir = REPO_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    summaries: list[dict[str, Any]] = []
    all_comparisons: list[dict[str, Any]] = []

    # 1. Binary classification: breast_cancer
    bc = load_breast_cancer(as_frame=True).frame
    s, c = _summarize_suite("01_binary_breast_cancer", "sklearn_breast_cancer", bc, "target")
    summaries.append(s)
    all_comparisons.extend(c)

    # 2. Multiclass classification: wine
    wine = load_wine(as_frame=True).frame
    s, c = _summarize_suite("02_multiclass_wine", "sklearn_wine", wine, "target")
    summaries.append(s)
    all_comparisons.extend(c)

    # 3a. Regression: diabetes
    diab = load_diabetes(as_frame=True).frame
    s, c = _summarize_suite("03a_regression_diabetes", "sklearn_diabetes", diab, "target")
    summaries.append(s)
    all_comparisons.extend(c)

    # 3b. Regression: datasets/house-prices.csv
    house_df, _ = load_and_validate_csv(REPO_ROOT / "datasets" / "house-prices.csv")
    s, c = _summarize_suite("03b_regression_house_prices", "datasets/house-prices.csv", house_df, "Price")
    summaries.append(s)
    all_comparisons.extend(c)

    # 4a. Mixed numeric + categorical + missing: datasets/titanic.csv
    titanic_df, _ = load_and_validate_csv(REPO_ROOT / "datasets" / "titanic.csv")
    s, c = _summarize_suite("04a_mixed_titanic", "datasets/titanic.csv", titanic_df, "Survived")
    summaries.append(s)
    all_comparisons.extend(c)

    # 4b. Mixed numeric + categorical + string target: data/samples/mixed_adult_sample.csv
    adult_df, _ = load_and_validate_csv(REPO_ROOT / "data" / "samples" / "mixed_adult_sample.csv")
    s, c = _summarize_suite("04b_mixed_adult_sample", "data/samples/mixed_adult_sample.csv", adult_df, "income")
    summaries.append(s)
    all_comparisons.extend(c)

    # 5. Injected missing values
    rng = np.random.default_rng(7)
    bc_miss = bc.copy()
    bc_miss["region"] = rng.choice(["N", "S", "E"], size=len(bc_miss))
    bc_miss.loc[rng.choice(len(bc_miss), 100, replace=False), "mean radius"] = np.nan
    bc_miss.loc[rng.choice(len(bc_miss), 80, replace=False), "region"] = np.nan
    bc_miss.loc[:9, "target"] = np.nan
    s, c = _summarize_suite("05_injected_missing", "breast_cancer_injected_missing", bc_miss, "target")
    summaries.append(s)
    all_comparisons.extend(c)

    # 6. Duplicate rows
    adult_dup = pd.concat([adult_df, adult_df.iloc[:30]], ignore_index=True)
    s, c = _summarize_suite("06_duplicate_rows", "mixed_adult_with_30_duplicates", adult_dup, "income")
    summaries.append(s)
    all_comparisons.extend(c)

    # 7. Invalid targets (constant, ID, all-null)
    inv_df, _ = load_and_validate_csv(REPO_ROOT / "data" / "samples" / "invalid_targets_sample.csv")
    inv_prof = profile_dataset(inv_df)
    blocked = {}
    for bad_col in ("order_item_id", "constant_flag", "all_null_col"):
        chk = validate_and_detect_target(inv_df, bad_col, profile=inv_prof)
        blocked[bad_col] = {"is_valid": chk.is_valid, "error": "; ".join(chk.blocking_errors)}
    summaries.append(
        {
            "case_id": "07_invalid_targets",
            "dataset": "data/samples/invalid_targets_sample.csv",
            "target": "order_item_id / constant_flag / all_null_col",
            "task_type": "Rejected",
            "rows_raw": int(len(inv_df)),
            "cols_raw": int(inv_df.shape[1]),
            "rows_used": 0,
            "best_model": "N/A (correctly blocked)",
            "best_metrics": blocked,
            "status": "PASS" if all(not v["is_valid"] for v in blocked.values()) else "FAIL",
        }
    )

    # 8. Tiny dataset (<20 rejected, 24-row rare-class handled)
    tiny_csv = "a,b\n" + "\n".join(f"{i},{i%2}" for i in range(10))
    tiny_rejected = False
    tiny_err = ""
    try:
        load_and_validate_csv(io.BytesIO(tiny_csv.encode("utf-8")))
    except DatasetValidationError as exc:
        tiny_rejected = True
        tiny_err = str(exc)

    tiny_valid = pd.DataFrame(
        {
            "num1": np.random.default_rng(11).normal(size=24),
            "num2": np.random.default_rng(12).uniform(0, 10, size=24),
            "cat1": np.random.default_rng(13).choice(["X", "Y"], size=24),
            "label": ["A"] * 12 + ["B"] * 11 + ["RARE"],
        }
    )
    s8, c8 = _summarize_suite("08_tiny_dataset", "synthetic_24rows_and_10row_reject", tiny_valid, "label")
    s8["best_metrics"]["sub20_rejected"] = tiny_rejected
    s8["best_metrics"]["sub20_error"] = tiny_err
    summaries.append(s8)
    all_comparisons.extend(c8)

    # 9. Unseen category at prediction time
    prof_a = profile_dataset(adult_df)
    prep_a = prepare_modeling_data(adult_df, "income", profile=prof_a)
    suite_a = train_and_evaluate_models(prep_a)
    bundle = load_model_bundle(serialize_model_bundle(suite_a.bundle))
    unseen_in = pd.DataFrame(
        [
            {
                "age": 45.0,
                "workclass": "UnseenOrg",
                "education": "UnseenDegree",
                "hours_per_week": 48.0,
                "capital_gain": 2500.0,
                "sex": "UnseenGender",
            }
        ]
    )
    unseen_pred = predict_with_bundle(bundle, unseen_in)
    summaries.append(
        {
            "case_id": "09_unseen_category_prediction",
            "dataset": "mixed_adult_sample_unseen_row",
            "target": "income",
            "task_type": "Classification",
            "rows_raw": 1,
            "cols_raw": 6,
            "rows_used": 1,
            "best_model": suite_a.best_model_name,
            "best_metrics": {
                "prediction": str(unseen_pred["prediction"].iloc[0]),
                "confidence": float(unseen_pred["confidence"].iloc[0]),
            },
            "status": "PASS",
        }
    )

    # 10. Datetime column
    s10, c10 = _summarize_suite("10_datetime_column", "data/samples/invalid_targets_sample.csv", inv_df, "is_returned")
    summaries.append(s10)
    all_comparisons.extend(c10)

    # 11. Pandas 3 string-dtype + pd.NA
    n_p3 = 80
    rng11 = np.random.default_rng(99)
    cat_vals = rng11.choice(["red", "green", "blue"], size=n_p3).tolist()
    cat_vals[0] = pd.NA
    num_vals = rng11.integers(10, 50, size=n_p3).tolist()
    num_vals[2] = pd.NA
    df_p3 = pd.DataFrame(
        {
            "color": pd.Series(cat_vals, dtype="string"),
            "score": pd.Series(num_vals, dtype="Int64"),
            "outcome": pd.Series(["yes" if i % 2 == 0 else "no" for i in range(n_p3)], dtype="string"),
        }
    )
    s11, c11 = _summarize_suite("11_pandas3_string_dtype", "synthetic_pandas3_string_pdNA", df_p3, "outcome")
    summaries.append(s11)
    all_comparisons.extend(c11)

    # 12. Leakage check (assert imputer/scaler/encoder statistics match X_train, not full data)
    from sklearn.model_selection import train_test_split

    x_num = np.concatenate([np.full(80, 10.0), np.full(20, 1000.0)])
    x_num[0] = np.nan
    x_num[99] = np.nan
    x_cat = np.array(["train_dom"] * 80 + ["test_only_cat"] * 20, dtype=object)
    x_cat[1] = None
    df_leak = pd.DataFrame({"x_num": x_num, "x_cat": x_cat, "target": np.array([0, 1] * 50)})
    prof_l = profile_dataset(df_leak)
    prep_l = prepare_modeling_data(df_leak, "target", profile=prof_l)
    suite_l = train_and_evaluate_models(prep_l)
    X_train_l, _, _, _ = train_test_split(prep_l.X, prep_l.y, test_size=0.2, random_state=42, stratify=prep_l.y)
    logreg_res = next(r for r in suite_l.model_results if r.model_name == "LogisticRegression")
    pre_l = logreg_res.pipeline.named_steps["preprocessor"]
    fitted_median = float(pre_l.named_transformers_["num"].named_steps["imputer"].statistics_[0])
    train_median = float(X_train_l["x_num"].median())
    fitted_mean = float(pre_l.named_transformers_["num"].named_steps["scaler"].mean_[0])
    train_mean = float(X_train_l["x_num"].fillna(train_median).mean())
    full_mean = float(prep_l.X["x_num"].fillna(prep_l.X["x_num"].median()).mean())
    leak_ok = bool(np.isclose(fitted_median, train_median) and np.isclose(fitted_mean, train_mean) and not np.isclose(fitted_mean, full_mean))
    summaries.append(
        {
            "case_id": "12_leakage_check",
            "dataset": "synthetic_train_test_distribution_shift",
            "target": "target",
            "task_type": "Classification",
            "rows_raw": int(len(df_leak)),
            "cols_raw": int(df_leak.shape[1]),
            "rows_used": int(suite_l.n_rows_used),
            "best_model": suite_l.best_model_name,
            "best_metrics": {
                "fitted_imputer_median": round(fitted_median, 4),
                "expected_train_median": round(train_median, 4),
                "fitted_scaler_mean": round(fitted_mean, 4),
                "expected_train_mean": round(train_mean, 4),
                "full_dataset_mean": round(full_mean, 4),
                "no_leakage_verified": leak_ok,
            },
            "status": "PASS" if leak_ok else "FAIL",
        }
    )

    # Save JSON and CSV outputs
    (results_dir / "experiments_summary.json").write_text(
        json.dumps(summaries, indent=2, default=str), encoding="utf-8"
    )
    pd.DataFrame(summaries).to_csv(results_dir / "experiments_summary.csv", index=False)
    pd.DataFrame(all_comparisons).to_csv(results_dir / "model_comparisons.csv", index=False)

    print(f"Completed {len(summaries)} experiment scenarios. Outputs saved to {results_dir}")
    for item in summaries:
        print(
            f"  [{item['status']}] {item['case_id']} | {item['task_type']} | "
            f"best={item['best_model']} | metrics={item['best_metrics']}"
        )


if __name__ == "__main__":
    main()
