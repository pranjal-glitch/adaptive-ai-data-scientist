"""Multi-model training, cross-validation, selection, and data-driven recommendations."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from app.core.evaluation import (
    build_model_bundle,
    compute_feature_importance,
    evaluate_classification,
    evaluate_regression,
)
from app.core.preprocessing import PreparedData, build_preprocessor
from app.core.utils import MAX_SVC_ROWS, MAX_TRAIN_ROWS, RANDOM_STATE


@dataclass
class ModelRunResult:
    """Result of training and evaluating one candidate model."""

    model_name: str
    status: str  # "ok" | "skipped" | "failed"
    train_time_sec: float = 0.0
    cv_score: float | None = None
    cv_std: float | None = None
    cv_folds: int = 0
    metrics: dict[str, Any] = field(default_factory=dict)
    pipeline: Any | None = None
    error: str | None = None


@dataclass
class TrainingSuiteResult:
    """Complete outcome of multi-model benchmarking and best-model selection."""

    task_type: str
    target_column: str
    best_model_name: str
    best_pipeline: Any
    best_metrics: dict[str, Any]
    comparison_df: pd.DataFrame
    feature_importance_df: pd.DataFrame
    label_encoder: LabelEncoder | None
    selection_explanation: str
    recommendations: list[str]
    bundle: dict[str, Any]
    n_rows_total_clean: int
    n_rows_used: int
    n_train: int
    n_test: int
    missing_before_total: int
    missing_after_total: int
    cv_folds_used: int
    notes: list[str] = field(default_factory=list)
    model_results: list[ModelRunResult] = field(default_factory=list)


def _get_candidate_specs(task_type: str, n_train: int) -> list[tuple[str, Any, bool]]:
    """Return (model_name, estimator, scale_numeric) tuples for the detected task."""
    knn_k = min(5, max(1, n_train // 3)) if n_train < 15 else 5

    if task_type == "Classification":
        return [
            (
                "LogisticRegression",
                LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
                True,
            ),
            (
                "DecisionTreeClassifier",
                DecisionTreeClassifier(random_state=RANDOM_STATE),
                False,
            ),
            (
                "RandomForestClassifier",
                RandomForestClassifier(
                    n_estimators=100, random_state=RANDOM_STATE, n_jobs=1
                ),
                False,
            ),
            (
                "KNeighborsClassifier",
                KNeighborsClassifier(n_neighbors=knn_k),
                True,
            ),
            (
                "SVC",
                SVC(probability=True, random_state=RANDOM_STATE),
                True,
            ),
            (
                "GradientBoostingClassifier",
                GradientBoostingClassifier(random_state=RANDOM_STATE),
                False,
            ),
        ]

    return [
        ("LinearRegression", LinearRegression(), True),
        ("DecisionTreeRegressor", DecisionTreeRegressor(random_state=RANDOM_STATE), False),
        (
            "RandomForestRegressor",
            RandomForestRegressor(
                n_estimators=100, random_state=RANDOM_STATE, n_jobs=1
            ),
            False,
        ),
        ("KNeighborsRegressor", KNeighborsRegressor(n_neighbors=knn_k), True),
        (
            "GradientBoostingRegressor",
            GradientBoostingRegressor(random_state=RANDOM_STATE),
            False,
        ),
    ]


def _determine_cv_splitter(
    task_type: str,
    y_train: np.ndarray,
    n_train: int,
) -> tuple[Any | None, int, str | None]:
    """Choose a 3-to-5 fold CV splitter when sample and class sizes permit."""
    if n_train < 15:
        return None, 0, f"Skipped k-fold CV because training split has only {n_train} rows (< 15)."

    if task_type == "Classification":
        min_class = int(pd.Series(y_train).value_counts().min())
        if min_class < 3:
            return (
                None,
                0,
                f"Skipped k-fold CV because smallest training class has {min_class} sample(s) (< 3).",
            )
        k = min(3 if n_train > 10_000 else 5, min_class)
        return StratifiedKFold(n_splits=k, shuffle=True, random_state=RANDOM_STATE), k, None

    k = 3 if (n_train < 50 or n_train > 10_000) else 5
    return KFold(n_splits=k, shuffle=True, random_state=RANDOM_STATE), k, None


def _build_selection_explanation(
    task_type: str,
    ranked_df: pd.DataFrame,
    best_result: ModelRunResult,
    n_train: int,
    n_test: int,
    cv_folds: int,
) -> str:
    """Create a plain-language explanation of why the winning model was selected."""
    ok_rows = ranked_df[ranked_df["status"] == "ok"]
    if task_type == "Classification":
        f1_val = best_result.metrics.get("f1_weighted", 0.0)
        acc_val = best_result.metrics.get("accuracy", 0.0)
        msg = (
            f"{best_result.model_name} was selected because it achieved the highest test weighted F1 "
            f"({f1_val:.4f}) and {acc_val:.2%} accuracy across {n_train:,} training / {n_test:,} test rows."
        )
        if len(ok_rows) > 1:
            second = ok_rows.iloc[1]
            msg += (
                f" Runner-up {second['model']} scored {second['f1_weighted']:.4f} weighted F1."
            )
        if cv_folds > 0 and best_result.cv_score is not None:
            msg += (
                f" In {cv_folds}-fold cross-validation on the training split, it averaged "
                f"{best_result.cv_score:.4f} ± {best_result.cv_std or 0.0:.4f} weighted F1."
            )
        return msg

    rmse_val = best_result.metrics.get("rmse", 0.0)
    r2_val = best_result.metrics.get("r2", 0.0)
    msg = (
        f"{best_result.model_name} was selected because it achieved the lowest test RMSE "
        f"({rmse_val:.4f}) with R² = {r2_val:.4f} across {n_train:,} training / {n_test:,} test rows."
    )
    if len(ok_rows) > 1:
        second = ok_rows.iloc[1]
        msg += f" Runner-up {second['model']} recorded RMSE = {second['rmse']:.4f}."
    if cv_folds > 0 and best_result.cv_score is not None:
        msg += (
            f" Across {cv_folds}-fold cross-validation on the training split, it averaged "
            f"{best_result.cv_score:.4f} ± {best_result.cv_std or 0.0:.4f} RMSE."
        )
    return msg


def _build_data_driven_recommendations(
    task_type: str,
    prepared: PreparedData,
    ranked_df: pd.DataFrame,
    n_rows_used: int,
) -> list[str]:
    """Generate model recommendations grounded in actual benchmark results and data traits."""
    ok_rows = ranked_df[ranked_df["status"] == "ok"]
    recs: list[str] = []

    if ok_rows.empty:
        return ["No candidate models succeeded; inspect data quality and target distribution."]

    metric_col = "f1_weighted" if task_type == "Classification" else "rmse"
    top_n = ok_rows.head(3)
    for rank, (_, row) in enumerate(top_n.iterrows(), start=1):
        if task_type == "Classification":
            recs.append(
                f"#{rank} {row['model']}: weighted F1 = {row['f1_weighted']:.4f}, "
                f"accuracy = {row['accuracy']:.4f} ({row['train_time_sec']:.2f}s)."
            )
        else:
            recs.append(
                f"#{rank} {row['model']}: RMSE = {row['rmse']:.4f}, "
                f"R² = {row['r2']:.4f} ({row['train_time_sec']:.2f}s)."
            )

    n_cat = len(prepared.low_card_categorical_columns) + len(prepared.high_card_categorical_columns)
    n_num = len(prepared.numeric_columns)
    top_model = str(top_n.iloc[0]["model"])

    if n_cat > 0 and n_num > 0:
        recs.append(
            f"Mixed feature profile ({n_num} numeric, {n_cat} categorical): "
            f"tree/ensemble models handle nonlinear category interactions well; {top_model} led here."
        )
    elif n_rows_used < 200:
        recs.append(
            f"Small dataset ({n_rows_used} rows): simpler regularized/linear or shallow models "
            f"reduce overfitting risk; {top_model} led on the held-out split."
        )
    elif n_rows_used > MAX_SVC_ROWS:
        recs.append(
            f"Larger dataset ({n_rows_used:,} rows): SVC is omitted above {MAX_SVC_ROWS:,} rows "
            f"to keep memory and runtime bounded; {top_model} scaled best."
        )

    return recs


def train_and_evaluate_models(prepared: PreparedData) -> TrainingSuiteResult:
    """Train, cross-validate, compare, and select the best model pipeline."""
    X = prepared.X.copy()
    y = prepared.y.copy()
    task_type = prepared.task_type
    notes = list(prepared.preprocessing_notes)

    n_rows_clean = len(X)
    can_stratify = prepared.can_stratify

    # Sample large datasets to MAX_TRAIN_ROWS for ~1 GB RAM safety.
    if n_rows_clean > MAX_TRAIN_ROWS:
        if task_type == "Classification" and can_stratify:
            X, _, y, _ = train_test_split(
                X,
                y,
                train_size=MAX_TRAIN_ROWS,
                random_state=RANDOM_STATE,
                stratify=y,
            )
        else:
            sample_idx = X.sample(n=MAX_TRAIN_ROWS, random_state=RANDOM_STATE).index
            X = X.loc[sample_idx]
            y = y.loc[sample_idx]
        notes.append(
            f"Large dataset ({n_rows_clean:,} rows > {MAX_TRAIN_ROWS:,}): "
            f"sampled {MAX_TRAIN_ROWS:,} rows for memory-safe training."
        )

    n_rows_used = len(X)

    # Determine test size and stratification safely.
    test_size: float = 0.2
    stratify_arg = None
    if task_type == "Classification":
        n_classes = int(y.nunique())
        min_test_rows = max(1, int(np.floor(n_rows_used * test_size)))
        if can_stratify and min_test_rows < n_classes and n_rows_used >= 2 * n_classes:
            test_size = min(0.4, n_classes / n_rows_used + 0.05)
            notes.append(
                f"Adjusted test split fraction to {test_size:.0%} so every class fits in test."
            )
            stratify_arg = y
        elif can_stratify and int(np.floor(n_rows_used * test_size)) >= n_classes:
            stratify_arg = y
        elif can_stratify:
            notes.append(
                "Skipped stratified split because dataset is too small relative to class count."
            )
            can_stratify = False

    X_train, X_test, y_train_raw, y_test_raw = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=RANDOM_STATE,
        stratify=stratify_arg,
    )

    label_encoder: LabelEncoder | None = None
    if task_type == "Classification":
        label_encoder = LabelEncoder()
        if stratify_arg is not None:
            label_encoder.fit(y_train_raw)
        else:
            label_encoder.fit(y)
        y_train = label_encoder.transform(y_train_raw)
        y_test = label_encoder.transform(y_test_raw)
    else:
        y_train = np.asarray(y_train_raw, dtype=np.float64)
        y_test = np.asarray(y_test_raw, dtype=np.float64)

    n_train = len(X_train)
    n_test = len(X_test)

    cv_splitter, cv_folds_used, cv_note = _determine_cv_splitter(task_type, y_train, n_train)
    if cv_note:
        notes.append(cv_note)

    # Verify missing-value count after preprocessing on the training split.
    check_preprocessor = build_preprocessor(
        prepared.numeric_columns,
        prepared.low_card_categorical_columns,
        prepared.high_card_categorical_columns,
        scale_numeric=False,
    )
    X_train_checked = check_preprocessor.fit_transform(X_train)
    missing_after_total = int(np.isnan(X_train_checked).sum()) if X_train_checked.size else 0

    candidate_specs = _get_candidate_specs(task_type, n_train)
    model_results: list[ModelRunResult] = []
    comparison_rows: list[dict[str, Any]] = []

    for model_name, estimator, scale_numeric in candidate_specs:
        if model_name == "SVC" and n_train > MAX_SVC_ROWS:
            skip_msg = (
                f"Skipped SVC because training split ({n_train:,} rows) exceeds "
                f"{MAX_SVC_ROWS:,}-row cap."
            )
            notes.append(skip_msg)
            res = ModelRunResult(
                model_name=model_name,
                status="skipped",
                error=skip_msg,
            )
            model_results.append(res)
            comparison_rows.append(
                {
                    "model": model_name,
                    "status": "skipped",
                    "train_time_sec": 0.0,
                    "cv_score": np.nan,
                    "cv_std": np.nan,
                    "note": skip_msg,
                }
            )
            continue

        preprocessor = build_preprocessor(
            prepared.numeric_columns,
            prepared.low_card_categorical_columns,
            prepared.high_card_categorical_columns,
            scale_numeric=scale_numeric,
        )
        pipe = Pipeline([("preprocessor", preprocessor), ("model", estimator)])

        start = time.perf_counter()
        try:
            cv_mean: float | None = None
            cv_std: float | None = None
            if cv_splitter is not None:
                scoring = (
                    "f1_weighted"
                    if task_type == "Classification"
                    else "neg_root_mean_squared_error"
                )
                scores = cross_val_score(
                    pipe, X_train, y_train, cv=cv_splitter, scoring=scoring, n_jobs=1
                )
                if task_type == "Regression":
                    scores = -scores
                cv_mean = float(np.mean(scores))
                cv_std = float(np.std(scores))

            pipe.fit(X_train, y_train)
            y_pred = pipe.predict(X_test)
            elapsed = time.perf_counter() - start

            if task_type == "Classification":
                metrics = evaluate_classification(y_test, y_pred, label_encoder=label_encoder)
                row = {
                    "model": model_name,
                    "status": "ok",
                    "accuracy": round(metrics["accuracy"], 4),
                    "precision_weighted": round(metrics["precision_weighted"], 4),
                    "recall_weighted": round(metrics["recall_weighted"], 4),
                    "f1_weighted": round(metrics["f1_weighted"], 4),
                    "cv_score": round(cv_mean, 4) if cv_mean is not None else np.nan,
                    "cv_std": round(cv_std, 4) if cv_std is not None else np.nan,
                    "train_time_sec": round(elapsed, 4),
                    "note": "",
                }
                if "f1_macro" in metrics:
                    row["f1_macro"] = round(metrics["f1_macro"], 4)
            else:
                metrics = evaluate_regression(y_test, y_pred)
                row = {
                    "model": model_name,
                    "status": "ok",
                    "rmse": round(metrics["rmse"], 4),
                    "mae": round(metrics["mae"], 4),
                    "mse": round(metrics["mse"], 4),
                    "r2": round(metrics["r2"], 4),
                    "cv_score": round(cv_mean, 4) if cv_mean is not None else np.nan,
                    "cv_std": round(cv_std, 4) if cv_std is not None else np.nan,
                    "train_time_sec": round(elapsed, 4),
                    "note": "",
                }

            model_results.append(
                ModelRunResult(
                    model_name=model_name,
                    status="ok",
                    train_time_sec=elapsed,
                    cv_score=cv_mean,
                    cv_std=cv_std,
                    cv_folds=cv_folds_used,
                    metrics=metrics,
                    pipeline=pipe,
                )
            )
            comparison_rows.append(row)

        except Exception as exc:
            elapsed = time.perf_counter() - start
            err_msg = f"{type(exc).__name__}: {exc}"
            notes.append(f"Model {model_name} failed: {err_msg}")
            model_results.append(
                ModelRunResult(
                    model_name=model_name,
                    status="failed",
                    train_time_sec=elapsed,
                    error=err_msg,
                )
            )
            comparison_rows.append(
                {
                    "model": model_name,
                    "status": "failed",
                    "train_time_sec": round(elapsed, 4),
                    "cv_score": np.nan,
                    "cv_std": np.nan,
                    "note": err_msg,
                }
            )

    successful = [r for r in model_results if r.status == "ok" and r.pipeline is not None]
    if not successful:
        raise RuntimeError(
            "All candidate models failed during training: "
            + "; ".join(f"{r.model_name}: {r.error}" for r in model_results)
        )

    if task_type == "Classification":
        successful.sort(
            key=lambda r: (
                -r.metrics.get("f1_weighted", 0.0),
                -(r.cv_score if r.cv_score is not None else -1.0),
                -r.metrics.get("accuracy", 0.0),
                r.train_time_sec,
            )
        )
    else:
        successful.sort(
            key=lambda r: (
                r.metrics.get("rmse", float("inf")),
                r.cv_score if r.cv_score is not None else float("inf"),
                -r.metrics.get("r2", float("-inf")),
                r.train_time_sec,
            )
        )

    best_result = successful[0]

    # Sort comparison DataFrame with successful models ranked first.
    comp_df = pd.DataFrame(comparison_rows)
    status_order = {"ok": 0, "skipped": 1, "failed": 2}
    comp_df["_status_rank"] = comp_df["status"].map(status_order).fillna(3)
    if task_type == "Classification":
        comp_df = comp_df.sort_values(
            by=["_status_rank", "f1_weighted", "accuracy", "train_time_sec"],
            ascending=[True, False, False, True],
            na_position="last",
        )
    else:
        comp_df = comp_df.sort_values(
            by=["_status_rank", "rmse", "r2", "train_time_sec"],
            ascending=[True, True, False, True],
            na_position="last",
        )
    comp_df = comp_df.drop(columns=["_status_rank"]).reset_index(drop=True)

    cat_cols = (
        prepared.low_card_categorical_columns + prepared.high_card_categorical_columns
    )
    feature_importance_df = compute_feature_importance(
        best_result.pipeline,
        X_test,
        y_test,
        categorical_columns=cat_cols,
        feature_origin_map=prepared.feature_origin_map,
        task_type=task_type,
    )

    explanation = _build_selection_explanation(
        task_type=task_type,
        ranked_df=comp_df,
        best_result=best_result,
        n_train=n_train,
        n_test=n_test,
        cv_folds=cv_folds_used,
    )
    recommendations = _build_data_driven_recommendations(
        task_type=task_type,
        prepared=prepared,
        ranked_df=comp_df,
        n_rows_used=n_rows_used,
    )

    bundle = build_model_bundle(
        best_pipeline=best_result.pipeline,
        best_model_name=best_result.model_name,
        best_metrics=best_result.metrics,
        prepared=prepared,
        label_encoder=label_encoder,
        comparison_df=comp_df,
        explanation=explanation,
        recommendations=recommendations,
    )

    return TrainingSuiteResult(
        task_type=task_type,
        target_column=prepared.target_column,
        best_model_name=best_result.model_name,
        best_pipeline=best_result.pipeline,
        best_metrics=best_result.metrics,
        comparison_df=comp_df,
        feature_importance_df=feature_importance_df,
        label_encoder=label_encoder,
        selection_explanation=explanation,
        recommendations=recommendations,
        bundle=bundle,
        n_rows_total_clean=n_rows_clean,
        n_rows_used=n_rows_used,
        n_train=n_train,
        n_test=n_test,
        missing_before_total=prepared.missing_before_total,
        missing_after_total=missing_after_total,
        cv_folds_used=cv_folds_used,
        notes=notes,
        model_results=model_results,
    )
