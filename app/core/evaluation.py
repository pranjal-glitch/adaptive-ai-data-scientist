"""Model evaluation metrics, feature importance mapping, prediction, and joblib bundles."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    root_mean_squared_error,
)

from app.core.preprocessing import PreparedData, expand_datetime_columns
from app.core.utils import RANDOM_STATE, sanitize_dataframe_na


def evaluate_classification(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    label_encoder: Any | None = None,
) -> dict[str, Any]:
    """Compute classification metrics (accuracy, precision, recall, F1, confusion matrix)."""
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)
    unique_labels = np.unique(np.concatenate([y_true_arr, y_pred_arr]))
    n_classes = int(len(label_encoder.classes_)) if label_encoder is not None else int(len(unique_labels))

    metrics: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true_arr, y_pred_arr)),
        "precision_weighted": float(
            precision_score(y_true_arr, y_pred_arr, average="weighted", zero_division=0)
        ),
        "recall_weighted": float(
            recall_score(y_true_arr, y_pred_arr, average="weighted", zero_division=0)
        ),
        "f1_weighted": float(
            f1_score(y_true_arr, y_pred_arr, average="weighted", zero_division=0)
        ),
    }

    if n_classes > 2:
        metrics["precision_macro"] = float(
            precision_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)
        )
        metrics["recall_macro"] = float(
            recall_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)
        )
        metrics["f1_macro"] = float(
            f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)
        )

    if label_encoder is not None:
        encoded_labels = list(range(len(label_encoder.classes_)))
        display_labels = [str(c) for c in label_encoder.classes_]
        cm = confusion_matrix(y_true_arr, y_pred_arr, labels=encoded_labels)
    else:
        sorted_labels = sorted(unique_labels.tolist())
        display_labels = [str(c) for c in sorted_labels]
        cm = confusion_matrix(y_true_arr, y_pred_arr, labels=sorted_labels)

    metrics["confusion_matrix"] = cm.tolist()
    metrics["class_labels"] = display_labels
    metrics["n_classes"] = n_classes
    return metrics


def evaluate_regression(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, Any]:
    """Compute regression metrics: MAE, MSE, RMSE, and R^2."""
    y_true_arr = np.asarray(y_true, dtype=np.float64)
    y_pred_arr = np.asarray(y_pred, dtype=np.float64)
    mse = float(mean_squared_error(y_true_arr, y_pred_arr))
    return {
        "mae": float(mean_absolute_error(y_true_arr, y_pred_arr)),
        "mse": mse,
        "rmse": float(root_mean_squared_error(y_true_arr, y_pred_arr)),
        "r2": float(r2_score(y_true_arr, y_pred_arr)),
    }


def _map_transformed_feature_to_original(
    transformed_name: str,
    categorical_columns: list[str],
    feature_origin_map: dict[str, str],
) -> str:
    """Map a ColumnTransformer output name back to its original input column name."""
    raw = str(transformed_name)
    for prefix in ("num__", "low_cat__", "high_cat__"):
        if raw.startswith(prefix):
            raw = raw[len(prefix) :]
            break

    # Match OneHotEncoder names like '<cat_col>_<category_value>' longest-first.
    for cat_col in sorted(categorical_columns, key=len, reverse=True):
        if raw == cat_col or raw.startswith(f"{cat_col}_"):
            return feature_origin_map.get(cat_col, cat_col)

    return feature_origin_map.get(raw, raw)


def compute_feature_importance(
    pipeline: Any,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    categorical_columns: list[str],
    feature_origin_map: dict[str, str],
    task_type: str,
) -> pd.DataFrame:
    """Extract feature importance mapped back to original columns.

    Uses model.feature_importances_, abs(model.coef_), or permutation importance.
    """
    preprocessor = pipeline.named_steps["preprocessor"]
    estimator = pipeline.named_steps["model"]

    aggregated: dict[str, float] = {}
    method = "unknown"

    if hasattr(estimator, "feature_importances_"):
        method = "tree_importance"
        importances = np.asarray(estimator.feature_importances_, dtype=np.float64)
        names = preprocessor.get_feature_names_out()
        for name, val in zip(names, importances):
            orig = _map_transformed_feature_to_original(
                str(name), categorical_columns, feature_origin_map
            )
            aggregated[orig] = aggregated.get(orig, 0.0) + max(0.0, float(val))

    elif hasattr(estimator, "coef_"):
        method = "linear_coefficients"
        coef = np.abs(np.asarray(estimator.coef_, dtype=np.float64))
        if coef.ndim == 2:
            coef = coef.mean(axis=0)
        coef = coef.ravel()
        names = preprocessor.get_feature_names_out()
        for name, val in zip(names, coef):
            orig = _map_transformed_feature_to_original(
                str(name), categorical_columns, feature_origin_map
            )
            aggregated[orig] = aggregated.get(orig, 0.0) + float(val)

    else:
        method = "permutation_importance"
        max_perm_rows = min(len(X_test), 500)
        X_sub = X_test.iloc[:max_perm_rows]
        y_sub = np.asarray(y_test)[:max_perm_rows]
        scoring = "f1_weighted" if task_type == "Classification" else "neg_root_mean_squared_error"
        perm = permutation_importance(
            pipeline,
            X_sub,
            y_sub,
            n_repeats=5,
            random_state=RANDOM_STATE,
            scoring=scoring,
            n_jobs=1,
        )
        for col, val in zip(X_sub.columns, perm.importances_mean):
            orig = feature_origin_map.get(str(col), str(col))
            aggregated[orig] = aggregated.get(orig, 0.0) + max(0.0, float(val))

    if not aggregated:
        return pd.DataFrame(columns=["feature", "importance", "raw_importance", "method"])

    total = sum(aggregated.values())
    rows = []
    for feat, raw_val in aggregated.items():
        norm_val = (raw_val / total) if total > 0 else 0.0
        rows.append(
            {
                "feature": feat,
                "importance": round(norm_val, 6),
                "raw_importance": round(raw_val, 6),
                "method": method,
            }
        )

    df_imp = pd.DataFrame(rows).sort_values(by="importance", ascending=False).reset_index(drop=True)
    return df_imp


def build_model_bundle(
    best_pipeline: Any,
    best_model_name: str,
    best_metrics: dict[str, Any],
    prepared: PreparedData,
    label_encoder: Any | None,
    comparison_df: pd.DataFrame,
    explanation: str,
    recommendations: list[str],
) -> dict[str, Any]:
    """Package trained pipeline, label encoder, feature list, and metadata for export."""
    return {
        "pipeline": best_pipeline,
        "model_name": best_model_name,
        "metrics": best_metrics,
        "label_encoder": label_encoder,
        "feature_columns": list(prepared.feature_columns_raw),
        "datetime_columns": list(prepared.datetime_columns),
        "excluded_columns": dict(prepared.excluded_columns),
        "target_column": prepared.target_column,
        "task_type": prepared.task_type,
        "schema": dict(prepared.schema),
        "comparison": comparison_df.to_dict(orient="records"),
        "explanation": explanation,
        "recommendations": list(recommendations),
    }


def serialize_model_bundle(bundle: dict[str, Any]) -> bytes:
    """Serialize a model bundle to compressed joblib bytes for download."""
    buf = io.BytesIO()
    joblib.dump(bundle, buf, compress=3)
    buf.seek(0)
    return buf.getvalue()


def save_model_bundle(bundle: dict[str, Any], path: str | Path) -> Path:
    """Persist a model bundle to disk using joblib."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out_path, compress=3)
    return out_path


def load_model_bundle(source: str | Path | bytes | Any) -> dict[str, Any]:
    """Load a serialized model bundle from file path, bytes, or file-like object."""
    if isinstance(source, (str, Path)):
        return joblib.load(Path(source))
    if isinstance(source, (bytes, bytearray)):
        return joblib.load(io.BytesIO(source))
    return joblib.load(source)


def predict_with_bundle(bundle: dict[str, Any], new_df: pd.DataFrame) -> pd.DataFrame:
    """Run inference on new rows using the saved pipeline and optional LabelEncoder."""
    required_cols: list[str] = list(bundle["feature_columns"])
    missing_cols = [c for c in required_cols if c not in new_df.columns]
    if missing_cols:
        raise ValueError(
            f"Prediction input is missing required feature column(s): {', '.join(missing_cols)}"
        )

    X_in = new_df[required_cols].copy()
    datetime_cols: list[str] = list(bundle.get("datetime_columns", []))
    if datetime_cols:
        X_in, _ = expand_datetime_columns(X_in, datetime_cols)
    X_in = sanitize_dataframe_na(X_in)

    pipeline = bundle["pipeline"]
    raw_preds = pipeline.predict(X_in)

    label_encoder = bundle.get("label_encoder")
    if bundle.get("task_type") == "Classification" and label_encoder is not None:
        preds = label_encoder.inverse_transform(np.asarray(raw_preds, dtype=int))
    else:
        preds = raw_preds

    result = pd.DataFrame({"prediction": preds}, index=new_df.index)

    if bundle.get("task_type") == "Classification" and hasattr(pipeline, "predict_proba"):
        try:
            probs = pipeline.predict_proba(X_in)
            result["confidence"] = np.round(np.max(probs, axis=1), 4)
        except Exception:
            pass

    return result
