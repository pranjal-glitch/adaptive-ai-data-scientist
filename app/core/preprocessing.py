"""Target validation, task detection, datetime expansion, and sklearn preprocessing."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from app.core.profiling import DatasetProfile, profile_dataset
from app.core.utils import (
    HIGH_CARD_COUNT_THRESHOLD,
    HIGH_CARD_RATIO_THRESHOLD,
    MAX_CLASSIFICATION_CLASSES_WARN,
    MAX_OHE_CATEGORIES,
    REGRESSION_FEW_UNIQUE_WARN,
    is_bool_series,
    is_integer_valued_series,
    is_numeric_series,
    sanitize_dataframe_na,
)


@dataclass
class TargetDetectionResult:
    """Result of validating a selected target column and detecting ML task type."""

    target_column: str
    is_valid: bool
    detected_task: str | None
    task_type: str | None
    requires_override: bool = False
    can_stratify: bool = True
    n_classes: int | None = None
    rare_classes_to_drop: dict[Any, int] = field(default_factory=dict)
    blocking_errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


@dataclass
class PreparedData:
    """Cleaned feature matrix X, target series y, and preprocessing metadata."""

    X: pd.DataFrame
    y: pd.Series
    task_type: str
    target_column: str
    feature_columns_raw: list[str]
    numeric_columns: list[str]
    low_card_categorical_columns: list[str]
    high_card_categorical_columns: list[str]
    datetime_columns: list[str]
    excluded_columns: dict[str, str]
    rows_before_target_drop: int
    rows_after_target_drop: int
    rows_dropped_missing_target: int
    rows_dropped_rare_classes: int
    can_stratify: bool
    missing_before_total: int
    missing_before_by_column: dict[str, int]
    feature_origin_map: dict[str, str]
    preprocessing_notes: list[str] = field(default_factory=list)
    schema: dict[str, dict[str, Any]] = field(default_factory=dict)


def validate_and_detect_target(
    df: pd.DataFrame,
    target_column: str | None,
    profile: DatasetProfile | None = None,
    task_override: str | None = None,
    allow_override: bool = False,
) -> TargetDetectionResult:
    """Validate the user-chosen target column and detect Classification vs Regression."""
    if not target_column or target_column not in df.columns:
        return TargetDetectionResult(
            target_column=str(target_column or ""),
            is_valid=False,
            detected_task=None,
            task_type=None,
            blocking_errors=["Please select a valid target column."],
        )

    prof = profile if profile is not None else profile_dataset(df)
    s = df[target_column]
    non_null = s.dropna()

    # Hard rejections: all-null, constant, or ID-like targets.
    if non_null.empty:
        return TargetDetectionResult(
            target_column=target_column,
            is_valid=False,
            detected_task=None,
            task_type=None,
            blocking_errors=[
                f"Target column '{target_column}' is all-null (0 non-missing values)."
            ],
        )

    nunique = int(non_null.nunique())
    if nunique <= 1:
        return TargetDetectionResult(
            target_column=target_column,
            is_valid=False,
            detected_task=None,
            task_type=None,
            blocking_errors=[
                f"Target column '{target_column}' is constant (only 1 unique value) "
                "and cannot be modeled."
            ],
        )

    if target_column in prof.id_like_columns:
        reason = prof.id_like_columns[target_column]
        return TargetDetectionResult(
            target_column=target_column,
            is_valid=False,
            detected_task=None,
            task_type=None,
            blocking_errors=[
                f"Target column '{target_column}' appears to be an identifier ({reason}) "
                "and is blocked as a prediction target."
            ],
        )

    # Task detection by dtype, unique count, and unique ratio.
    unique_ratio = nunique / len(non_null)
    is_bool = is_bool_series(non_null)
    is_num = is_numeric_series(non_null)
    is_int_val = is_integer_valued_series(non_null) if is_num else False

    if is_bool or not is_num:
        detected_task = "Classification"
    elif is_int_val and nunique <= 20 and (nunique <= 10 or unique_ratio < 0.05):
        detected_task = "Classification"
    else:
        detected_task = "Regression"

    final_task = (
        task_override
        if task_override in ("Classification", "Regression")
        else detected_task
    )

    blocking_errors: list[str] = []
    warnings: list[str] = []
    notes: list[str] = []
    requires_override = False
    can_stratify = True
    rare_classes_to_drop: dict[Any, int] = {}

    if final_task == "Regression" and not is_num:
        blocking_errors.append(
            f"Regression cannot be applied to non-numeric target '{target_column}' "
            f"(dtype: {s.dtype}). Choose Classification instead."
        )
        return TargetDetectionResult(
            target_column=target_column,
            is_valid=False,
            detected_task=detected_task,
            task_type=final_task,
            blocking_errors=blocking_errors,
        )

    if target_column in prof.datetime_columns:
        warnings.append(
            f"Target column '{target_column}' looks like a datetime column. "
            "Modeling raw timestamps directly is rarely meaningful."
        )
        requires_override = True

    if final_task == "Regression" and is_int_val and nunique <= REGRESSION_FEW_UNIQUE_WARN:
        warnings.append(
            f"Target '{target_column}' has only {nunique} unique integer values "
            f"(<= {REGRESSION_FEW_UNIQUE_WARN}). Classification is usually preferred; "
            "confirm override to run Regression."
        )
        requires_override = True

    n_classes: int | None = None
    if final_task == "Classification":
        counts = non_null.value_counts()
        n_classes = int(len(counts))
        if n_classes > MAX_CLASSIFICATION_CLASSES_WARN:
            warnings.append(
                f"Target '{target_column}' has {n_classes} classes (> {MAX_CLASSIFICATION_CLASSES_WARN}). "
                "Too many classes can degrade accuracy and increase memory usage."
            )
            requires_override = True

        rare = counts[counts < 2]
        if len(rare) > 0:
            singleton_ratio = len(rare) / n_classes
            rare_rows_total = int(rare.sum())
            remaining_rows = len(non_null) - rare_rows_total
            remaining_classes = n_classes - len(rare)

            if remaining_classes < 2:
                blocking_errors.append(
                    f"After accounting for {len(rare)} singleton class(es), fewer than 2 classes "
                    "with >=2 samples remain for classification."
                )
            elif len(rare) >= 5 or (len(rare) >= 2 and singleton_ratio > 0.30):
                warnings.append(
                    f"{len(rare)} of {n_classes} classes have fewer than 2 samples "
                    f"({singleton_ratio:.0%} singleton classes)."
                )
                requires_override = True

            if remaining_classes >= 2 and remaining_rows >= 10 and rare_rows_total < 0.5 * len(non_null):
                rare_classes_to_drop = {k: int(v) for k, v in rare.items()}
                notes.append(
                    f"Classes with <2 samples ({len(rare)} class(es), {rare_rows_total} row(s)) "
                    "will be dropped to preserve stratified splitting."
                )
                n_classes = remaining_classes
                can_stratify = True
            else:
                can_stratify = False
                notes.append(
                    f"Stratified splitting will be skipped because {len(rare)} class(es) "
                    "have <2 samples and dropping them would leave too little data."
                )

    is_valid = len(blocking_errors) == 0 and (not requires_override or allow_override)
    return TargetDetectionResult(
        target_column=target_column,
        is_valid=is_valid,
        detected_task=detected_task,
        task_type=final_task,
        requires_override=requires_override,
        can_stratify=can_stratify,
        n_classes=n_classes,
        rare_classes_to_drop=rare_classes_to_drop,
        blocking_errors=blocking_errors,
        warnings=warnings,
        notes=notes,
    )


def expand_datetime_columns(
    df: pd.DataFrame,
    datetime_columns: list[str],
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Derive numeric year/month/dayofweek/hour columns from datetime columns.

    Returns (transformed_df, origin_map) where origin_map maps derived column -> raw column.
    """
    out = df.copy()
    origin_map: dict[str, str] = {}

    for col in datetime_columns:
        if col not in out.columns:
            continue
        parsed = pd.to_datetime(out[col], errors="coerce", format="mixed")
        derived_cols = {
            f"{col}_year": parsed.dt.year.astype("float64"),
            f"{col}_month": parsed.dt.month.astype("float64"),
            f"{col}_dayofweek": parsed.dt.dayofweek.astype("float64"),
            f"{col}_hour": parsed.dt.hour.astype("float64"),
        }
        for d_name, d_series in derived_cols.items():
            out[d_name] = d_series
            origin_map[d_name] = col
        out = out.drop(columns=[col])

    return out, origin_map


def prepare_modeling_data(
    df: pd.DataFrame,
    target_column: str,
    profile: DatasetProfile | None = None,
    task_override: str | None = None,
    allow_override: bool = True,
) -> PreparedData:
    """Clean target rows, exclude ID/constant cols, expand datetimes, and classify features."""
    prof = profile if profile is not None else profile_dataset(df)
    target_info = validate_and_detect_target(
        df,
        target_column=target_column,
        profile=prof,
        task_override=task_override,
        allow_override=allow_override,
    )
    if target_info.blocking_errors:
        raise ValueError("; ".join(target_info.blocking_errors))
    if not target_info.is_valid:
        raise ValueError("; ".join(target_info.warnings))

    rows_before = len(df)
    clean_df = df[df[target_column].notna()].copy()
    rows_after_target = len(clean_df)
    rows_dropped_missing_target = rows_before - rows_after_target

    rows_dropped_rare = 0
    if target_info.rare_classes_to_drop:
        rare_keys = set(target_info.rare_classes_to_drop.keys())
        mask = ~clean_df[target_column].isin(rare_keys)
        rows_dropped_rare = int((~mask).sum())
        clean_df = clean_df[mask].copy()

    if len(clean_df) < 10:
        raise ValueError(
            f"Only {len(clean_df)} row(s) remain after cleaning target '{target_column}'; "
            "at least 10 rows are required for train/test modeling."
        )

    y = clean_df[target_column].copy()
    if target_info.task_type == "Regression":
        y = y.astype("float64")
    elif is_bool_series(y):
        y = y.astype(int)
    elif isinstance(y.dtype, pd.api.extensions.ExtensionDtype):
        y = y.astype(object)

    X_raw = clean_df.drop(columns=[target_column]).copy()

    # Exclude ID-like, constant, and all-null feature columns.
    excluded_columns: dict[str, str] = {}
    for col in list(X_raw.columns):
        if col in prof.all_null_columns:
            excluded_columns[col] = "all-null column"
        elif col in prof.constant_columns:
            excluded_columns[col] = "constant column (zero variance)"
        elif col in prof.id_like_columns:
            excluded_columns[col] = f"ID-like ({prof.id_like_columns[col]})"

    feature_cols_raw = [c for c in X_raw.columns if c not in excluded_columns]
    if not feature_cols_raw:
        raise ValueError(
            "No usable feature columns remain after excluding the target, ID-like, "
            "constant, and all-null columns."
        )

    X_selected = X_raw[feature_cols_raw].copy()

    # Build lightweight UI/prediction schema from raw feature columns before datetime expansion.
    schema: dict[str, dict[str, Any]] = {}
    active_dt_cols = [c for c in prof.datetime_columns if c in X_selected.columns]
    for col in feature_cols_raw:
        s = X_selected[col]
        if col in active_dt_cols:
            non_null_vals = s.dropna().astype(str).tolist()
            schema[col] = {
                "kind": "datetime",
                "dtype": str(s.dtype),
                "default": non_null_vals[0] if non_null_vals else "2025-01-01 00:00:00",
            }
        elif is_numeric_series(s) or is_bool_series(s):
            non_null_num = s.dropna().astype("float64")
            schema[col] = {
                "kind": "numeric",
                "dtype": str(s.dtype),
                "default": float(non_null_num.median()) if not non_null_num.empty else 0.0,
                "min": float(non_null_num.min()) if not non_null_num.empty else 0.0,
                "max": float(non_null_num.max()) if not non_null_num.empty else 1.0,
            }
        else:
            non_null_cat = s.dropna().astype(str)
            mode_val = str(non_null_cat.mode().iloc[0]) if not non_null_cat.empty else ""
            options = list(dict.fromkeys(non_null_cat.head(200).tolist()))[:30]
            schema[col] = {
                "kind": "categorical",
                "dtype": str(s.dtype),
                "default": mode_val,
                "options": options,
            }

    # Expand datetime columns into numeric calendar/time components.
    X_expanded, origin_map = expand_datetime_columns(X_selected, active_dt_cols)
    for col in X_expanded.columns:
        origin_map.setdefault(col, col)

    X_expanded = sanitize_dataframe_na(X_expanded)

    # Record missing-value counts BEFORE pipeline imputation.
    missing_by_col = {
        str(col): int(X_expanded[col].isna().sum()) for col in X_expanded.columns
    }
    missing_before_total = int(sum(missing_by_col.values()))

    numeric_columns: list[str] = []
    low_card_cat_cols: list[str] = []
    high_card_cat_cols: list[str] = []

    for col in X_expanded.columns:
        s = X_expanded[col]
        if is_numeric_series(s) or is_bool_series(s):
            numeric_columns.append(str(col))
        else:
            non_null = s.dropna()
            nunique = int(non_null.nunique())
            ratio = (nunique / len(non_null)) if len(non_null) > 0 else 0.0
            if nunique > HIGH_CARD_COUNT_THRESHOLD or ratio > HIGH_CARD_RATIO_THRESHOLD:
                high_card_cat_cols.append(str(col))
            else:
                low_card_cat_cols.append(str(col))

    notes = list(target_info.notes)
    if rows_dropped_missing_target > 0:
        notes.append(
            f"Dropped {rows_dropped_missing_target} row(s) with missing target '{target_column}'. "
            "Feature missing values were preserved for in-pipeline imputation."
        )
    if active_dt_cols:
        notes.append(
            f"Datetime choice: parsed {', '.join(active_dt_cols)} and derived "
            "year, month, dayofweek, and hour numeric features (raw string dropped)."
        )
    if high_card_cat_cols:
        notes.append(
            f"High-cardinality categorical feature(s) ({', '.join(high_card_cat_cols)}) "
            f"capped at {MAX_OHE_CATEGORIES} categories via OneHotEncoder(max_categories={MAX_OHE_CATEGORIES})."
        )
    if excluded_columns:
        notes.append(
            "Excluded feature column(s): "
            + ", ".join(f"{c} ({r})" for c, r in excluded_columns.items())
            + "."
        )

    return PreparedData(
        X=X_expanded,
        y=y,
        task_type=target_info.task_type or "Classification",
        target_column=target_column,
        feature_columns_raw=feature_cols_raw,
        numeric_columns=numeric_columns,
        low_card_categorical_columns=low_card_cat_cols,
        high_card_categorical_columns=high_card_cat_cols,
        datetime_columns=active_dt_cols,
        excluded_columns=excluded_columns,
        rows_before_target_drop=rows_before,
        rows_after_target_drop=rows_after_target,
        rows_dropped_missing_target=rows_dropped_missing_target,
        rows_dropped_rare_classes=rows_dropped_rare,
        can_stratify=target_info.can_stratify,
        missing_before_total=missing_before_total,
        missing_before_by_column=missing_by_col,
        feature_origin_map=origin_map,
        preprocessing_notes=notes,
        schema=schema,
    )


def build_preprocessor(
    numeric_columns: list[str],
    low_card_categorical_columns: list[str],
    high_card_categorical_columns: list[str],
    scale_numeric: bool = False,
) -> ColumnTransformer:
    """Create a leakage-free ColumnTransformer for numeric and categorical features."""
    transformers: list[tuple[str, Any, list[str]]] = []

    if numeric_columns:
        num_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
        if scale_numeric:
            num_steps.append(("scaler", StandardScaler()))
        transformers.append(("num", Pipeline(num_steps), numeric_columns))

    if low_card_categorical_columns:
        low_cat_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("low_cat", low_cat_pipe, low_card_categorical_columns))

    if high_card_categorical_columns:
        high_cat_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "onehot",
                    OneHotEncoder(
                        handle_unknown="ignore",
                        max_categories=MAX_OHE_CATEGORIES,
                        sparse_output=False,
                    ),
                ),
            ]
        )
        transformers.append(("high_cat", high_cat_pipe, high_card_categorical_columns))

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=True,
    )
