"""Dataset profiling, ID-like column detection, datetime detection, and insights."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from app.core.utils import (
    HIGH_CARD_COUNT_THRESHOLD,
    HIGH_CARD_RATIO_THRESHOLD,
    ID_UNIQUE_RATIO_THRESHOLD,
    MAX_TRAIN_ROWS,
    is_bool_series,
    is_datetime_series,
    is_integer_valued_series,
    is_numeric_series,
    is_string_or_categorical_series,
)

_ID_EXACT_NAMES = {
    "id",
    "index",
    "idx",
    "rowid",
    "row_id",
    "recordid",
    "record_id",
    "uuid",
    "guid",
}
_ID_SUFFIX_RE = re.compile(r"^.*([_\-\s](id|index|idx)|[a-z]Id)$")
_ID_PREFIX_RE = re.compile(r"^(id|idx)[_\-\s].*$")
_DATE_HINT_RE = re.compile(
    r"(?:\d{4}[-/]\d{1,2}[-/]\d{1,2})|"
    r"(?:\d{1,2}[-/]\d{1,2}[-/]\d{2,4})|"
    r"(?:\d{1,2}:\d{2}(?::\d{2})?)|"
    r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\b",
    re.IGNORECASE,
)


@dataclass
class DatasetProfile:
    """Structured dataset profile returned by profile_dataset()."""

    n_rows: int
    n_cols: int
    duplicate_rows: int
    duplicate_pct: float
    total_missing: int
    total_missing_pct: float
    column_summary: pd.DataFrame
    numeric_summary: pd.DataFrame
    numeric_columns: list[str] = field(default_factory=list)
    categorical_columns: list[str] = field(default_factory=list)
    datetime_columns: list[str] = field(default_factory=list)
    constant_columns: list[str] = field(default_factory=list)
    all_null_columns: list[str] = field(default_factory=list)
    id_like_columns: dict[str, str] = field(default_factory=dict)
    high_cardinality_columns: dict[str, dict[str, Any]] = field(default_factory=dict)
    insights: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Convert summary fields into a JSON-serializable dictionary."""
        return {
            "n_rows": self.n_rows,
            "n_cols": self.n_cols,
            "duplicate_rows": self.duplicate_rows,
            "duplicate_pct": round(self.duplicate_pct, 2),
            "total_missing": self.total_missing,
            "total_missing_pct": round(self.total_missing_pct, 2),
            "numeric_columns": list(self.numeric_columns),
            "categorical_columns": list(self.categorical_columns),
            "datetime_columns": list(self.datetime_columns),
            "constant_columns": list(self.constant_columns),
            "all_null_columns": list(self.all_null_columns),
            "id_like_columns": dict(self.id_like_columns),
            "high_cardinality_columns": dict(self.high_cardinality_columns),
            "insights": list(self.insights),
            "column_summary": self.column_summary.to_dict(orient="records"),
        }


def looks_like_datetime_series(series: pd.Series, min_parse_ratio: float = 0.80) -> bool:
    """Return True if a series is already datetime64 or parses reliably as datetime strings."""
    if is_datetime_series(series):
        return True
    if not is_string_or_categorical_series(series):
        return False

    non_null = series.dropna().astype(str).str.strip()
    non_null = non_null[non_null != ""]
    if non_null.empty:
        return False

    sample = non_null.head(200)
    # Require explicit date/time formatting hints so pure digit strings like Ticket '113803'
    # are not accidentally coerced into timestamps.
    hint_ratio = float(sample.str.contains(_DATE_HINT_RE, regex=True).mean())
    if hint_ratio < min_parse_ratio:
        return False

    parsed_sample = pd.to_datetime(sample, errors="coerce", format="mixed")
    if float(parsed_sample.notna().mean()) < min_parse_ratio:
        return False

    if len(non_null) > len(sample):
        parsed_full = pd.to_datetime(non_null, errors="coerce", format="mixed")
        return float(parsed_full.notna().mean()) >= min_parse_ratio
    return True


def detect_id_like_reason(
    series: pd.Series,
    col_name: str,
    is_datetime: bool = False,
) -> str | None:
    """Return a human-readable reason if a column is ID-like, else None."""
    if is_datetime:
        return None

    non_null = series.dropna()
    n_non_null = len(non_null)
    if n_non_null == 0:
        return None

    name_str = str(col_name).strip()
    name_lower = name_str.lower()
    has_id_name = (
        name_lower in _ID_EXACT_NAMES
        or bool(_ID_SUFFIX_RE.match(name_str))
        or bool(_ID_PREFIX_RE.match(name_lower))
    )

    nunique = int(non_null.nunique())
    unique_ratio = nunique / n_non_null

    if is_bool_series(series):
        return None

    is_int_like = is_integer_valued_series(series)
    is_str_like = is_string_or_categorical_series(series)

    # 1. Explicit ID-like name (exclude obvious low-cardinality flags unless unique)
    if has_id_name and (unique_ratio >= 0.5 or n_non_null >= 5):
        return f"column name '{col_name}' matches an identifier pattern"

    # 2. Monotonic sequence of unique integers
    if is_int_like and n_non_null >= 5 and nunique == n_non_null:
        if non_null.is_monotonic_increasing or non_null.is_monotonic_decreasing:
            return "monotonic unique integer sequence"

    # 3. String column with unique ratio > 0.95
    if is_str_like and n_non_null >= 5 and unique_ratio > ID_UNIQUE_RATIO_THRESHOLD:
        return (
            f"high unique ratio ({unique_ratio:.1%} > {ID_UNIQUE_RATIO_THRESHOLD:.0%}) "
            "on string column"
        )

    # 4. Integer column with unique ratio > 0.95 that looks like sequential/dense integer IDs
    # (avoids falsely flagging continuous measurements stored as integers, e.g. house Price).
    if is_int_like and n_non_null >= 5 and unique_ratio > ID_UNIQUE_RATIO_THRESHOLD:
        span = float(non_null.max()) - float(non_null.min())
        if span <= max(5.0 * n_non_null, 100.0):
            return (
                f"high unique ratio ({unique_ratio:.1%} > {ID_UNIQUE_RATIO_THRESHOLD:.0%}) "
                "on dense integer sequence"
            )

    return None


def profile_dataset(df: pd.DataFrame) -> DatasetProfile:
    """Compute comprehensive dataset profiling metrics, column roles, and insights."""
    n_rows, n_cols = df.shape
    duplicate_rows = int(df.duplicated().sum())
    duplicate_pct = (duplicate_rows / n_rows * 100.0) if n_rows > 0 else 0.0

    total_cells = n_rows * n_cols
    total_missing = int(df.isna().sum().sum())
    total_missing_pct = (total_missing / total_cells * 100.0) if total_cells > 0 else 0.0

    rows_summary: list[dict[str, Any]] = []
    numeric_columns: list[str] = []
    categorical_columns: list[str] = []
    datetime_columns: list[str] = []
    constant_columns: list[str] = []
    all_null_columns: list[str] = []
    id_like_columns: dict[str, str] = {}
    high_cardinality_columns: dict[str, dict[str, Any]] = {}

    for col in df.columns:
        s = df[col]
        missing_count = int(s.isna().sum())
        non_null = n_rows - missing_count
        missing_pct = (missing_count / n_rows * 100.0) if n_rows > 0 else 0.0
        nunique = int(s.nunique(dropna=True))
        unique_ratio = (nunique / non_null) if non_null > 0 else 0.0

        is_all_null = non_null == 0
        is_constant = nunique == 1
        is_dt = looks_like_datetime_series(s)
        id_reason = detect_id_like_reason(s, str(col), is_datetime=is_dt)
        is_id = id_reason is not None

        if is_all_null:
            all_null_columns.append(str(col))
            role = "all_null"
        elif is_constant:
            constant_columns.append(str(col))
            role = "constant"
        elif is_dt:
            datetime_columns.append(str(col))
            role = "datetime"
        elif is_id:
            id_like_columns[str(col)] = id_reason or "identifier"
            role = "id_like"
        elif is_numeric_series(s) or is_bool_series(s):
            numeric_columns.append(str(col))
            role = "numeric"
        else:
            categorical_columns.append(str(col))
            role = "categorical"

        is_high_card = (
            role == "categorical"
            and (unique_ratio > HIGH_CARD_RATIO_THRESHOLD or nunique > HIGH_CARD_COUNT_THRESHOLD)
        )
        if is_high_card:
            high_cardinality_columns[str(col)] = {
                "nunique": nunique,
                "unique_ratio": round(unique_ratio, 4),
            }

        rows_summary.append(
            {
                "column": str(col),
                "dtype": str(s.dtype),
                "inferred_role": role,
                "non_null": non_null,
                "missing_count": missing_count,
                "missing_pct": round(missing_pct, 2),
                "nunique": nunique,
                "unique_ratio": round(unique_ratio, 4),
                "is_constant": is_constant,
                "is_all_null": is_all_null,
                "is_id_like": is_id,
                "id_reason": id_reason or "",
                "is_datetime_candidate": is_dt,
                "is_high_cardinality": is_high_card,
            }
        )

    column_summary = pd.DataFrame(rows_summary)

    desc_cols = [
        col
        for col in df.columns
        if is_numeric_series(df[col]) and int(df[col].notna().sum()) > 0
    ]
    if desc_cols:
        numeric_summary = df[desc_cols].astype(np.float64).describe().T
        numeric_summary.index.name = "column"
    else:
        numeric_summary = pd.DataFrame()

    insights = _build_profile_insights(
        n_rows=n_rows,
        n_cols=n_cols,
        total_missing=total_missing,
        total_missing_pct=total_missing_pct,
        duplicate_rows=duplicate_rows,
        constant_columns=constant_columns,
        all_null_columns=all_null_columns,
        id_like_columns=id_like_columns,
        datetime_columns=datetime_columns,
        high_cardinality_columns=high_cardinality_columns,
    )

    return DatasetProfile(
        n_rows=n_rows,
        n_cols=n_cols,
        duplicate_rows=duplicate_rows,
        duplicate_pct=duplicate_pct,
        total_missing=total_missing,
        total_missing_pct=total_missing_pct,
        column_summary=column_summary,
        numeric_summary=numeric_summary,
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
        datetime_columns=datetime_columns,
        constant_columns=constant_columns,
        all_null_columns=all_null_columns,
        id_like_columns=id_like_columns,
        high_cardinality_columns=high_cardinality_columns,
        insights=insights,
    )


def _build_profile_insights(
    n_rows: int,
    n_cols: int,
    total_missing: int,
    total_missing_pct: float,
    duplicate_rows: int,
    constant_columns: list[str],
    all_null_columns: list[str],
    id_like_columns: dict[str, str],
    datetime_columns: list[str],
    high_cardinality_columns: dict[str, dict[str, Any]],
) -> list[str]:
    """Generate factual, data-driven dataset insights from profiling metrics."""
    insights: list[str] = [
        f"Dataset shape: {n_rows:,} rows × {n_cols} columns."
    ]
    if total_missing > 0:
        insights.append(
            f"Missing values: {total_missing:,} cell(s) ({total_missing_pct:.2f}%). "
            "Missing features will be imputed inside the training pipeline (median for numeric, "
            "most frequent for categorical); only rows with missing targets are dropped."
        )
    else:
        insights.append("No missing values detected.")

    if duplicate_rows > 0:
        insights.append(
            f"Detected {duplicate_rows:,} exact duplicate row(s) "
            f"({duplicate_rows / n_rows * 100:.1f}%)."
        )

    if all_null_columns:
        insights.append(
            f"All-null column(s) excluded from modeling: {', '.join(all_null_columns)}."
        )
    if constant_columns:
        insights.append(
            f"Constant column(s) with zero variance excluded from features: "
            f"{', '.join(constant_columns)}."
        )
    if id_like_columns:
        cols_desc = "; ".join(f"{c} ({r})" for c, r in id_like_columns.items())
        insights.append(
            f"ID-like column(s) excluded from features and blocked as targets: {cols_desc}."
        )
    if datetime_columns:
        insights.append(
            f"Datetime column(s) detected ({', '.join(datetime_columns)}): "
            "expanded into numeric year, month, day-of-week, and hour features "
            "(raw string column removed)."
        )
    if high_cardinality_columns:
        cols_desc = ", ".join(
            f"{c} ({info['nunique']} unique)"
            for c, info in high_cardinality_columns.items()
        )
        insights.append(
            f"High-cardinality categorical column(s) capped via OneHotEncoder(max_categories=20): "
            f"{cols_desc}."
        )
    if n_rows > MAX_TRAIN_ROWS:
        insights.append(
            f"Large dataset ({n_rows:,} rows > {MAX_TRAIN_ROWS:,}): training will sample up to "
            f"{MAX_TRAIN_ROWS:,} rows and skip SVC above 10,000 rows to stay memory-safe."
        )
    return insights
