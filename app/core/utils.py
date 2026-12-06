"""Shared constants, pandas 3 dtype helpers, and CSV dataset validation."""

from __future__ import annotations

import csv
import io
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

RANDOM_STATE = 42
DEFAULT_MAX_FILE_SIZE_MB = 50.0
MIN_ROWS = 20
MIN_COLS = 2
MAX_TRAIN_ROWS = 20_000
MAX_SVC_ROWS = 10_000

ID_UNIQUE_RATIO_THRESHOLD = 0.95
HIGH_CARD_RATIO_THRESHOLD = 0.50
HIGH_CARD_COUNT_THRESHOLD = 50
MAX_OHE_CATEGORIES = 20

REGRESSION_FEW_UNIQUE_WARN = 10
MAX_CLASSIFICATION_CLASSES_WARN = 50


class DatasetValidationError(ValueError):
    """Raised when an uploaded or provided dataset fails structural validation."""


def is_bool_series(series: pd.Series) -> bool:
    """Return True if the series has a boolean dtype (numpy or nullable)."""
    return bool(pd.api.types.is_bool_dtype(series.dtype))


def is_numeric_series(series: pd.Series) -> bool:
    """Return True for numeric non-boolean dtypes (including nullable Int64/Float64)."""
    return bool(
        pd.api.types.is_numeric_dtype(series.dtype)
        and not pd.api.types.is_bool_dtype(series.dtype)
    )


def is_datetime_series(series: pd.Series) -> bool:
    """Return True if the series already has a datetime64 dtype."""
    return bool(pd.api.types.is_datetime64_any_dtype(series.dtype))


def is_string_or_categorical_series(series: pd.Series) -> bool:
    """Return True for pandas 3 str/StringDtype, object, or Categorical dtypes."""
    return bool(
        pd.api.types.is_string_dtype(series.dtype)
        or pd.api.types.is_object_dtype(series.dtype)
        or isinstance(series.dtype, pd.CategoricalDtype)
    )


def is_integer_valued_series(series: pd.Series) -> bool:
    """Return True if a numeric series contains only integer-valued entries."""
    if pd.api.types.is_integer_dtype(series.dtype):
        return True
    if not is_numeric_series(series):
        return False
    non_null = series.dropna()
    if non_null.empty:
        return False
    arr = non_null.to_numpy(dtype=np.float64, copy=False)
    if not np.isfinite(arr).all():
        return False
    return bool(np.all(np.equal(np.mod(arr, 1.0), 0.0)))


def sanitize_dataframe_na(df: pd.DataFrame) -> pd.DataFrame:
    """Convert pandas nullable extension dtypes and pd.NA to numpy/np.nan for sklearn."""
    out = df.copy()
    for col in out.columns:
        s = out[col]
        if is_bool_series(s):
            out[col] = s.astype("float64")
        elif is_numeric_series(s):
            if isinstance(s.dtype, pd.api.extensions.ExtensionDtype):
                out[col] = s.astype("float64")
        elif is_string_or_categorical_series(s):
            if isinstance(s.dtype, pd.CategoricalDtype):
                s_obj = s.astype(object)
            else:
                s_obj = s.astype(object)
            out[col] = s_obj.where(s.notna(), np.nan)
    return out


def _read_raw_bytes(source: Any, max_file_size_mb: float) -> bytes:
    """Read raw bytes from a path, bytes buffer, or Streamlit UploadedFile with size cap."""
    max_bytes = int(max_file_size_mb * 1024 * 1024)

    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise DatasetValidationError(f"File not found: {path}")
        size = path.stat().st_size
        if size > max_bytes:
            raise DatasetValidationError(
                f"File size ({size / (1024 * 1024):.2f} MB) exceeds the "
                f"{max_file_size_mb:.0f} MB limit."
            )
        return path.read_bytes()

    if isinstance(source, (bytes, bytearray)):
        raw = bytes(source)
    elif hasattr(source, "getvalue"):
        size = getattr(source, "size", None)
        if size is not None and size > max_bytes:
            raise DatasetValidationError(
                f"File size ({size / (1024 * 1024):.2f} MB) exceeds the "
                f"{max_file_size_mb:.0f} MB limit."
            )
        raw = source.getvalue()
    elif hasattr(source, "read"):
        if hasattr(source, "seek"):
            source.seek(0)
        raw = source.read()
        if hasattr(source, "seek"):
            source.seek(0)
    else:
        raise DatasetValidationError(
            "Unsupported dataset input type; expected a CSV file path or file-like object."
        )

    if isinstance(raw, str):
        raw = raw.encode("utf-8")
    if len(raw) > max_bytes:
        raise DatasetValidationError(
            f"File size ({len(raw) / (1024 * 1024):.2f} MB) exceeds the "
            f"{max_file_size_mb:.0f} MB limit."
        )
    return raw


def _validate_raw_csv_header(text: str) -> None:
    """Check raw CSV header before pandas mangles duplicate or blank column names."""
    try:
        reader = csv.reader(io.StringIO(text))
        header = next(reader, None)
    except csv.Error as exc:
        raise DatasetValidationError(f"Failed to parse CSV header: {exc}") from exc

    if header is None or len(header) == 0:
        raise DatasetValidationError("The uploaded CSV file is empty.")

    blank_positions = [idx for idx, name in enumerate(header) if name.strip() == ""]
    if blank_positions:
        raise DatasetValidationError(
            f"Dataset contains blank column name(s) at position(s) {blank_positions}. "
            "Every column must have a non-empty name."
        )

    seen: set[str] = set()
    duplicates: list[str] = []
    for name in header:
        stripped = name.strip()
        if stripped in seen and stripped not in duplicates:
            duplicates.append(stripped)
        seen.add(stripped)

    if duplicates:
        raise DatasetValidationError(
            f"Dataset contains duplicate column name(s): {', '.join(duplicates)}. "
            "Please make all column names unique."
        )


def validate_dataframe(
    df: pd.DataFrame,
    min_rows: int = MIN_ROWS,
    min_cols: int = MIN_COLS,
) -> list[str]:
    """Validate an in-memory DataFrame for structural integrity.

    Raises DatasetValidationError on blocking issues and returns non-fatal warnings.
    """
    if df is None:
        raise DatasetValidationError("Dataset is None.")

    if len(df.columns) == 0:
        raise DatasetValidationError("Dataset has no columns.")

    # Check blank / Unnamed or duplicate column names on directly supplied DataFrames.
    blank_cols = [
        idx
        for idx, col in enumerate(df.columns)
        if str(col).strip() == "" or re.match(r"^Unnamed:\s*\d+$", str(col).strip())
    ]
    if blank_cols:
        raise DatasetValidationError(
            f"Dataset contains blank or unnamed column(s) at position(s) {blank_cols}. "
            "Every column must have a non-empty name."
        )

    if df.columns.duplicated().any():
        dupes = [str(c) for c in df.columns[df.columns.duplicated()].unique()]
        raise DatasetValidationError(
            f"Dataset contains duplicate column name(s): {', '.join(dupes)}."
        )

    n_rows, n_cols = df.shape
    if n_cols < min_cols:
        raise DatasetValidationError(
            f"Dataset must have at least {min_cols} columns (found {n_cols})."
        )
    if n_rows == 0:
        raise DatasetValidationError("Dataset contains headers only and 0 data rows.")
    if n_rows < min_rows:
        raise DatasetValidationError(
            f"Dataset must have at least {min_rows} rows for reliable splitting "
            f"and model evaluation (found {n_rows})."
        )

    warnings: list[str] = []
    dup_count = int(df.duplicated().sum())
    if dup_count > 0:
        warnings.append(
            f"Dataset contains {dup_count} exact duplicate row(s) "
            f"({dup_count / n_rows * 100:.1f}% of rows)."
        )
    return warnings


def load_and_validate_csv(
    source: Any,
    max_file_size_mb: float = DEFAULT_MAX_FILE_SIZE_MB,
    min_rows: int = MIN_ROWS,
    min_cols: int = MIN_COLS,
) -> tuple[pd.DataFrame, list[str]]:
    """Load a CSV file or file-like object and validate its structure.

    Returns (dataframe, warnings). Raises DatasetValidationError on invalid inputs.
    """
    raw_bytes = _read_raw_bytes(source, max_file_size_mb=max_file_size_mb)
    if len(raw_bytes.strip()) == 0:
        raise DatasetValidationError("The uploaded CSV file is empty.")

    try:
        decoded_text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise DatasetValidationError(
            "Unable to decode file as UTF-8 text. Please upload a valid UTF-8 CSV file."
        ) from exc

    _validate_raw_csv_header(decoded_text)

    try:
        df = pd.read_csv(io.StringIO(decoded_text))
    except pd.errors.EmptyDataError as exc:
        raise DatasetValidationError("The CSV file contains no data to parse.") from exc
    except pd.errors.ParserError as exc:
        raise DatasetValidationError(f"Malformed CSV file: {exc}") from exc
    except Exception as exc:
        raise DatasetValidationError(f"Failed to read CSV file: {exc}") from exc

    warnings = validate_dataframe(df, min_rows=min_rows, min_cols=min_cols)
    return df, warnings
