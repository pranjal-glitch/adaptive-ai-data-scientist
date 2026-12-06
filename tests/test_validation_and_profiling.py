"""Tests for dataset validation, profiling, ID/datetime detection, and target checks."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.core.preprocessing import prepare_modeling_data, validate_and_detect_target
from app.core.profiling import profile_dataset
from app.core.utils import DatasetValidationError, load_and_validate_csv

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_csv_validation_errors():
    # Empty file
    with pytest.raises(DatasetValidationError, match="empty"):
        load_and_validate_csv(io.BytesIO(b""))

    # Corrupt UTF-8 bytes
    with pytest.raises(DatasetValidationError, match="UTF-8"):
        load_and_validate_csv(io.BytesIO(b"\xff\xfe\x00\x00invalid"))

    # < 2 columns
    csv_one_col = "a\n" + "\n".join(str(i) for i in range(25))
    with pytest.raises(DatasetValidationError, match="at least 2 columns"):
        load_and_validate_csv(io.BytesIO(csv_one_col.encode("utf-8")))

    # < 20 rows (tiny dataset rejected)
    csv_tiny = "a,b\n" + "\n".join(f"{i},{i*2}" for i in range(10))
    with pytest.raises(DatasetValidationError, match="at least 20 rows"):
        load_and_validate_csv(io.BytesIO(csv_tiny.encode("utf-8")))

    # Duplicate column names
    csv_dupe = "feat,feat,target\n" + "\n".join(f"{i},{i},{i%2}" for i in range(25))
    with pytest.raises(DatasetValidationError, match="duplicate"):
        load_and_validate_csv(io.BytesIO(csv_dupe.encode("utf-8")))

    # Blank column name
    csv_blank = "feat, ,target\n" + "\n".join(f"{i},{i},{i%2}" for i in range(25))
    with pytest.raises(DatasetValidationError, match="blank"):
        load_and_validate_csv(io.BytesIO(csv_blank.encode("utf-8")))

    # File-size cap
    csv_valid = "a,b\n" + "\n".join(f"{i},{i%2}" for i in range(30))
    with pytest.raises(DatasetValidationError, match="exceeds"):
        load_and_validate_csv(io.BytesIO(csv_valid.encode("utf-8")), max_file_size_mb=0.00001)


def test_malformed_csv_parse_error():
    bad_csv = "col1,col2,col3\n" + "\n".join("1,2,3" for _ in range(20)) + '\n"unclosed_quote,2,3\n4,5,6\n'
    with pytest.raises(DatasetValidationError):
        load_and_validate_csv(io.BytesIO(bad_csv.encode("utf-8")))


def test_profiling_and_id_detection_real_datasets():
    titanic, _ = load_and_validate_csv(REPO_ROOT / "datasets" / "titanic.csv")
    prof_t = profile_dataset(titanic)
    assert prof_t.n_rows == 891
    assert prof_t.n_cols == 12
    assert prof_t.total_missing == 866
    assert "PassengerId" in prof_t.id_like_columns
    assert "Name" in prof_t.id_like_columns
    assert "Ticket" in prof_t.high_cardinality_columns
    assert "Cabin" in prof_t.high_cardinality_columns
    assert not prof_t.numeric_summary.empty

    house, _ = load_and_validate_csv(REPO_ROOT / "datasets" / "house-prices.csv")
    prof_h = profile_dataset(house)
    assert "Home" in prof_h.id_like_columns
    assert "Price" not in prof_h.id_like_columns
    assert "Brick" in prof_h.categorical_columns


def test_invalid_targets_and_feature_exclusion():
    df, _ = load_and_validate_csv(REPO_ROOT / "data" / "samples" / "invalid_targets_sample.csv")
    prof = profile_dataset(df)

    assert "order_item_id" in prof.id_like_columns
    assert "constant_flag" in prof.constant_columns
    assert "all_null_col" in prof.all_null_columns
    assert "created_at" in prof.datetime_columns

    for bad_target in ("order_item_id", "constant_flag", "all_null_col"):
        res = validate_and_detect_target(df, bad_target, profile=prof)
        assert not res.is_valid
        assert len(res.blocking_errors) >= 1

    prep = prepare_modeling_data(df, target_column="is_returned", profile=prof)
    assert "order_item_id" in prep.excluded_columns
    assert "constant_flag" in prep.excluded_columns
    assert "all_null_col" in prep.excluded_columns
    assert "created_at_year" in prep.X.columns
    assert "created_at_month" in prep.X.columns
    assert "created_at_dayofweek" in prep.X.columns
    assert "created_at_hour" in prep.X.columns
    assert "created_at" not in prep.X.columns


def test_target_warnings_and_overrides():
    rng = np.random.default_rng(42)
    df = pd.DataFrame(
        {
            "x1": rng.normal(size=120),
            "x2": rng.normal(size=120),
            "few_int": rng.integers(0, 5, size=120),
            "many_str": [f"cls_{i % 60}" for i in range(120)],
        }
    )
    prof = profile_dataset(df)

    # Regression override on <= 10 unique integer target requires warning + override
    reg_warn = validate_and_detect_target(
        df, "few_int", profile=prof, task_override="Regression", allow_override=False
    )
    assert not reg_warn.is_valid
    assert reg_warn.requires_override
    assert any("<= 10" in w for w in reg_warn.warnings)

    reg_ok = validate_and_detect_target(
        df, "few_int", profile=prof, task_override="Regression", allow_override=True
    )
    assert reg_ok.is_valid
    assert reg_ok.task_type == "Regression"

    # Classification with > 50 classes triggers warning + override
    cls_warn = validate_and_detect_target(
        df, "many_str", profile=prof, allow_override=False
    )
    assert not cls_warn.is_valid
    assert cls_warn.requires_override
    assert any("> 50" in w for w in cls_warn.warnings)

    cls_ok = validate_and_detect_target(
        df, "many_str", profile=prof, allow_override=True
    )
    assert cls_ok.is_valid
    assert cls_ok.task_type == "Classification"
