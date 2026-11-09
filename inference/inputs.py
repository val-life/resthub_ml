"""Input cleaning rules shared by the recommendation models."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .schema import (
    BINARY_FEATURE_COLUMNS,
    CATEGORICAL_COLUMNS,
    FEATURE_COLUMNS,
    NUMERIC_COLUMNS,
)


MISSING_TEXT = {"", "na", "n/a", "nan", "null", "none"}


def normalize_column_name(name: Any) -> str:
    if isinstance(name, (int, np.integer)):
        return str(int(name))
    if isinstance(name, (float, np.floating)) and np.isfinite(name) and float(name).is_integer():
        return str(int(name))
    return str(name).strip()


def normalize_headers(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result.columns = [normalize_column_name(column) for column in result.columns]
    duplicates = result.columns[result.columns.duplicated()].tolist()
    if duplicates:
        raise ValueError(f"Workbook contains duplicate normalized headers: {duplicates}")
    return result


def _clean_text(value: Any) -> str | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).replace("\u00a0", " ").strip()
    if text.casefold() in MISSING_TEXT:
        return None
    return text


def _is_missing_token(value: Any) -> bool:
    return _clean_text(value) is None


def _parse_numeric(value: Any, column: str) -> tuple[float, str | None]:
    text = _clean_text(value)
    if text is None:
        return np.nan, None

    normalized = text
    correction = None
    if column == "3.1.5" and normalized.casefold().startswith("1("):
        normalized = "1"
        correction = "1(Drink Alcohol) parsed as 1"
    elif column == "5.5" and normalized.upper() == "1O":
        normalized = "10"
        correction = "1O parsed as 10"

    try:
        return float(normalized), correction
    except (TypeError, ValueError):
        return np.nan, correction


def clean_feature_frame(
    frame: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Clean the required 38 inputs and return a per-column cleaning audit."""
    normalized = normalize_headers(frame)
    missing_columns = [
        column for column in FEATURE_COLUMNS if column not in normalized.columns
    ]
    if missing_columns:
        raise ValueError(f"Missing permitted input columns: {missing_columns}")

    cleaned = pd.DataFrame(index=normalized.index)
    audit_rows: list[dict[str, Any]] = []

    for column in NUMERIC_COLUMNS:
        raw = normalized[column]
        parsed_values: list[float] = []
        corrections = 0
        parse_failures = 0
        for value in raw.tolist():
            number, correction = _parse_numeric(value, column)
            parsed_values.append(number)
            corrections += int(correction is not None)
            parse_failures += int(not _is_missing_token(value) and np.isnan(number))

        values = pd.Series(parsed_values, index=raw.index, dtype=float)
        out_of_domain = pd.Series(False, index=raw.index)
        if column in BINARY_FEATURE_COLUMNS:
            out_of_domain = values.notna() & ~values.isin([0.0, 1.0])
        elif column in {"5.5", "5.6", "5.7"}:
            out_of_domain = values.notna() & ~values.between(0.0, 42.0)
        elif column == "5.8":
            out_of_domain = values.notna() & ~values.between(1.0, 120.0)
        values.loc[out_of_domain] = np.nan
        cleaned[column] = values

        missing_tokens = raw.map(
            lambda item: isinstance(item, str) and _clean_text(item) is None
        ).sum()
        audit_rows.append(
            {
                "column": column,
                "kind": "numeric",
                "source_blank_cells": int(raw.isna().sum()),
                "missing_text_tokens": int(missing_tokens),
                "repaired_values": int(corrections),
                "unparseable_values": int(parse_failures),
                "out_of_domain_values": int(out_of_domain.sum()),
                "cleaned_missing_values": int(values.isna().sum()),
            }
        )

    for column in CATEGORICAL_COLUMNS:
        raw = normalized[column]
        values: list[Any] = []
        invalid_codes = 0
        normalized_values = 0
        for value in raw.tolist():
            text = _clean_text(value)
            if text is None:
                values.append(np.nan)
                continue
            if column == "5.9":
                key = text.casefold()
                if key in {"1", "1.0"}:
                    value_out = "1"
                elif key in {"2", "2.0"}:
                    value_out = "2"
                elif key in {"3", "3.0", "other", "others"}:
                    value_out = "3"
                else:
                    invalid_codes += 1
                    values.append(np.nan)
                    continue
            else:
                if text.casefold() == "study dept":
                    invalid_codes += 1
                    values.append(np.nan)
                    continue
                value_out = text.upper()
            normalized_values += int(value_out != text)
            values.append(value_out)

        cleaned[column] = pd.Series(values, index=raw.index, dtype=object)
        audit_rows.append(
            {
                "column": column,
                "kind": "categorical",
                "source_blank_cells": int(raw.isna().sum()),
                "missing_text_tokens": int(
                    raw.map(
                        lambda item: isinstance(item, str)
                        and _clean_text(item) is None
                    ).sum()
                ),
                "repaired_values": int(normalized_values),
                "unparseable_values": 0,
                "out_of_domain_values": int(invalid_codes),
                "cleaned_missing_values": int(cleaned[column].isna().sum()),
            }
        )

    return cleaned.loc[:, list(FEATURE_COLUMNS)], pd.DataFrame(audit_rows)


def prepare_inference_features(records: pd.DataFrame) -> pd.DataFrame:
    """Clean records and retain the approved 38 raw fields in schema order."""
    if not isinstance(records, pd.DataFrame):
        raise TypeError("records must be a pandas DataFrame.")
    if records.empty:
        raise ValueError("records must contain at least one row.")

    cleaned, _ = clean_feature_frame(records)
    if tuple(cleaned.columns) != tuple(FEATURE_COLUMNS):
        raise RuntimeError("The cleaned input order differs from the shared schema.")
    return cleaned
