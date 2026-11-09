"""Feature engineering used by the production Stage 1 model."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .schema import (
    DASS_COLUMNS,
    FAMILY_NAMES,
    FAMILY_SYMPTOM_COLUMNS,
    FEATURE_COLUMNS,
    TRAQ_COLUMNS,
)


def _validated_base_frame(features: pd.DataFrame) -> pd.DataFrame:
    missing = [column for column in FEATURE_COLUMNS if column not in features.columns]
    extra = [column for column in features.columns if column not in FEATURE_COLUMNS]
    if missing or extra:
        raise ValueError(
            "Feature engineering accepts exactly the approved 38 inputs; "
            f"missing={missing}, extra={extra}."
        )
    return features.loc[:, list(FEATURE_COLUMNS)].copy()


def _numeric_block(frame: pd.DataFrame, columns: tuple[str, ...]) -> pd.DataFrame:
    return frame.loc[:, list(columns)].apply(pd.to_numeric, errors="coerce")


def _add_scale_summaries(
    output: pd.DataFrame,
    base: pd.DataFrame,
    prefix: str,
    columns: tuple[str, ...],
) -> pd.Series:
    values = _numeric_block(base, columns)
    maximum = values.max(axis=1)
    minimum = values.min(axis=1)
    total = values.sum(axis=1, min_count=1)
    summaries = {
        "total": total,
        "mean": values.mean(axis=1),
        "max": maximum,
        "min": minimum,
        "range": maximum - minimum,
        "std": values.std(axis=1, ddof=0),
        "answered": values.count(axis=1).astype(float),
    }
    for suffix, values_by_row in summaries.items():
        output[f"{prefix}_{suffix}"] = values_by_row
    return total


def build_summary_features(features: pd.DataFrame) -> pd.DataFrame:
    """Return the ordered 73-feature frame expected by the Stage 1 model."""
    base = _validated_base_frame(features)
    summary = base.copy()
    family_totals: dict[str, pd.Series] = {}

    for family in FAMILY_NAMES:
        slug = family.lower()
        columns = FAMILY_SYMPTOM_COLUMNS[family]
        values = _numeric_block(base, columns)
        total = values.sum(axis=1, min_count=1)
        answered = values.count(axis=1).astype(float)
        positive_fraction = total.div(answered.where(answered.gt(0)))

        family_totals[family] = total
        summary[f"{slug}_symptom_total"] = total
        summary[f"{slug}_symptom_positive_fraction"] = positive_fraction
        summary[f"{slug}_symptom_answered"] = answered

    family_total_frame = pd.DataFrame(family_totals, index=base.index)
    all_symptom_total = family_total_frame.sum(axis=1, min_count=1)
    family_shares = family_total_frame.div(
        all_symptom_total.replace(0.0, np.nan),
        axis=0,
    )
    zero_symptom_rows = all_symptom_total.eq(0.0) & family_total_frame.notna().all(
        axis=1
    )
    family_shares.loc[zero_symptom_rows, :] = 0.0

    for family in FAMILY_NAMES:
        summary[f"{family.lower()}_symptom_share"] = family_shares[family]

    share_values = family_shares.to_numpy(dtype=float)
    complete_profiles = family_shares.notna().all(axis=1).to_numpy()
    sorted_shares = np.sort(
        np.where(np.isnan(share_values), -np.inf, share_values),
        axis=1,
    )
    top_share = sorted_shares[:, -1]
    with np.errstate(invalid="ignore"):
        top_two_margin = sorted_shares[:, -1] - sorted_shares[:, -2]
        share_range = sorted_shares[:, -1] - sorted_shares[:, 0]
    top_share[~complete_profiles] = np.nan
    top_two_margin[~complete_profiles] = np.nan
    share_range[~complete_profiles] = np.nan

    answered_symptom_items = sum(
        _numeric_block(base, columns).count(axis=1)
        for columns in FAMILY_SYMPTOM_COLUMNS.values()
    ).astype(float)
    summary["symptom_total_positive"] = all_symptom_total
    summary["symptom_positive_fraction"] = all_symptom_total.div(
        answered_symptom_items.where(answered_symptom_items.gt(0))
    )
    summary["symptom_family_share_top"] = top_share
    summary["symptom_family_share_margin"] = top_two_margin
    summary["symptom_family_share_range"] = share_range

    _add_scale_summaries(summary, base, "dass", DASS_COLUMNS)
    _add_scale_summaries(summary, base, "traq", TRAQ_COLUMNS)

    if len(summary.columns) != 73:
        raise RuntimeError(
            f"Expected 73 summary features, received {len(summary.columns)}."
        )
    return summary
