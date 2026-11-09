from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from .schema import (
    COMPOSITION_VECTORS,
    FAMILY_NAMES,
    FEATURE_COLUMNS,
)
from .features import build_summary_features
from .inputs import clean_feature_frame


SERVER_DIR = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = SERVER_DIR / "artifacts" / "stage1_family_counts.cbm"
CATEGORICAL_COLUMNS = ("5.9", "6", "6.1")

COMPOSITION_ARRAY = np.asarray(COMPOSITION_VECTORS, dtype=int)


def prepare_model_input(records: pd.DataFrame) -> pd.DataFrame:
    """Clean raw records and construct the model's ordered 73-feature frame.

    All 38 approved raw columns are required. Additional columns are ignored,
    including labels 101-119 and the separate-experiment columns 120-129.
    Missing or invalid input values follow the Stage 1 cleaning rules.
    """
    if not isinstance(records, pd.DataFrame):
        raise TypeError("records must be a pandas DataFrame.")
    if records.empty:
        raise ValueError("records must contain at least one row.")

    base, _ = clean_feature_frame(records)
    if tuple(base.columns) != tuple(FEATURE_COLUMNS):
        raise RuntimeError(
            "The cleaned 38-column input order differs from the model schema."
        )

    summary = build_summary_features(base)
    if len(summary.columns) != 73:
        raise RuntimeError(f"Expected 73 model inputs, received {len(summary.columns)}.")

    model_input = summary.copy()
    for column in CATEGORICAL_COLUMNS:
        model_input[column] = model_input[column].map(
            lambda value: "__MISSING__" if pd.isna(value) else str(value)
        )
    for column in model_input.columns:
        if column not in CATEGORICAL_COLUMNS:
            model_input[column] = pd.to_numeric(
                model_input[column], errors="coerce"
            ).astype(float)
    return model_input


def decode_class_predictions(predictions: Any) -> np.ndarray:
    """Map encoded composition-class predictions to four integer family counts."""
    raw = np.asarray(predictions).reshape(-1)
    try:
        numeric = raw.astype(float)
    except (TypeError, ValueError) as exc:
        raise ValueError("The model returned non-numeric composition class labels.") from exc
    if not np.isfinite(numeric).all() or not np.equal(numeric, np.floor(numeric)).all():
        raise ValueError("The model returned invalid composition class labels.")
    class_indices = numeric.astype(int)
    if np.any(class_indices < 0) or np.any(class_indices >= len(COMPOSITION_ARRAY)):
        raise ValueError("The model returned an unknown composition class index.")
    counts = COMPOSITION_ARRAY[class_indices]
    if counts.ndim != 2 or counts.shape[1] != len(FAMILY_NAMES):
        raise RuntimeError("The decoded family-count output has an invalid shape.")
    if np.any(counts < 0) or not np.all(counts.sum(axis=1) == 3):
        raise RuntimeError("Predicted family counts must be nonnegative and sum to three.")
    return counts


class Stage1FamilyCountPredictor:
    """Load the 73-input Stage 1 model and predict four family counts per row."""

    def __init__(self, model_path: str | Path = DEFAULT_MODEL_PATH) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Stage 1 model artifact not found: {self.model_path}"
            )
        self.model = CatBoostClassifier()
        self.model.load_model(str(self.model_path))

    def predict_counts(self, records: pd.DataFrame) -> pd.DataFrame:
        """Return Feeling/Body/Thought/Behaviour counts in the input row order."""
        model_input = prepare_model_input(records)
        class_predictions = self.model.predict(model_input)
        counts = decode_class_predictions(class_predictions)
        return pd.DataFrame(
            counts,
            columns=list(FAMILY_NAMES),
            index=records.index,
        )


def predict_family_counts(
    records: pd.DataFrame,
    model_path: str | Path = DEFAULT_MODEL_PATH,
) -> pd.DataFrame:
    """Convenience function for one-off predictions using the saved artifact."""
    return Stage1FamilyCountPredictor(model_path).predict_counts(records)
