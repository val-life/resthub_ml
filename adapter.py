"""Translate the web assessment schema into the current model contract."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any


STRATEGY_IDS = tuple(str(strategy_id) for strategy_id in range(101, 120))
FAMILY_NAMES = ("Feeling", "Body", "Thought", "Behaviour")
SCORE_SEMANTICS = (
    "The legacy probability field contains a 0-1 hybrid within-family rank. "
    "Higher values rank ahead within a family; they are not calibrated probabilities."
)

# Assumed source coding for the web form's Male/Female/Other options.
_GENDER_CODES = {
    "1": "1",
    "1.0": "1",
    "male": "1",
    "m": "1",
    "2": "2",
    "2.0": "2",
    "female": "2",
    "f": "2",
    "3": "3",
    "3.0": "3",
    "other": "3",
    "others": "3",
}


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _gender_code(value: Any) -> str | None:
    if value is None:
        return None
    return _GENDER_CODES.get(str(value).strip().casefold())


def _medical_history_value(value: Any) -> int | None:
    if isinstance(value, bool):
        return int(value)
    normalized = str(value).strip().casefold() if value is not None else ""
    if normalized in {"yes", "y", "true", "1", "1.0"}:
        return 1
    if normalized in {"no", "n", "false", "0", "0.0"}:
        return 0
    return None


def assessment_to_model_record(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Map one nested web request to the model's 38 raw fields.

    Missing inputs stay missing so the shared Stage 1 cleaner can apply the
    same missing-value rules used during training.
    """
    student_meta = _mapping(payload.get("student_meta"))
    traq_scores = _mapping(payload.get("traq_scores"))
    demographics = _mapping(payload.get("demographics"))
    second_round = _mapping(payload.get("second_round"))
    third_round = _mapping(payload.get("third_round"))

    record: dict[str, Any] = {}
    for index in range(1, 7):
        record[f"2.1.{index}"] = second_round.get(f"feeling_{index}")
    for index in range(1, 7):
        record[f"3.1.{index}"] = third_round.get(f"body_{index}")
    for index in range(1, 8):
        record[f"3.2.{index}"] = third_round.get(f"thoughts_{index}")
    for index in range(1, 7):
        record[f"3.3.{index}"] = third_round.get(f"behavior_{index}")

    record.update(
        {
            "5.5": demographics.get("dass_depression"),
            "5.6": demographics.get("dass_anxiety"),
            "5.7": demographics.get("dass_stress"),
            "1.1": traq_scores.get("conform_please"),
            "1.2": traq_scores.get("boast_undermine"),
            "1.3": traq_scores.get("ruminate_obsess"),
            "1.4": traq_scores.get("evade_disengage"),
            "5.3": demographics.get("brs_score"),
            "5.4": demographics.get("ace_score"),
            "5.8": demographics.get("age"),
            "6": _medical_history_value(demographics.get("medical_issue")),
            "5.9": _gender_code(demographics.get("gender")),
            "6.1": student_meta.get("study_dept"),
        }
    )
    return record


def load_strategy_catalog(path: str | Path) -> dict[str, dict[str, str]]:
    """Load descriptions and require an entry for every Stage 2 strategy ID."""
    catalog_data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(catalog_data, dict):
        raise ValueError("Strategy catalog must be an object grouped by family.")

    catalog: dict[str, dict[str, str]] = {}
    for strategies in catalog_data.values():
        if not isinstance(strategies, list):
            raise ValueError("Each strategy family in the catalog must be a list.")
        for item in strategies:
            if not isinstance(item, dict):
                raise ValueError("Strategy catalog entries must be objects.")
            strategy_id = str(item.get("strat_code", "")).strip()
            if not strategy_id or strategy_id in catalog:
                raise ValueError("Strategy catalog has a missing or duplicate code.")
            catalog[strategy_id] = {
                "description": str(item.get("strat_desc", "")).strip(),
            }

    if set(catalog) != set(STRATEGY_IDS):
        raise ValueError("Strategy catalog must contain exactly strategy IDs 101-119.")
    return catalog


def prediction_response(
    batch: Any,
    strategy_catalog: Mapping[str, Mapping[str, str]],
    model_version: str,
) -> dict[str, Any]:
    """Adapt a one-row Stage 2 result to the existing web response schema."""
    if len(batch.selected_strategy_ids) != 1 or len(batch.family_counts) != 1:
        raise ValueError("The web response adapter accepts exactly one prediction row.")

    row_index = batch.selected_strategy_ids.index[0]
    selected_ids = sorted(
        (str(strategy_id) for strategy_id in batch.selected_strategy_ids.iloc[0]),
        key=int,
    )
    if len(selected_ids) != 3 or len(set(selected_ids)) != 3:
        raise ValueError("Stage 2 must return exactly three unique strategy IDs.")

    family_counts = {
        family: int(batch.family_counts.loc[row_index, family])
        for family in FAMILY_NAMES
    }
    recommendations = []
    for strategy_id in selected_ids:
        score = float(batch.hybrid_rank_scores.loc[row_index, strategy_id])
        recommendations.append(
            {
                "strategy": strategy_id,
                "description": strategy_catalog[strategy_id]["description"],
                "probability": score,
            }
        )

    return {
        "recommended_strategies": recommendations,
        "model_version": model_version,
        "feature_summary": {
            "stage1_family_counts": family_counts,
            "score_type": "hybrid_within_family_rank",
            "score_semantics": SCORE_SEMANTICS,
        },
    }
