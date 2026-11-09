"""Shared feature schema and fixed scoring settings for the inference runtime."""

from __future__ import annotations


FAMILY_NAMES = ("Feeling", "Body", "Thought", "Behaviour")
FAMILY_STRATEGIES = {
    "Feeling": tuple(str(code) for code in range(101, 106)),
    "Body": tuple(str(code) for code in range(106, 110)),
    "Thought": tuple(str(code) for code in range(110, 115)),
    "Behaviour": tuple(str(code) for code in range(115, 120)),
}
STRATEGY_IDS = tuple(str(code) for code in range(101, 120))

FAMILY_SYMPTOM_COLUMNS = {
    "Feeling": tuple(f"2.1.{item}" for item in range(1, 7)),
    "Body": tuple(f"3.1.{item}" for item in range(1, 7)),
    "Thought": tuple(f"3.2.{item}" for item in range(1, 8)),
    "Behaviour": tuple(f"3.3.{item}" for item in range(1, 7)),
}
DASS_COLUMNS = ("5.5", "5.6", "5.7")
TRAQ_COLUMNS = ("1.1", "1.2", "1.3", "1.4")
COLLABORATIVE_NUMERIC_COLUMNS = TRAQ_COLUMNS + ("5.3", "5.4", "5.8", "6")
COLLABORATIVE_CATEGORICAL_COLUMNS = ("5.9", "6.1")

CONTENT_COLUMNS = tuple(
    column
    for family in FAMILY_NAMES
    for column in FAMILY_SYMPTOM_COLUMNS[family]
) + DASS_COLUMNS
NUMERIC_COLUMNS = CONTENT_COLUMNS + COLLABORATIVE_NUMERIC_COLUMNS
CATEGORICAL_COLUMNS = COLLABORATIVE_CATEGORICAL_COLUMNS
FEATURE_COLUMNS = NUMERIC_COLUMNS + CATEGORICAL_COLUMNS
BINARY_FEATURE_COLUMNS = tuple(
    column
    for family in FAMILY_NAMES
    for column in FAMILY_SYMPTOM_COLUMNS[family]
) + ("6",)

COMPOSITION_VECTORS = tuple(
    (feeling, body, thought, 3 - feeling - body - thought)
    for feeling in range(4)
    for body in range(4 - feeling)
    for thought in range(4 - feeling - body)
)

CONTENT_FEATURES_BY_FAMILY = {
    family: tuple(FAMILY_SYMPTOM_COLUMNS[family]) + DASS_COLUMNS
    for family in FAMILY_NAMES
}
COLLABORATIVE_FEATURES = (
    COLLABORATIVE_NUMERIC_COLUMNS + COLLABORATIVE_CATEGORICAL_COLUMNS
)
STRATEGY_TO_FAMILY = {
    strategy_id: family
    for family, strategy_ids in FAMILY_STRATEGIES.items()
    for strategy_id in strategy_ids
}

NEIGHBOR_K = 30
NEIGHBOR_DISTANCE_DECAY = 4.0
NEIGHBOR_PRIOR_STRENGTH = 1.0
CONTENT_FUSION_WEIGHT = 0.5

assert len(FEATURE_COLUMNS) == 38
assert len(STRATEGY_IDS) == 19
assert len(COMPOSITION_VECTORS) == 20
assert all(sum(vector) == 3 for vector in COMPOSITION_VECTORS)
