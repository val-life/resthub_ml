# ReST Hub ML server vendor handoff

This document describes the HTTP API for the current service in `ml_server/`. The previous `docker/resthub-ml.tar` bundle and `ml_service.app:app` command do not describe this version.

## Deployment configuration

Build the container from the `ml_server/` directory so the image includes the model files in `artifacts/` and `strategy_catalog.json`. The container starts `app:app` and listens on `PORT`, then `ML_SERVICE_PORT`, then port `8001`.

Set `ML_SERVICE_TOKEN` as a deployment secret. Do not use the placeholder in `.env.example`. The token configured in the ReST Hub backend must match the service token.

Use the deployed HTTPS origin as the base URL, for example `https://ml.example.com`. Do not add `/predict` to the base URL. For container build and run details, see [README.md](README.md).

## Endpoints

| Method and path | Authentication | Behavior |
|---|---|---|
| `GET /health` | None | Returns readiness and model version. Returns HTTP `503` until the model is loaded and `ML_SERVICE_TOKEN` is configured. |
| `POST /predict` | Bearer token | Accepts one assessment and returns three strategy recommendations. |
| `POST /stage2/availability` | Bearer token | Returns `{"state":"available"}` when the model is loaded, or `{"state":"unavailable"}` otherwise. It does not need a request body. |

The health response has this shape:

```json
{
  "status": "ok",
  "stage1_loaded": true,
  "stage2_loaded": true,
  "model_version": "stage1_73_full_data+stage2_latest"
}
```

Both `stage1_loaded` and `stage2_loaded` report whether the packaged predictor loaded. The health endpoint does not require a token.

## Send a prediction

Send one JSON object per assessment to `POST /predict`:

```http
POST /predict
Authorization: Bearer <ML_SERVICE_TOKEN>
Content-Type: application/json
```

The model reads 38 values from the following fields:

| JSON path | Fields and values |
|---|---|
| `student_meta` | `study_dept` as a string |
| `traq_scores` | `conform_please`, `boast_undermine`, `ruminate_obsess`, and `evade_disengage` as numbers |
| `demographics` | `brs_score`, `ace_score`, `dass_depression`, `dass_anxiety`, `dass_stress`, and `age` as numbers; `gender` and `medical_issue` as described below |
| `second_round` | `feeling_1` through `feeling_6` as numbers `0` or `1` |
| `third_round` | `body_1` through `body_6`, `thoughts_1` through `thoughts_7`, and `behavior_1` through `behavior_6` as numbers `0` or `1` |

### Complete request schema

The schema describes a complete assessment payload for vendor-side validation. The service itself accepts omitted fields and treats their values as missing. Extra fields are allowed because the web backend sends metadata and assessment fields that the model does not use.

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "title": "ReST Hub ML prediction request",
  "description": "Complete assessment payload. The ML service accepts missing fields, which remain missing during inference.",
  "type": "object",
  "required": [
    "student_meta",
    "traq_scores",
    "demographics",
    "second_round",
    "third_round"
  ],
  "properties": {
    "student_meta": {
      "type": "object",
      "required": ["study_dept"],
      "properties": {
        "study_dept": {"type": "string"},
        "student_id": {"type": "string"},
        "trainer_id": {"type": "string"}
      },
      "additionalProperties": true
    },
    "traq_scores": {
      "type": "object",
      "required": [
        "conform_please",
        "boast_undermine",
        "ruminate_obsess",
        "evade_disengage"
      ],
      "properties": {
        "conform_please": {"type": "integer", "minimum": 0},
        "boast_undermine": {"type": "integer", "minimum": 0},
        "ruminate_obsess": {"type": "integer", "minimum": 0},
        "evade_disengage": {"type": "integer", "minimum": 0}
      },
      "additionalProperties": true
    },
    "demographics": {
      "type": "object",
      "required": [
        "brs_score",
        "ace_score",
        "dass_depression",
        "dass_anxiety",
        "dass_stress",
        "age",
        "gender",
        "medical_issue"
      ],
      "properties": {
        "brs_score": {"type": "number", "minimum": 0},
        "ace_score": {"type": "number", "minimum": 0},
        "dass_depression": {"type": "number", "minimum": 0, "maximum": 42},
        "dass_anxiety": {"type": "number", "minimum": 0, "maximum": 42},
        "dass_stress": {"type": "number", "minimum": 0, "maximum": 42},
        "age": {"type": "number", "minimum": 1, "maximum": 120},
        "gender": {
          "type": "string",
          "enum": ["Male", "Female", "Other"]
        },
        "medical_issue": {
          "type": "string",
          "enum": ["Yes", "No"]
        }
      },
      "additionalProperties": true
    },
    "first_round": {
      "type": "object",
      "properties": {
        "dominant_style": {"type": "string"}
      },
      "additionalProperties": true
    },
    "second_round": {
      "type": "object",
      "required": [
        "feeling_1",
        "feeling_2",
        "feeling_3",
        "feeling_4",
        "feeling_5",
        "feeling_6"
      ],
      "properties": {
        "feeling_1": {"type": "integer", "enum": [0, 1]},
        "feeling_2": {"type": "integer", "enum": [0, 1]},
        "feeling_3": {"type": "integer", "enum": [0, 1]},
        "feeling_4": {"type": "integer", "enum": [0, 1]},
        "feeling_5": {"type": "integer", "enum": [0, 1]},
        "feeling_6": {"type": "integer", "enum": [0, 1]}
      },
      "additionalProperties": true
    },
    "third_round": {
      "type": "object",
      "required": [
        "body_1",
        "body_2",
        "body_3",
        "body_4",
        "body_5",
        "body_6",
        "thoughts_1",
        "thoughts_2",
        "thoughts_3",
        "thoughts_4",
        "thoughts_5",
        "thoughts_6",
        "thoughts_7",
        "behavior_1",
        "behavior_2",
        "behavior_3",
        "behavior_4",
        "behavior_5",
        "behavior_6"
      ],
      "properties": {
        "body_1": {"type": "integer", "enum": [0, 1]},
        "body_2": {"type": "integer", "enum": [0, 1]},
        "body_3": {"type": "integer", "enum": [0, 1]},
        "body_4": {"type": "integer", "enum": [0, 1]},
        "body_5": {"type": "integer", "enum": [0, 1]},
        "body_6": {"type": "integer", "enum": [0, 1]},
        "thoughts_1": {"type": "integer", "enum": [0, 1]},
        "thoughts_2": {"type": "integer", "enum": [0, 1]},
        "thoughts_3": {"type": "integer", "enum": [0, 1]},
        "thoughts_4": {"type": "integer", "enum": [0, 1]},
        "thoughts_5": {"type": "integer", "enum": [0, 1]},
        "thoughts_6": {"type": "integer", "enum": [0, 1]},
        "thoughts_7": {"type": "integer", "enum": [0, 1]},
        "behavior_1": {"type": "integer", "enum": [0, 1]},
        "behavior_2": {"type": "integer", "enum": [0, 1]},
        "behavior_3": {"type": "integer", "enum": [0, 1]},
        "behavior_4": {"type": "integer", "enum": [0, 1]},
        "behavior_5": {"type": "integer", "enum": [0, 1]},
        "behavior_6": {"type": "integer", "enum": [0, 1]}
      },
      "additionalProperties": true
    }
  },
  "additionalProperties": true
}
```

Use `"Male"`, `"Female"`, or `"Other"` for `demographics.gender`. The service maps these values to `1`, `2`, and `3`, respectively. The Male and Female code order is an assumption in the adapter.

Use `"Yes"` or `"No"` for `demographics.medical_issue`. The service also accepts boolean and numeric equivalents.

The following example includes all 38 model inputs:

```json
{
  "student_meta": {
    "study_dept": "Engineering"
  },
  "traq_scores": {
    "conform_please": 12,
    "boast_undermine": 8,
    "ruminate_obsess": 15,
    "evade_disengage": 10
  },
  "demographics": {
    "brs_score": 3.2,
    "ace_score": 2,
    "dass_depression": 8,
    "dass_anxiety": 6,
    "dass_stress": 10,
    "age": 21,
    "gender": "Male",
    "medical_issue": "No"
  },
  "second_round": {
    "feeling_1": 1,
    "feeling_2": 0,
    "feeling_3": 1,
    "feeling_4": 0,
    "feeling_5": 1,
    "feeling_6": 0
  },
  "third_round": {
    "body_1": 1,
    "body_2": 1,
    "body_3": 0,
    "body_4": 0,
    "body_5": 1,
    "body_6": 0,
    "thoughts_1": 1,
    "thoughts_2": 0,
    "thoughts_3": 1,
    "thoughts_4": 0,
    "thoughts_5": 1,
    "thoughts_6": 0,
    "thoughts_7": 0,
    "behavior_1": 0,
    "behavior_2": 1,
    "behavior_3": 0,
    "behavior_4": 0,
    "behavior_5": 1,
    "behavior_6": 0
  }
}
```

The service accepts partial input, but omitted model values stay missing. Do not replace unanswered questions with `0` unless `0` is the recorded answer. The input cleaner also treats unparseable numeric values, binary values outside `0` or `1`, DASS values outside `0` to `42`, and ages outside `1` to `120` as missing.

`student_meta.student_id`, `student_meta.trainer_id`, `first_round`, and the `self_*`, `others_*`, and `q2_4_*` fields in `second_round` are accepted for backend compatibility but do not affect the model prediction.

## Prediction response

The response contains exactly three recommendations:

| JSON path | Type and meaning |
|---|---|
| `recommended_strategies[].strategy` | Strategy ID string from `"101"` through `"119"` |
| `recommended_strategies[].description` | Description from `strategy_catalog.json` |
| `recommended_strategies[].probability` | Number from `0` to `1`; a hybrid rank within a strategy family, not a calibrated probability |
| `model_version` | Model version string |
| `feature_summary.stage1_family_counts` | Integer counts for `Feeling`, `Body`, `Thought`, and `Behaviour`; the counts total three |
| `feature_summary.score_type` | Always `"hybrid_within_family_rank"` |
| `feature_summary.score_semantics` | Explains that higher scores rank ahead within a family and are not calibrated probabilities |

Example response:

```json
{
  "recommended_strategies": [
    {
      "strategy": "101",
      "description": "<strategy description from the catalog>",
      "probability": 0.73
    },
    {
      "strategy": "106",
      "description": "<strategy description from the catalog>",
      "probability": 0.46
    },
    {
      "strategy": "110",
      "description": "<strategy description from the catalog>",
      "probability": 0.83
    }
  ],
  "model_version": "stage1_73_full_data+stage2_latest",
  "feature_summary": {
    "stage1_family_counts": {
      "Feeling": 1,
      "Body": 1,
      "Thought": 1,
      "Behaviour": 0
    },
    "score_type": "hybrid_within_family_rank",
    "score_semantics": "The legacy probability field contains a 0-1 hybrid within-family rank. Higher values rank ahead within a family; they are not calibrated probabilities."
  }
}
```

The response uses example IDs, scores, and placeholder descriptions. A real response includes the full description from `strategy_catalog.json`.

Recommendations are returned in ascending strategy ID order, not score order. Do not compare `probability` values across different families. The direct ML response does not include a family for each recommendation.

## Errors

Error responses use a JSON `detail` field.

| HTTP status | Meaning |
|---|---|
| `401` | The bearer token is missing, malformed, or invalid. |
| `422` | The request body is invalid or assessment values cannot be processed. |
| `503` | The service token is not configured, or the model is unavailable. |
| `500` | An unexpected prediction failure occurred. |

`GET /health` returns `503` when the service is not ready. Check that the model bundle loaded and that `ML_SERVICE_TOKEN` is configured before sending predictions.
