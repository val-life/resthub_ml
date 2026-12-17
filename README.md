# ReST Hub ML service

This folder is the complete standalone inference service. It contains only the API, runtime inference code, model bundle, strategy descriptions, and deployment files. Training notebooks, datasets, and experiment outputs stay in the model development project.

For the vendor API contract and request examples, see [handoff.md](handoff.md).

## Layout

- `app.py` exposes the FastAPI endpoints.
- `adapter.py` maps the web backend's assessment payload to model inputs and formats the response.
- `inference/` contains the shared schema, input cleaning, feature engineering, model loading, scoring, and selection logic.
- `artifacts/` contains `manifest.json` and the three runtime model files: `content_models.joblib`, `neighbor_store.joblib`, and `stage1_family_counts.cbm`. The manifest checks each artifact hash at startup.
- `strategy_catalog.json` provides recommendation descriptions returned by the API.
- `requirements.txt`, `Dockerfile`, and `.dockerignore` define the deployment environment.

The reference profiles inside `artifacts/neighbor_store.joblib` are part of the deployed model. Keep the service folder and container image private.

The saved neighbor bundle records an older `stage2.neighbors` Python module path. `inference/pickle_compat.py` maps that path to the current implementation at load time, so the model files can stay unchanged while the source no longer needs stage-named folders.

## Run locally

Use Python 3.11 or newer:

~~~powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
~~~

Set `ML_SERVICE_TOKEN` to the same secret used by the web backend, then start the server:

~~~powershell
python app.py
~~~

By default, the local server listens on `127.0.0.1:8001`. Set `ML_SERVICE_HOST` and `ML_SERVICE_PORT` to override it.

## Run in a container

Build from this directory so only the standalone service is the Docker build context:

~~~sh
docker build -t resthub-ml .
docker run --rm -p 8001:8001 --env-file .env resthub-ml
~~~

The container binds to `0.0.0.0` and uses the platform `PORT` variable when set, falling back to `ML_SERVICE_PORT` or `8001`. `.env` is excluded from the image and should not be uploaded with the source folder. Configure `ML_SERVICE_TOKEN` as a production secret and set the backend's `ML_SERVICE_URL` to the deployed service URL.

## Endpoints

- `GET /health` reports ready only when the model bundle is loaded and `ML_SERVICE_TOKEN` is configured. The response retains the `stage1_loaded` and `stage2_loaded` fields expected by the existing web backend.
- `POST /predict` requires a Bearer token matching `ML_SERVICE_TOKEN` and accepts the nested request sent by `backend/ml_client.py`.
- `POST /stage2/availability` reports the Stage-2 model status for clients that use it. The web backend login gate uses `GET /health` and requires both `stage1_loaded` and `stage2_loaded`.

The adapter maps the web request to the 38 model fields. The gender mapping assumes Male=1, Female=2, and Other=3; the source confirms Other=3 but does not document the order of codes 1 and 2. First-round dominant style, self-response, other-response, and q2_4 rating fields are not used by the model.

Set the same long random `ML_SERVICE_TOKEN` in `backend/.env` and `ml_server/.env`. Without it, predictions cannot be authenticated; `/health` returns 503 so the frontend readiness check stays unavailable.

The legacy response field `recommended_strategies[].probability` contains a hybrid within-family rank from 0 to 1. It is a ranking signal, not a calibrated probability.

## Dependency pins

`requirements.txt` pins the library versions used to create the joblib artifacts. Keep those versions aligned with the artifact manifest when rebuilding the deployment image.

The Docker build pins `python:3.11.18-slim-trixie`, runs `apt-get dist-upgrade -y -V` to apply Debian security updates before installing `libgomp1`, removes `pip`, `setuptools`, `wheel`, and `ensurepip` after installing `requirements.txt`, and runs as non-root `10001:0`.
