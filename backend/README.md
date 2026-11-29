# Molymatrix Python API

This folder contains the Python API for the existing Molymatrix React frontend.

## Files required together

- `api.py`
- `aqueous_solubility_model.joblib`
- `applicability_domain_metadata.json`
- `training_dataset.csv.xz`
- `requirements-api.txt`

## Local run (Python 3.12 recommended)

```bash
python -m venv .venv
# Windows:
.venv\\Scripts\\activate
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements-api.txt
uvicorn api:app --host 0.0.0.0 --port 8000
```

Check `http://localhost:8000/health` and API docs at `http://localhost:8000/docs`.

## Frontend connection

In `src/services/api.ts`, change:

```ts
const baseUrl = '';
```

to the deployed API origin, for example:

```ts
const baseUrl = 'https://YOUR-API-SERVICE.onrender.com';
```

Use your actual deployed backend URL, not the example placeholder. Rebuild/redeploy the React frontend after changing it.

## Deployment notes

Deploy this API as a Python web service (for example, Render or Railway), not as a Streamlit app process. Set the start command to:

```bash
uvicorn api:app --host 0.0.0.0 --port $PORT
```

Set `FRONTEND_ORIGINS` to your actual HTTPS frontend origin. For local testing use `http://localhost:5173`.

The model bundle was serialized with scikit-learn 1.6.1. Keep scikit-learn pinned to 1.6.1 for compatibility; do not upgrade it casually. Python 3.12 is recommended for this dependency set.

The API uses the original nine model features, returns real `predict_proba` values, calculates the same Morgan radius-2/2048-bit nearest-neighbour similarity against the 8,256-row training set, and returns 3D coordinates generated with RDKit ETKDGv3 and MMFF94/UFF when available.

The applicability-domain threshold is the supplied provisional value (0.333). It is a structural similarity heuristic, not a calibrated confidence score.
