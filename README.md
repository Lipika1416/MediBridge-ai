# MediBridge AI – Render FastAPI backend

## Render settings
- Runtime: Python 3
- Build command: `pip install -r requirements.txt`
- Start command: `uvicorn main:app --host 0.0.0.0 --port $PORT`

Files required in the repository root:
- `main.py`
- `requirements.txt`
- `accident_demand_model.pkl`
- `historical_features.csv`

## Endpoints
- `GET /health`
- `GET /districts`
- `POST /predict` with `{"district":"Gurugram","year":2025,"month":2}`
- `POST /predict/features` with the five numerical feature values

`/predict` is a historical feature lookup for rows in the CSV (currently 2019–2025), not a forecast for dates absent from the file. For future months, calculate or forecast valid feature values and call `/predict/features`.

CORS allows the published Base44 origin. CORS is not API authentication; add an API key before exposing sensitive or costly endpoints.
