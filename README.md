# Gusto - Intelligent Menu Engineering & Demand Forecasting

This repository contains an end-to-end data pipeline and operations dashboard for tracking sales, forecasting inventory demand, and mitigating stockouts.

The application aggregates raw receipt matrices (Swedish POS logs) into daily sales data, builds an XGBoost forecasting model, and exposes it through a FastAPI backend and a Streamlit frontend viewport.

---

## System Architecture

```
                       [Kvitton.xls raw transactions]
                                     │
                                     ▼
                      [SQLite / PostgreSQL Database]
                                     │
                                     ▼
                            [DuckDB OLAP Engine]
                                     │
                                     ▼
                           [XGBoost ML Pipeline]
                                     │
                                     ▼
                            [FastAPI Backend]
                                     │
                                     ▼
                          [Streamlit Dashboard]
```

### Components:
1. **Ingestion & DB landing zone** ([ingest.py](ingestion/ingest.py)): Standardizes raw transactional entries, parses timestamps, and loads them in batches. Defaults to SQLite for local development, fallback configured to PostgreSQL for containerized deployments.
2. **Analytical Engine** ([sync_to_olap.py](ingestion/sync_to_olap.py)): Synchronizes database transactions into DuckDB, grouping sales by date, item, and shift window (Lunch vs. Dinner).
3. **ML Forecasting Pipeline** ([train.py](models/train.py)): Extracts day-of-week, weekend flags, and 3-day/7-day rolling sales averages (with a 1-day shift to prevent data leakage). trains an XGBRegressor to predict demand, evaluated with 5-fold Time-Series Cross Validation.
4. **Backend REST API** ([main.py](backend/main.py)): FastAPI backend serving demand forecasts (`/predict`) and calculating stock safety thresholds based on historical standard deviation (`/inventory-alerts`).
5. **Operations Dashboard** ([app.py](frontend/app.py)): Streamlit dashboard displaying visual analytics (Plotly charts) and dynamic stockout warnings (OK, REORDER, CRITICAL alerts).

---

## Getting Started

### 1. Requirements
Ensure Python 3.11+ is installed.

### 2. Setup and Local Run
In the root directory, create a virtual environment, install dependencies, and run scripts:

```powershell
# Create venv and install packages
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# Run data ingestion & DuckDB sync
python ingestion/ingest.py
python ingestion/sync_to_olap.py

# Train models
python models/train.py

# Start Backend API
.\.venv\Scripts\uvicorn.exe backend.main:app --host 127.0.0.1 --port 8000

# Start Frontend Dashboard (separate terminal)
.\.venv\Scripts\streamlit.exe run frontend/app.py --server.port 8501
```

Access the dashboard at [http://localhost:8501](http://localhost:8501).

### 3. Docker Run (Production)
To spin up the entire PostgreSQL, Ingestion, FastAPI, and Streamlit stack:
```bash
docker-compose up --build
```
This automatically initializes the database, ingests the data, trains the model, and launches both services.
