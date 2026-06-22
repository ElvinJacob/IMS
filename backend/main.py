import os
import sys
import pickle
import numpy as np
import pandas as pd
import duckdb
from datetime import datetime, timedelta
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel
from typing import List, Optional

# Adjust Python path to include parent directory
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

app = FastAPI(
    title="Intelligent Menu Engineering & Demand Forecasting API",
    description="Production-grade API for menu item demand forecasting and inventory safety thresholds.",
    version="1.0.0"
)

MODEL_PATH = os.getenv("MODEL_PATH", "assets/demand_model.pkl")
DUCKDB_PATH = os.getenv("DUCKDB_PATH", "data/analytics.db")

# Global variables to store loaded model and pipeline
model = None
pipeline = None
metrics = None

@app.on_event("startup")
def startup_event():
    global model, pipeline, metrics
    print(f"Loading model registry from {MODEL_PATH}...")
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model file {MODEL_PATH} not found. Please run training first.")
        # We won't crash the server start, but endpoints will raise error if model is None
        return
        
    try:
        with open(MODEL_PATH, "rb") as f:
            payload = pickle.load(f)
            model = payload["model"]
            pipeline = payload["pipeline"]
            metrics = payload["metrics"]
        print("Model registry loaded successfully.")
    except Exception as e:
        print(f"Error loading model registry: {e}")

class TelemetryItem(BaseModel):
    item_code: str
    current_stock: float

class InventoryAlert(BaseModel):
    item_code: str
    item_name: str
    predicted_demand: float
    safety_stock_threshold: float
    current_stock: float
    status: str  # OK, REORDER, CRITICAL
    alert_message: str

def get_duckdb_conn():
    if not os.path.exists(DUCKDB_PATH):
        raise HTTPException(status_code=500, detail="DuckDB analytics database not found. Please run sync_to_olap first.")
    return duckdb.connect(DUCKDB_PATH, read_only=True)

def compute_dynamic_rolling_features(duck_conn, item_code, shift_window, target_date_str):
    """
    Computes the 3-day and 7-day rolling sales average for a given item and shift window
    up to (but not including) target_date. Gaps in sales are filled with 0.
    """
    target_dt = pd.to_datetime(target_date_str)
    start_dt = target_dt - timedelta(days=10) # Look back 10 days to cover 7-day window
    
    # Query sales in range
    query = """
        SELECT date, total_quantity 
        FROM daily_shift_sales 
        WHERE item_code = ? AND shift_window = ? AND date >= ? AND date < ?
        ORDER BY date ASC;
    """
    res = duck_conn.execute(query, (item_code, shift_window, start_dt.strftime("%Y-%m-%d"), target_dt.strftime("%Y-%m-%d"))).fetchdf()
    
    # Create complete index for lookback period
    lookback_dates = pd.date_range(start=start_dt, end=target_dt - timedelta(days=1), freq='D')
    
    if res.empty:
        # No historical sales in this window, assume 0
        return 0.0, 0.0
        
    res['date'] = pd.to_datetime(res['date'])
    res_indexed = res.set_index('date').reindex(lookback_dates).fillna(0.0)
    
    rolling_3 = res_indexed['total_quantity'].tail(3).mean()
    rolling_7 = res_indexed['total_quantity'].tail(7).mean()
    
    return float(np.nan_to_num(rolling_3)), float(np.nan_to_num(rolling_7))

@app.get("/predict")
def predict_demand(
    item_code: str = Query(..., description="The menu item code, or 'all' to forecast all items"),
    date: str = Query(..., description="Target date for forecasting (YYYY-MM-DD)"),
    shift_window: str = Query(..., description="Shift Window: 'Lunch' or 'Dinner'")
):
    if model is None or pipeline is None:
        raise HTTPException(status_code=500, detail="Model is not loaded on server. Please ensure training is completed.")
        
    # Validate date
    try:
        target_dt = datetime.strptime(date, "%Y-%m-%d")
    except ValueError:
        raise HTTPException(status_code=400, detail="Date format must be YYYY-MM-DD")
        
    if shift_window not in ["Lunch", "Dinner"]:
        raise HTTPException(status_code=400, detail="shift_window must be 'Lunch' or 'Dinner'")
        
    duck_conn = get_duckdb_conn()
    
    # Determine item codes
    if item_code.lower() == "all":
        # Get all distinct active items in history
        items_res = duck_conn.execute("SELECT DISTINCT item_code, item_name FROM daily_shift_sales;").fetchdf()
        items = list(items_res.itertuples(index=False))
    else:
        # Check if item exists
        item_res = duck_conn.execute("SELECT DISTINCT item_name FROM daily_shift_sales WHERE item_code = ? LIMIT 1;", (item_code,)).fetchone()
        if not item_res:
            duck_conn.close()
            raise HTTPException(status_code=404, detail=f"Item code {item_code} not found in historical data.")
        items = [(item_code, item_res[0])]
        
    predictions = []
    day_of_week = target_dt.weekday()
    is_weekend = 1 if day_of_week in [5, 6] else 0
    shift_window_numeric = 1 if shift_window == "Lunch" else 0
    
    for code, name in items:
        # Compute rolling features dynamically
        r3, r7 = compute_dynamic_rolling_features(duck_conn, code, shift_window, date)
        
        # Build features dataframe matching pipeline feature cols
        # Order: ['day_of_week', 'is_weekend', 'rolling_mean_3', 'rolling_mean_7', 'shift_window_numeric']
        features = pd.DataFrame([{
            'day_of_week': day_of_week,
            'is_weekend': is_weekend,
            'rolling_mean_3': r3,
            'rolling_mean_7': r7,
            'shift_window_numeric': shift_window_numeric
        }])
        
        pred_val = model.predict(features)[0]
        pred_val = float(np.clip(pred_val, 0, None))
        
        predictions.append({
            "item_code": code,
            "item_name": name,
            "predicted_quantity": round(pred_val, 2),
            "features_used": {
                "rolling_mean_3": round(r3, 2),
                "rolling_mean_7": round(r7, 2),
                "is_weekend": bool(is_weekend)
            }
        })
        
    duck_conn.close()
    
    return {
        "date": date,
        "shift_window": shift_window,
        "predictions": predictions
    }

@app.post("/inventory-alerts", response_model=List[InventoryAlert])
def get_inventory_alerts(
    telemetry: List[TelemetryItem],
    date: Optional[str] = Query(None, description="Inference date (YYYY-MM-DD). Defaults to tomorrow."),
    shift_window: str = Query("Lunch", description="Shift Window: 'Lunch' or 'Dinner'")
):
    if not date:
        date = (datetime.now() + timedelta(days=1)).strftime("%Y-%m-%d")
        
    # Get predictions for all items in telemetry
    predictions_map = {}
    duck_conn = get_duckdb_conn()
    
    for item in telemetry:
        try:
            pred_res = predict_demand(item_code=item.item_code, date=date, shift_window=shift_window)
            if pred_res["predictions"]:
                predictions_map[item.item_code] = pred_res["predictions"][0]
        except HTTPException:
            # Skip items not found or on model errors
            continue
            
    alerts = []
    for item in telemetry:
        if item.item_code not in predictions_map:
            continue
            
        pred_info = predictions_map[item.item_code]
        pred_demand = pred_info["predicted_quantity"]
        item_name = pred_info["item_name"]
        
        # Calculate dynamic safety threshold: pred_demand + 1.96 * std_dev
        # Get historical sales std dev for this item and shift window
        std_res = duck_conn.execute("""
            SELECT stddev_pop(total_quantity), avg(total_quantity)
            FROM daily_shift_sales 
            WHERE item_code = ? AND shift_window = ?;
        """, (item.item_code, shift_window)).fetchone()
        
        std_dev = std_res[0] if std_res and std_res[0] is not None else 0.0
        avg_demand = std_res[1] if std_res and std_res[1] is not None else 0.0
        
        # Safety stock threshold is the value above which we are 95% confident demand will not exceed
        # If std_dev is 0, default safety margin is 20% of predicted demand or at least 2 units
        safety_margin = max(1.96 * std_dev, 0.2 * pred_demand, 2.0)
        safety_stock = pred_demand + safety_margin
        
        current_stock = item.current_stock
        
        # Determine status
        if current_stock < pred_demand:
            status = "CRITICAL"
            alert_message = f"Critical Stockout Risk! Predicted demand is {pred_demand:.1f} but current stock is only {current_stock:.1f}. Procure immediately."
        elif current_stock < safety_stock:
            status = "REORDER"
            alert_message = f"Reorder Advisory. Stock level ({current_stock:.1f}) sits below the safety threshold ({safety_stock:.1f}) to guarantee service levels."
        else:
            status = "OK"
            alert_message = f"Stock level healthy. predicted={pred_demand:.1f}, safety_stock={safety_stock:.1f}, current={current_stock:.1f}."
            
        alerts.append(InventoryAlert(
            item_code=item.item_code,
            item_name=item_name,
            predicted_demand=round(pred_demand, 2),
            safety_stock_threshold=round(safety_stock, 2),
            current_stock=current_stock,
            status=status,
            alert_message=alert_message
        ))
        
    duck_conn.close()
    return alerts

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "duckdb_connected": os.path.exists(DUCKDB_PATH)
    }
