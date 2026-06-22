import os
import sys
import pickle
import numpy as np
import pandas as pd
import duckdb
from xgboost import XGBRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import root_mean_squared_error, mean_absolute_percentage_error

# Adjust Python path to include parent directory
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.pipeline import DemandFeaturePipeline

DUCKDB_PATH = os.getenv("DUCKDB_PATH", "data/analytics.db")
MODEL_REGISTRY_DIR = "assets"

# Custom metrics helpers for sklearn compat
def evaluate_model(y_true, y_pred):
    # Filter out zeros for MAPE to avoid division by zero
    mask = y_true > 0
    if np.sum(mask) == 0:
        mape = 0.0
    else:
        mape = mean_absolute_percentage_error(y_true[mask], y_pred[mask])
        
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    return rmse, mape

def train_and_serialize():
    print("Loading aggregated data from DuckDB for model training...")
    if not os.path.exists(DUCKDB_PATH):
        print(f"Error: DuckDB database not found at {DUCKDB_PATH}")
        sys.exit(1)
        
    duck_conn = duckdb.connect(DUCKDB_PATH)
    try:
        df_aggregated = duck_conn.execute("SELECT * FROM daily_shift_sales;").fetchdf()
    except Exception as e:
        print(f"Error reading from DuckDB: {e}")
        duck_conn.close()
        sys.exit(1)
    finally:
        duck_conn.close()
        
    print(f"Loaded {len(df_aggregated)} records.")
    
    # 1. Run Feature Engineering Pipeline
    pipeline = DemandFeaturePipeline()
    df_features = pipeline.build_features(df_aggregated)
    
    if df_features.empty:
        print("Error: Feature extraction returned an empty DataFrame.")
        sys.exit(1)
        
    # Sort chronologically for time-series validation
    df_features = df_features.sort_values('date').reset_index(drop=True)
    
    X = df_features[pipeline.feature_cols]
    y = df_features['total_quantity']
    
    print(f"Feature matrix shape: {X.shape}")
    print(f"Target vector shape: {y.shape}")
    
    # 2. Time-Series Cross Validation
    tscv = TimeSeriesSplit(n_splits=5)
    rmse_scores = []
    mape_scores = []
    
    print("\nRunning Time-Series Cross Validation...")
    for fold, (train_index, test_index) in enumerate(tscv.split(X)):
        X_train, X_test = X.iloc[train_index], X.iloc[test_index]
        y_train, y_test = y.iloc[train_index], y.iloc[test_index]
        
        model = XGBRegressor(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=5,
            random_state=42,
            n_jobs=-1
        )
        model.fit(X_train, y_train)
        
        preds = model.predict(X_test)
        # Clip negative predictions to 0 since demand cannot be negative
        preds = np.clip(preds, 0, None)
        
        rmse, mape = evaluate_model(y_test, preds)
        rmse_scores.append(rmse)
        mape_scores.append(mape)
        print(f"Fold {fold+1} | RMSE: {rmse:.4f} | MAPE: {mape * 100:.2f}%")
        
    print(f"\nMean CV RMSE: {np.mean(rmse_scores):.4f}")
    print(f"Mean CV MAPE: {np.mean(mape_scores) * 100:.2f}%")
    
    # 3. Train final model on full dataset
    print("\nTraining final model on full dataset...")
    final_model = XGBRegressor(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=5,
        random_state=42,
        n_jobs=-1
    )
    final_model.fit(X, y)
    
    # Calculate training metrics
    train_preds = np.clip(final_model.predict(X), 0, None)
    train_rmse, train_mape = evaluate_model(y, train_preds)
    print(f"Final Model Train RMSE: {train_rmse:.4f}")
    print(f"Final Model Train MAPE: {train_mape * 100:.2f}%")
    
    # 4. Serialize model and pipeline weights
    os.makedirs(MODEL_REGISTRY_DIR, exist_ok=True)
    model_path = os.path.join(MODEL_REGISTRY_DIR, "demand_model.pkl")
    
    payload = {
        "model": final_model,
        "pipeline": pipeline,
        "metrics": {
            "cv_rmse": float(np.mean(rmse_scores)),
            "cv_mape": float(np.mean(mape_scores)),
            "train_rmse": float(train_rmse),
            "train_mape": float(train_mape)
        }
    }
    
    try:
        with open(model_path, "wb") as f:
            pickle.dump(payload, f)
        print(f"Successfully serialized model registry to {model_path}")
    except Exception as e:
        print(f"Error serializing model: {e}")
        sys.exit(1)

if __name__ == "__main__":
    train_and_serialize()
