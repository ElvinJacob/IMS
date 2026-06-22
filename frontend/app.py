import os
import sys
import streamlit as st
import pandas as pd
import numpy as np
import requests
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import duckdb
import pickle

# Adjust Python path to include parent directory
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Setup Page Configuration
st.set_page_config(
    page_title="GUSTO | Intelligent Menu Engineering & Demand Forecasting",
    page_icon="🍔",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for premium dark-mode styling and glassmorphism
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    /* Main Background & Card Styling */
    .stApp {
        background-color: #0b0c10;
        color: #c5c6c7;
    }
    
    .metric-card {
        background: linear-gradient(135deg, #1f2833 0%, #0b0c10 100%);
        border: 1px solid #45f3ff;
        border-radius: 12px;
        padding: 20px;
        box-shadow: 0 4px 15px rgba(69, 243, 255, 0.1);
        text-align: center;
        transition: transform 0.3s ease, box-shadow 0.3s ease;
    }
    .metric-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 8px 25px rgba(69, 243, 255, 0.2);
    }
    
    .metric-value {
        font-size: 2.2rem;
        font-weight: 800;
        background: linear-gradient(90deg, #45f3ff, #1f2833);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 5px;
    }
    
    .metric-label {
        font-size: 0.9rem;
        color: #858688;
        text-transform: uppercase;
        letter-spacing: 1.5px;
    }
    
    /* Exception/Alert styling */
    .alert-critical {
        background: linear-gradient(135deg, rgba(235, 77, 75, 0.2) 0%, rgba(19, 15, 15, 0.8) 100%);
        border-left: 5px solid #eb4d4b;
        border-radius: 8px;
        padding: 15px;
        margin-bottom: 12px;
        color: #ff7675;
    }
    
    .alert-reorder {
        background: linear-gradient(135deg, rgba(240, 202, 25, 0.2) 0%, rgba(19, 15, 15, 0.8) 100%);
        border-left: 5px solid #f0ca19;
        border-radius: 8px;
        padding: 15px;
        margin-bottom: 12px;
        color: #ffeaa7;
    }
    
    .alert-ok {
        background: linear-gradient(135deg, rgba(38, 222, 129, 0.15) 0%, rgba(19, 15, 15, 0.8) 100%);
        border-left: 5px solid #26de81;
        border-radius: 8px;
        padding: 15px;
        margin-bottom: 12px;
        color: #55efc4;
    }
    
    /* Custom button styling */
    .stButton>button {
        background: linear-gradient(90deg, #45f3ff, #1f2833);
        color: #ffffff !important;
        font-weight: bold;
        border: none;
        border-radius: 8px;
        padding: 8px 16px;
        transition: all 0.3s ease;
    }
    
    .stButton>button:hover {
        background: linear-gradient(90deg, #1f2833, #45f3ff);
        transform: scale(1.02);
        box-shadow: 0 4px 15px rgba(69, 243, 255, 0.3);
    }
</style>
""", unsafe_allow_html=True)

# API Configurations
API_URL = os.getenv("API_URL", "http://localhost:8000")
DUCKDB_PATH = "data/analytics.db"
MODEL_PATH = "assets/demand_model.pkl"

# Load local models for fallback prediction if API is offline
@st.cache_resource
def load_local_model():
    if os.path.exists(MODEL_PATH):
        try:
            with open(MODEL_PATH, "rb") as f:
                return pickle.load(f)
        except Exception:
            return None
    return None

# Render banner
banner_path = "frontend/assets/banner.png"
if os.path.exists(banner_path):
    st.image(banner_path, use_container_width=True)
else:
    st.markdown("<h1 style='text-align: center; color: #45f3ff;'>GUSTO CAFE & RESTAURANT</h1>", unsafe_allow_html=True)

# Helper function to call API
def call_api_get(endpoint, params=None):
    try:
        response = requests.get(f"{API_URL}/{endpoint}", params=params, timeout=5)
        if response.status_code == 200:
            return response.json()
    except Exception:
        pass
    return None

def call_api_post(endpoint, payload=None, params=None):
    try:
        response = requests.post(f"{API_URL}/{endpoint}", json=payload, params=params, timeout=5)
        if response.status_code == 200:
            return response.json()
    except Exception:
        pass
    return None

# Get historical data for metrics/dropdowns
@st.cache_data
def get_historical_meta():
    if not os.path.exists(DUCKDB_PATH):
        return pd.DataFrame(), [], None, 0.0, 0
        
    conn = duckdb.connect(DUCKDB_PATH, read_only=True)
    df = conn.execute("SELECT * FROM daily_shift_sales;").fetchdf()
    
    # Calculate key metrics
    total_rev = float(df['total_revenue_incl_vat'].sum())
    total_tx = int(df['transaction_count'].sum())
    
    items = conn.execute("SELECT DISTINCT item_code, item_name FROM daily_shift_sales ORDER BY item_name;").fetchdf()
    max_date = df['date'].max()
    conn.close()
    
    return df, items.values.tolist(), max_date, total_rev, total_tx

df_hist, item_list, max_date, total_revenue, total_tx = get_historical_meta()

# Handle empty state
if df_hist.empty:
    st.warning("⚠️ No historical analytical data found. Please place `Kvitton.xls` in your Downloads folder and click 'Initialize System' in the sidebar.")

# Sidebar Configuration
st.sidebar.image("https://img.icons8.com/neon/96/restaurant.png", width=80)
st.sidebar.markdown("<h2 style='color: #45f3ff; margin-top: 0;'>Operations Control</h2>", unsafe_allow_html=True)

# Selected Date
default_date = max_date if max_date else datetime.now().date()
selected_date = st.sidebar.date_input("Target Forecast Date", default_date)
selected_date_str = selected_date.strftime("%Y-%m-%d")

# Selected Shift
shift_window = st.sidebar.selectbox("Shift Window", ["Lunch", "Dinner"])

# Quick action admin panel
st.sidebar.markdown("---")
st.sidebar.markdown("<h4 style='color: #45f3ff;'>System Maintenance</h4>", unsafe_allow_html=True)

# Local manual trigger scripts paths
if st.sidebar.button("🔄 Sync & Rebuild OLAP"):
    with st.spinner("Syncing..."):
        # We can execute our python scripts directly
        import subprocess
        subprocess.run([".venv/Scripts/python", "ingestion/sync_to_olap.py"])
        st.cache_data.clear()
        st.sidebar.success("DuckDB database rebuilt successfully!")
        st.rerun()

if st.sidebar.button("🏋️ Retrain ML Models"):
    with st.spinner("Training..."):
        import subprocess
        subprocess.run([".venv/Scripts/python", "models/train.py"])
        st.sidebar.success("Models retrained and serialized!")
        st.rerun()

# Layout of the main dashboard
# Row 1: Executive KPI Panel
kpi_col1, kpi_col2, kpi_col3, kpi_col4 = st.columns(4)

with kpi_col1:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-value">{(total_revenue / 1000):.1f}k kr</div>
        <div class="metric-label">Gross Revenue</div>
    </div>
    """, unsafe_allow_html=True)

with kpi_col2:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-value">{total_tx:,}</div>
        <div class="metric-label">Sales Ingested</div>
    </div>
    """, unsafe_allow_html=True)

# Check model metrics
local_payload = load_local_model()
cv_mape_str = "N/A"
if local_payload:
    cv_mape_str = f"{local_payload['metrics']['cv_mape'] * 100:.1f}%"

with kpi_col3:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-value">{cv_mape_str}</div>
        <div class="metric-label">ML Forecast MAPE</div>
    </div>
    """, unsafe_allow_html=True)

# Fetch alerts count
# We'll calculate alerts based on telemetry inputs below, so count is updated dynamically.

# Let's populate the Main view with interactive components
st.markdown("---")

tab1, tab2 = st.tabs(["📊 Demand Forecasting", "⚠️ Inventory & Procurement Alerts"])

with tab1:
    col_chart, col_forecast = st.columns([2, 1])
    
    with col_forecast:
        st.markdown("<h3 style='color: #45f3ff;'>Target Item Forecast</h3>", unsafe_allow_html=True)
        if not item_list:
            st.info("No items loaded.")
            selected_item = None
        else:
            selected_item_name = st.selectbox(
                "Choose Menu Item",
                options=[x[1] for x in item_list],
                index=0
            )
            selected_item = [x[0] for x in item_list if x[1] == selected_item_name][0]
            
        if selected_item:
            # Query prediction from backend or fallback to local
            pred_quantity = 0.0
            r3, r7 = 0.0, 0.0
            
            # API Request
            api_res = call_api_get("predict", {"item_code": selected_item, "date": selected_date_str, "shift_window": shift_window})
            if api_res and api_res["predictions"]:
                pred_info = api_res["predictions"][0]
                pred_quantity = pred_info["predicted_quantity"]
                r3 = pred_info["features_used"]["rolling_mean_3"]
                r7 = pred_info["features_used"]["rolling_mean_7"]
            else:
                # Fallback to local prediction
                if local_payload:
                    try:
                        conn = duckdb.connect(DUCKDB_PATH)
                        # Import helper
                        from backend.main import compute_dynamic_rolling_features
                        r3, r7 = compute_dynamic_rolling_features(conn, selected_item, shift_window, selected_date_str)
                        conn.close()
                        
                        target_dt = pd.to_datetime(selected_date_str)
                        features = pd.DataFrame([{
                            'day_of_week': target_dt.weekday(),
                            'is_weekend': 1 if target_dt.weekday() in [5,6] else 0,
                            'rolling_mean_3': r3,
                            'rolling_mean_7': r7,
                            'shift_window_numeric': 1 if shift_window == 'Lunch' else 0
                        }])
                        pred_quantity = float(np.clip(local_payload["model"].predict(features)[0], 0, None))
                    except Exception as e:
                        st.error(f"Local inference failed: {e}")
                else:
                    st.error("Backend offline and no local model registry found. Run model training.")
                    
            st.markdown(f"""
            <div style="background-color: #1f2833; border-radius: 8px; padding: 25px; border-left: 4px solid #45f3ff; margin-top: 15px;">
                <h4 style="margin: 0; color: #858688; text-transform: uppercase; font-size: 0.8rem; letter-spacing: 1px;">Predicted Sales Volume</h4>
                <div style="font-size: 3.5rem; font-weight: 800; color: #45f3ff; margin: 10px 0;">{pred_quantity:.1f} <span style="font-size: 1.5rem; font-weight: 400; color: #c5c6c7;">units</span></div>
                <div style="color: #858688; font-size: 0.9rem;">
                    <strong>Temporal Context:</strong> {selected_date.strftime('%A')}, {shift_window} Shift<br>
                    <strong>3-Day Rolling Mean:</strong> {r3:.2f} units<br>
                    <strong>7-Day Rolling Mean:</strong> {r7:.2f} units
                </div>
            </div>
            """, unsafe_allow_html=True)
            
    with col_chart:
        st.markdown("<h3 style='color: #45f3ff;'>Historical vs Forecast Demand</h3>", unsafe_allow_html=True)
        if selected_item and not df_hist.empty:
            # Filter historical sales for the chosen item and shift
            df_item_hist = df_hist[
                (df_hist['item_code'] == selected_item) & 
                (df_hist['shift_window'] == shift_window)
            ].sort_values('date')
            
            if df_item_hist.empty:
                st.info("No historical sales for this item during the selected shift.")
            else:
                # Plotly figure
                fig = go.Figure()
                
                # Add historical sales
                fig.add_trace(go.Scatter(
                    x=df_item_hist['date'],
                    y=df_item_hist['total_quantity'],
                    mode='lines+markers',
                    name='Historical Sales',
                    line=dict(color='#45f3ff', width=2),
                    marker=dict(size=6, color='#1f2833', line=dict(color='#45f3ff', width=1))
                ))
                
                # Add forecast point
                fig.add_trace(go.Scatter(
                    x=[selected_date],
                    y=[pred_quantity],
                    mode='markers',
                    name='ML Forecast',
                    marker=dict(size=12, color='#eb4d4b', symbol='star')
                ))
                
                fig.update_layout(
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)',
                    font=dict(family='Outfit, sans-serif', color='#c5c6c7'),
                    xaxis=dict(showgrid=True, gridcolor='#1f2833', title='Date'),
                    yaxis=dict(showgrid=True, gridcolor='#1f2833', title='Quantity Sold'),
                    legend=dict(x=0, y=1, bgcolor='rgba(11, 12, 16, 0.8)'),
                    margin=dict(l=40, r=40, t=20, b=40),
                    height=350
                )
                st.plotly_chart(fig, use_container_width=True)

    # Top items predicted for this day/shift
    st.markdown("---")
    st.markdown("<h3 style='color: #45f3ff;'>Top Item Forecast Summary</h3>", unsafe_allow_html=True)
    
    # Query predict for 'all' items
    all_pred_res = call_api_get("predict", {"item_code": "all", "date": selected_date_str, "shift_window": shift_window})
    
    if all_pred_res and "predictions" in all_pred_res:
        predictions_df = pd.DataFrame(all_pred_res["predictions"])
        predictions_df = predictions_df.sort_values("predicted_quantity", ascending=False).head(10)
        
        # Plot bar chart
        fig_bar = px.bar(
            predictions_df,
            x="predicted_quantity",
            y="item_name",
            orientation='h',
            labels={"predicted_quantity": "Forecasted Sales (Units)", "item_name": "Menu Item"},
            color="predicted_quantity",
            color_continuous_scale=["#1f2833", "#45f3ff"]
        )
        fig_bar.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(family='Outfit, sans-serif', color='#c5c6c7'),
            xaxis=dict(showgrid=True, gridcolor='#1f2833'),
            yaxis=dict(categoryorder="total ascending", showgrid=False),
            margin=dict(l=40, r=40, t=20, b=40),
            height=300,
            coloraxis_showscale=False
        )
        st.plotly_chart(fig_bar, use_container_width=True)
    else:
        st.info("API offline. Start backend server to view the comparative forecast of all items.")

with tab2:
    st.markdown("<h3 style='color: #45f3ff;'>Inventory Telemetry Panel</h3>", unsafe_allow_html=True)
    st.markdown("Use this panel to input real-time telemetry from physical refrigerators/pantries and generate safety stock warnings.")
    
    # We will pick 5 core menu items to showcase in this live demo
    default_items = ["3", "9001", "13", "100", "200"] # LUNCH STEAK, POMMES, JÄGAREN, LADAN LUNCH, LÄSK
    demo_items = []
    
    for code, name in item_list:
        if code in default_items:
            demo_items.append((code, name))
            
    if not demo_items:
        # Fallback if list is empty
        demo_items = [("3", "LUNCH STEAK"), ("9001", "POMMES"), ("13", "JÄGAREN"), ("100", "LADAN LUNCH"), ("200", "LÄSK")]

    # Create UI sliders/inputs for current stock
    st.markdown("<h4 style='color: #45f3ff;'>Current Physical Stock Levels</h4>", unsafe_allow_html=True)
    stock_inputs = {}
    
    input_cols = st.columns(len(demo_items))
    for i, (code, name) in enumerate(demo_items):
        with input_cols[i]:
            # Guess a default stock value (e.g. 5-15 units)
            stock_inputs[code] = st.slider(f"{name}", min_value=0.0, max_value=50.0, value=8.0, step=1.0)
            
    # Compile telemetry payload
    telemetry_payload = [{"item_code": k, "current_stock": float(v)} for k, v in stock_inputs.items()]
    
    # Query alerts endpoint
    alerts = call_api_post(
        "inventory-alerts", 
        payload=telemetry_payload, 
        params={"date": selected_date_str, "shift_window": shift_window}
    )
    
    # Fallback to local alerts calculation if backend is down
    if not alerts and local_payload:
        try:
            alerts = []
            conn = duckdb.connect(DUCKDB_PATH)
            from backend.main import compute_dynamic_rolling_features
            
            for tel in telemetry_payload:
                code = tel["item_code"]
                current_stock = tel["current_stock"]
                item_name = [x[1] for x in demo_items if x[0] == code][0]
                
                # Predict
                r3, r7 = compute_dynamic_rolling_features(conn, code, shift_window, selected_date_str)
                target_dt = pd.to_datetime(selected_date_str)
                features = pd.DataFrame([{
                    'day_of_week': target_dt.weekday(),
                    'is_weekend': 1 if target_dt.weekday() in [5,6] else 0,
                    'rolling_mean_3': r3,
                    'rolling_mean_7': r7,
                    'shift_window_numeric': 1 if shift_window == 'Lunch' else 0
                }])
                pred_val = float(np.clip(local_payload["model"].predict(features)[0], 0, None))
                
                # Thresholds
                std_res = conn.execute("""
                    SELECT stddev_pop(total_quantity) 
                    FROM daily_shift_sales 
                    WHERE item_code = ? AND shift_window = ?;
                """, (code, shift_window)).fetchone()
                std_dev = std_res[0] if std_res and std_res[0] is not None else 0.0
                
                safety_margin = max(1.96 * std_dev, 0.2 * pred_val, 2.0)
                safety_stock = pred_val + safety_margin
                
                if current_stock < pred_val:
                    status = "CRITICAL"
                    msg = f"Critical Stockout Risk! Predicted demand is {pred_val:.1f} but current stock is only {current_stock:.1f}. Procure immediately."
                elif current_stock < safety_stock:
                    status = "REORDER"
                    msg = f"Reorder Advisory. Stock level ({current_stock:.1f}) sits below the safety threshold ({safety_stock:.1f}) to guarantee service levels."
                else:
                    status = "OK"
                    msg = f"Stock level healthy. predicted={pred_val:.1f}, safety_stock={safety_stock:.1f}, current={current_stock:.1f}."
                    
                alerts.append({
                    "item_code": code,
                    "item_name": item_name,
                    "predicted_demand": pred_val,
                    "safety_stock_threshold": safety_stock,
                    "current_stock": current_stock,
                    "status": status,
                    "alert_message": msg
                })
            conn.close()
        except Exception as e:
            st.error(f"Local alerts generation failed: {e}")
            
    # Display Alerts
    st.markdown("---")
    st.markdown("<h4 style='color: #45f3ff;'>Operational Procurement Directives</h4>", unsafe_allow_html=True)
    
    if alerts:
        active_critical = 0
        active_reorder = 0
        
        for alert in alerts:
            status = alert["status"]
            name = alert["item_name"]
            msg = alert["alert_message"]
            pred = alert["predicted_demand"]
            thresh = alert["safety_stock_threshold"]
            current = alert["current_stock"]
            
            if status == "CRITICAL":
                active_critical += 1
                st.markdown(f"""
                <div class="alert-critical">
                    <strong>🚨 [CRITICAL ALERT] {name} (Code: {alert['item_code']})</strong><br>
                    {msg} (Forecast: {pred:.1f} units | Safety Limit: {thresh:.1f} units | Actual: {current:.1f} units)
                </div>
                """, unsafe_allow_html=True)
            elif status == "REORDER":
                active_reorder += 1
                st.markdown(f"""
                <div class="alert-reorder">
                    <strong>⚠️ [REORDER ADVISORY] {name} (Code: {alert['item_code']})</strong><br>
                    {msg} (Forecast: {pred:.1f} units | Safety Limit: {thresh:.1f} units | Actual: {current:.1f} units)
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="alert-ok">
                    <strong>✅ [HEALTHY STOCK] {name} (Code: {alert['item_code']})</strong><br>
                    {msg} (Forecast: {pred:.1f} units | Safety Limit: {thresh:.1f} units | Actual: {current:.1f} units)
                </div>
                """, unsafe_allow_html=True)
                
        # Update alert indicator in sidebar/KPI if possible
        with kpi_col4:
            alert_color = "#26de81" if active_critical == 0 and active_reorder == 0 else ("#eb4d4b" if active_critical > 0 else "#f0ca19")
            st.markdown(f"""
            <div class="metric-card" style="border-color: {alert_color};">
                <div class="metric-value" style="color: {alert_color};">{active_critical + active_reorder}</div>
                <div class="metric-label">Active Alerts</div>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.info("Start backend server or ensure models are trained to calculate inventory alerts.")
