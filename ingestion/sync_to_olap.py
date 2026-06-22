import os
import sys
import pandas as pd
import duckdb

# Adjust Python path to include parent directory
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from db.connection import get_adapter

DUCKDB_PATH = os.getenv("DUCKDB_PATH", "data/analytics.db")

def sync_db_to_duckdb():
    print("Starting sync from OLTP landing zone to DuckDB OLAP engine...")
    
    # Get DB Adapter
    adapter, engine_name = get_adapter()
    conn = adapter.get_connection()
    
    # Read all transactions into pandas DataFrame
    query = """
    SELECT 
        receipt_id, 
        timestamp, 
        item_code, 
        item_name, 
        quantity, 
        price_incl_vat, 
        price_excl_vat, 
        payment_method 
    FROM transactions;
    """
    
    try:
        df = pd.read_sql_query(query, conn)
    except Exception as e:
        print(f"Error reading from OLTP database: {e}")
        conn.close()
        sys.exit(1)
        
    conn.close()
    
    total_records = len(df)
    print(f"Read {total_records} transactional records from OLTP database.")
    
    if total_records == 0:
        print("Warning: OLTP database is empty. Sync aborted.")
        return
        
    # Convert timestamp column to datetime if not already
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    
    # Ensure directory for DuckDB exists
    os.makedirs(os.path.dirname(DUCKDB_PATH), exist_ok=True)
    
    # Connect to DuckDB
    duck_conn = duckdb.connect(DUCKDB_PATH)
    
    # Define Shift Window: Lunch is 10:30:00 to 15:00:00 inclusive
    # Use DuckDB SQL on the local pandas DataFrame 'df'
    print(f"Syncing and aggregating transactions into DuckDB table in {DUCKDB_PATH}...")
    
    try:
        duck_conn.execute("""
            CREATE OR REPLACE TABLE daily_shift_sales AS
            SELECT 
                CAST(timestamp AS DATE) AS date,
                item_code,
                item_name,
                CASE 
                    WHEN CAST(timestamp AS TIME) >= TIME '10:30:00' AND CAST(timestamp AS TIME) <= TIME '15:00:00' THEN 'Lunch'
                    ELSE 'Dinner'
                END AS shift_window,
                SUM(quantity) AS total_quantity,
                SUM(quantity * price_incl_vat) AS total_revenue_incl_vat,
                SUM(quantity * price_excl_vat) AS total_revenue_excl_vat,
                COUNT(DISTINCT receipt_id) AS transaction_count
            FROM df
            GROUP BY 1, 2, 3, 4
            ORDER BY date DESC, total_quantity DESC;
        """)
        
        # Verify the sync
        row_count = duck_conn.execute("SELECT COUNT(*) FROM daily_shift_sales;").fetchone()[0]
        distinct_items = duck_conn.execute("SELECT COUNT(DISTINCT item_code) FROM daily_shift_sales;").fetchone()[0]
        
        print("Sync completed successfully.")
        print(f"Aggregated daily_shift_sales has {row_count} records.")
        print(f"Contains {distinct_items} distinct menu items.")
        
        # Sample print
        print("\nSample records from DuckDB daily_shift_sales:")
        print(duck_conn.execute("SELECT * FROM daily_shift_sales LIMIT 5;").fetchdf().to_string())
        
    except Exception as e:
        print(f"Error during DuckDB sync: {e}")
        duck_conn.close()
        sys.exit(1)
        
    duck_conn.close()

if __name__ == "__main__":
    sync_db_to_duckdb()
