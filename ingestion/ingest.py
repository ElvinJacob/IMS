import os
import sys
import pandas as pd
from datetime import datetime

# Adjust Python path to include parent directory
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from db.connection import get_adapter

EXCEL_FILE_PATH = os.getenv("EXCEL_FILE_PATH", r"C:\Users\elvin\Downloads\Kvitton.xls")

def is_nan(val):
    return pd.isna(val) or val is None

def clean_and_parse_transactions():
    print(f"Starting ingestion from: {EXCEL_FILE_PATH}")
    
    if not os.path.exists(EXCEL_FILE_PATH):
        print(f"Error: Raw transaction log not found at {EXCEL_FILE_PATH}")
        sys.exit(1)
        
    # Read the first sheet, no headers initially so we can find the exact row
    try:
        df_raw = pd.read_excel(EXCEL_FILE_PATH, sheet_name=0, header=None, engine="xlrd")
    except Exception as e:
        print(f"Error reading Excel file: {e}")
        sys.exit(1)

    print(f"Total raw rows in sheet: {len(df_raw)}")
    
    # Locate header row containing 'ID' and 'Datum'
    header_row_idx = None
    for i in range(min(50, len(df_raw))):
        row_vals = [str(x).strip() for x in df_raw.iloc[i].tolist()]
        if 'ID' in row_vals and 'Datum' in row_vals:
            header_row_idx = i
            break
            
    if header_row_idx is None:
        print("Error: Could not locate header row (ID, Datum, Tid) in Excel sheet.")
        sys.exit(1)
        
    print(f"Headers found at row index: {header_row_idx}")
    
    # Read sheet data starting after header row
    df = pd.read_excel(EXCEL_FILE_PATH, sheet_name=0, skiprows=header_row_idx + 1, header=None, engine="xlrd")
    
    # We will use integer indices:
    # 0: ID
    # 1: Datum
    # 2: Tid
    # 3: Kostnadsställe
    # 5: Kassa
    # 6: Kassör
    # 8: Kod
    # 9: Benämning
    # 11: Antal
    # 12: Pris
    # 13: Pris exkl. moms
    # 14: Betalningssätt
    
    cleaned_records = []
    skipped_headers = 0
    skipped_totals = 0
    skipped_non_sales = 0
    
    non_sale_keywords = ['växel in', 'växel ut', 'växel', 'faktura inbetalning', 'avstämning', 'z-rapport', 'dricks', 'kontantuttag']
    
    for idx, row in df.iterrows():
        id_val = row.iloc[0]
        
        # 1. Skip sections and headers
        if is_nan(id_val):
            skipped_totals += 1
            continue
            
        id_str = str(id_val).strip()
        if id_str.startswith("Kvittonummer:"):
            skipped_headers += 1
            continue
            
        # Try to parse ID as receipt number
        try:
            receipt_id = int(float(id_str))
        except ValueError:
            skipped_headers += 1
            continue
            
        # 2. Extract item details
        item_code_val = row.iloc[8]
        item_name_val = row.iloc[9]
        
        if is_nan(item_code_val) or is_nan(item_name_val):
            skipped_totals += 1
            continue
            
        # Convert float codes ending in .0 to integers for clean display (e.g. '9001.0' -> '9001')
        try:
            f_val = float(item_code_val)
            if f_val.is_integer():
                item_code = str(int(f_val))
            else:
                item_code = str(f_val)
        except (ValueError, TypeError):
            item_code = str(item_code_val).strip()
            
        item_name = str(item_name_val).strip()
        
        # 3. Filter non-sales events and takeaway indicators
        item_name_lower = item_name.lower()
        if any(kw in item_name_lower for kw in non_sale_keywords) or item_name.startswith("****") or "avhämtning" in item_name_lower:
            skipped_non_sales += 1
            continue
            
        # 4. Parse transaction details
        date_val = row.iloc[1]
        time_val = row.iloc[2]
        
        # Handle timestamp parsing
        try:
            # Combine Date and Time
            date_str = str(date_val).split(" ")[0].strip() if " " in str(date_val) else str(date_val).strip()
            time_str = str(time_val).strip()
            # If time is a time object or has date, take the time part
            if " " in time_str:
                time_str = time_str.split(" ")[1].strip()
            
            timestamp_str = f"{date_str} {time_str}"
            # Check format and standardize
            for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
                try:
                    timestamp_obj = datetime.strptime(timestamp_str, fmt)
                    break
                except ValueError:
                    continue
            else:
                # If everything else fails, try parsing using Pandas
                timestamp_obj = pd.to_datetime(timestamp_str).to_pydatetime()
        except Exception:
            # Fallback to current time if parse fails
            timestamp_obj = datetime.now()
            
        try:
            quantity = float(row.iloc[11])
            price_incl_vat = float(row.iloc[12])
            price_excl_vat = float(row.iloc[13])
        except (ValueError, TypeError):
            continue
            
        payment_method = str(row.iloc[14]).strip() if not is_nan(row.iloc[14]) else "UNKNOWN"
        
        cleaned_records.append((
            receipt_id,
            timestamp_obj,
            item_code,
            item_name,
            quantity,
            price_incl_vat,
            price_excl_vat,
            payment_method
        ))
        
    print(f"Processed logs. Total parsed items: {len(cleaned_records)}")
    print(f"Skipped receipts section headers: {skipped_headers}")
    # Note: skipped_totals include total summary rows (which have NaN ID/item)
    print(f"Skipped summary/empty rows: {skipped_totals}")
    print(f"Skipped non-sale events / takeaway rows: {skipped_non_sales}")
    
    if len(cleaned_records) == 0:
        print("Warning: No records were parsed. Database remains empty.")
        return
        
    # Get DB Adapter
    adapter, engine_name = get_adapter()
    print(f"Inserting records using database engine: {engine_name}")
    
    conn = adapter.get_connection()
    cursor = conn.cursor()
    
    # Initialize DB Schema
    try:
        schema_query = adapter.create_table_query()
        if engine_name == "sqlite":
            cursor.executescript(schema_query)
        else:
            cursor.execute(schema_query)
        conn.commit()
    except Exception as e:
        print(f"Error initializing schema: {e}")
        conn.rollback()
        sys.exit(1)
        
    # Truncate existing table for fresh ingestion
    try:
        if engine_name == "sqlite":
            cursor.execute("DELETE FROM transactions;")
        else:
            cursor.execute("TRUNCATE TABLE transactions;")
        conn.commit()
    except Exception as e:
        print(f"Error clearing transactions table: {e}")
        conn.rollback()
        
    # Batch insertion
    columns = [
        "receipt_id", "timestamp", "item_code", "item_name", 
        "quantity", "price_incl_vat", "price_excl_vat", "payment_method"
    ]
    
    batch_size = 500
    for i in range(0, len(cleaned_records), batch_size):
        batch = cleaned_records[i : i + batch_size]
        try:
            adapter.insert_batch(conn, "transactions", columns, batch)
        except Exception as e:
            print(f"Error inserting batch: {e}")
            conn.rollback()
            conn.close()
            sys.exit(1)
            
    # Verify count
    cursor.execute("SELECT COUNT(*) FROM transactions;")
    cnt = cursor.fetchone()[0]
    print(f"Successfully ingested {cnt} transactions into the OLTP landing zone.")
    
    cursor.close()
    conn.close()

if __name__ == "__main__":
    clean_and_parse_transactions()
