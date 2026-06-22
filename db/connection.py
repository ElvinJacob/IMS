import os
import sqlite3
import psycopg2
from psycopg2.extras import execute_values

DB_ENGINE = os.getenv("DB_ENGINE", "postgres")
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = os.getenv("DB_PORT", "5432")
DB_NAME = os.getenv("DB_NAME", "menu_system")
DB_USER = os.getenv("DB_USER", "postgres")
DB_PASSWORD = os.getenv("DB_PASSWORD", "postgres")

class DatabaseAdapter:
    def get_connection(self):
        raise NotImplementedError()
    def get_placeholder(self):
        raise NotImplementedError()
    def create_table_query(self):
        raise NotImplementedError()
    def insert_batch(self, conn, table, columns, data):
        raise NotImplementedError()

class PostgresAdapter(DatabaseAdapter):
    def get_connection(self):
        return psycopg2.connect(
            host=DB_HOST,
            port=DB_PORT,
            database=DB_NAME,
            user=DB_USER,
            password=DB_PASSWORD
        )
    def get_placeholder(self):
        return "%s"
    def create_table_query(self):
        return """
        CREATE TABLE IF NOT EXISTS transactions (
            id SERIAL PRIMARY KEY,
            receipt_id INTEGER NOT NULL,
            timestamp TIMESTAMP NOT NULL,
            item_code VARCHAR(50) NOT NULL,
            item_name VARCHAR(255) NOT NULL,
            quantity NUMERIC(10, 2) NOT NULL,
            price_incl_vat NUMERIC(10, 2) NOT NULL,
            price_excl_vat NUMERIC(10, 2) NOT NULL,
            payment_method VARCHAR(100) NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_transactions_timestamp ON transactions(timestamp);
        CREATE INDEX IF NOT EXISTS idx_transactions_item_code ON transactions(item_code);
        """
    def insert_batch(self, conn, table, columns, data):
        cursor = conn.cursor()
        col_str = ", ".join(columns)
        query = f"INSERT INTO {table} ({col_str}) VALUES %s"
        execute_values(cursor, query, data)
        conn.commit()
        cursor.close()

class SqliteAdapter(DatabaseAdapter):
    def get_connection(self):
        db_path = os.getenv("SQLITE_DB_PATH", "data/oltp_landing.db")
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        return sqlite3.connect(db_path)
    def get_placeholder(self):
        return "?"
    def create_table_query(self):
        return """
        CREATE TABLE IF NOT EXISTS transactions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            receipt_id INTEGER NOT NULL,
            timestamp DATETIME NOT NULL,
            item_code TEXT NOT NULL,
            item_name TEXT NOT NULL,
            quantity REAL NOT NULL,
            price_incl_vat REAL NOT NULL,
            price_excl_vat REAL NOT NULL,
            payment_method TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_transactions_timestamp ON transactions(timestamp);
        CREATE INDEX IF NOT EXISTS idx_transactions_item_code ON transactions(item_code);
        """
    def insert_batch(self, conn, table, columns, data):
        cursor = conn.cursor()
        col_str = ", ".join(columns)
        placeholders = ", ".join([self.get_placeholder()] * len(columns))
        query = f"INSERT INTO {table} ({col_str}) VALUES ({placeholders})"
        cursor.executemany(query, data)
        conn.commit()
        cursor.close()

def get_adapter():
    if DB_ENGINE == "postgres":
        try:
            adapter = PostgresAdapter()
            # Test connection
            conn = adapter.get_connection()
            conn.close()
            return adapter, "postgres"
        except Exception as e:
            print(f"Warning: PostgreSQL database connection failed ({e}). Falling back to SQLite adapter.")
            
    return SqliteAdapter(), "sqlite"
