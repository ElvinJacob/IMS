-- PostgreSQL database schema definition

CREATE DATABASE menu_system;

\c menu_system;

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
