"""
01_load_data_to_postgres.py
============================
Pushes farmer_data_1000.csv and tobacco_delivery_additional_10000.csv
into a local PostgreSQL database (db: ult).

Requirements:
    pip install psycopg2-binary pandas sqlalchemy

Usage:
    python 01_load_data_to_postgres.py
"""

import pandas as pd
from sqlalchemy import create_engine, text

# ── DB CONFIG ────────────────────────────────────────────────────────────────
DB_CONFIG = {
    "host":     "localhost",
    "port":     5432,
    "database": "ult",
    "user":     "postgres",
    "password": "admin",
}

ENGINE_URL = (
    f"postgresql+psycopg2://{DB_CONFIG['user']}:{DB_CONFIG['password']}"
    f"@{DB_CONFIG['host']}:{DB_CONFIG['port']}/{DB_CONFIG['database']}"
)

# ── FILE PATHS ────────────────────────────────────────────────────────────────
FARMER_CSV   = "farmer_data_1000.csv"
DELIVERY_CSV = "tobacco_delivery_additional_10000.csv"


def create_tables(engine):
    """Drop-and-recreate tables so the script is idempotent."""
    ddl = """
    DROP TABLE IF EXISTS tobacco_deliveries;
    DROP TABLE IF EXISTS farmers;

    CREATE TABLE farmers (
        farmer_no    VARCHAR(10)  PRIMARY KEY,
        tobacco_type VARCHAR(50),
        farmer_name  VARCHAR(100),
        barangay_name VARCHAR(100),
        area         NUMERIC(8, 2)
    );

    CREATE TABLE tobacco_deliveries (
        id            SERIAL PRIMARY KEY,
        farmer_no     VARCHAR(10)  REFERENCES farmers(farmer_no),
        delivery_date DATE,
        kilos         NUMERIC(10, 2)
    );

    -- Indexes for common queries
    CREATE INDEX idx_deliveries_farmer  ON tobacco_deliveries(farmer_no);
    CREATE INDEX idx_deliveries_date    ON tobacco_deliveries(delivery_date);
    """
    with engine.begin() as conn:
        conn.execute(text(ddl))
    print("✅  Tables created (farmers, tobacco_deliveries)")


def load_farmers(engine):
    df = pd.read_csv(FARMER_CSV)
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    # Rename to match DDL
    df = df.rename(columns={
        "farmerno":    "farmer_no",
        "tobaccotype": "tobacco_type",
        "farmername":  "farmer_name",
        "barangayname":"barangay_name",
    })
    df.to_sql("farmers", engine, if_exists="append", index=False)
    print(f"✅  Loaded {len(df):,} rows → farmers")


def load_deliveries(engine):
    df = pd.read_csv(DELIVERY_CSV)
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    df = df.rename(columns={"farmerno": "farmer_no", "deliverydate": "delivery_date"})
    df["delivery_date"] = pd.to_datetime(df["delivery_date"])
    df.to_sql("tobacco_deliveries", engine, if_exists="append", index=False,
              chunksize=1000)
    print(f"✅  Loaded {len(df):,} rows → tobacco_deliveries")


def verify(engine):
    queries = {
        "farmers count":        "SELECT COUNT(*) FROM farmers",
        "deliveries count":     "SELECT COUNT(*) FROM tobacco_deliveries",
        "date range":           "SELECT MIN(delivery_date), MAX(delivery_date) FROM tobacco_deliveries",
        "tobacco types":        "SELECT tobacco_type, COUNT(*) FROM farmers GROUP BY tobacco_type",
        "top 5 farmers (kg)": """
            SELECT f.farmer_name, SUM(d.kilos) AS total_kg
            FROM tobacco_deliveries d
            JOIN farmers f ON d.farmer_no = f.farmer_no
            GROUP BY f.farmer_name
            ORDER BY total_kg DESC
            LIMIT 5
        """,
    }
    with engine.connect() as conn:
        for label, sql in queries.items():
            result = conn.execute(text(sql)).fetchall()
            print(f"\n--- {label} ---")
            for row in result:
                print(" ", row)


if __name__ == "__main__":
    print("🔌  Connecting to PostgreSQL …")
    engine = create_engine(ENGINE_URL)

    create_tables(engine)
    load_farmers(engine)
    load_deliveries(engine)
    verify(engine)

    print("\n🎉  Data load complete! Database is ready.")