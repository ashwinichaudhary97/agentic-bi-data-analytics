import csv
import sqlite3
from pathlib import Path

RAW = Path("data/raw/olist")
OUTPUT = Path("data/processed/olist.sqlite")

TABLES = {
    "customers": "olist_customers_dataset.csv",
    "geolocation": "olist_geolocation_dataset.csv",
    "orders": "olist_orders_dataset.csv",
    "order_items": "olist_order_items_dataset.csv",
    "order_payments": "olist_order_payments_dataset.csv",
    "order_reviews": "olist_order_reviews_dataset.csv",
    "products": "olist_products_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "category_translation": "product_category_name_translation.csv",
}

INTEGER_COLUMNS = {
    "customer_zip_code_prefix",
    "seller_zip_code_prefix",
    "geolocation_zip_code_prefix",
    "order_item_id",
    "payment_sequential",
    "payment_installments",
    "review_score",
    "product_name_lenght",
    "product_description_lenght",
    "product_photos_qty",
    "product_weight_g",
    "product_length_cm",
    "product_height_cm",
    "product_width_cm",
}

REAL_COLUMNS = {
    "price",
    "freight_value",
    "payment_value",
    "geolocation_lat",
    "geolocation_lng",
}

INDEXES = {
    "customers": ["customer_id", "customer_unique_id", "customer_zip_code_prefix"],
    "geolocation": ["geolocation_zip_code_prefix"],
    "orders": ["order_id", "customer_id", "order_purchase_timestamp"],
    "order_items": ["order_id", "product_id", "seller_id"],
    "order_payments": ["order_id"],
    "order_reviews": ["order_id"],
    "products": ["product_id", "product_category_name"],
    "sellers": ["seller_id", "seller_zip_code_prefix"],
    "category_translation": ["product_category_name"],
}


def column_type(column):
    if column in INTEGER_COLUMNS:
        return "INTEGER"
    if column in REAL_COLUMNS:
        return "REAL"
    return "TEXT"


def convert(value, column):
    if value is None or value == "":
        return None
    if column in INTEGER_COLUMNS:
        return int(float(value))
    if column in REAL_COLUMNS:
        return float(value)
    return value


def import_table(conn, table, filename):
    with (RAW / filename).open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        columns = reader.fieldnames

        if not columns:
            raise ValueError(f"No columns found in {filename}")

        definitions = ", ".join(f'"{column}" {column_type(column)}' for column in columns)
        conn.execute(f'CREATE TABLE "{table}" ({definitions})')

        placeholders = ", ".join("?" for _ in columns)
        sql = f'INSERT INTO "{table}" VALUES ({placeholders})'

        batch = []
        count = 0

        for row in reader:
            batch.append(tuple(convert(row[column], column) for column in columns))

            if len(batch) >= 5000:
                conn.executemany(sql, batch)
                count += len(batch)
                batch.clear()

        if batch:
            conn.executemany(sql, batch)
            count += len(batch)

        if count == 0:
            raise ValueError(f"Empty table: {table}")

        for column in INDEXES.get(table, []):
            conn.execute(f'CREATE INDEX "idx_{table}_{column}" ON "{table}" ("{column}")')

        actual = conn.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
        assert actual == count

        print(f"{table:24} {count:>10,} rows")


def main():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    temporary = OUTPUT.with_suffix(".tmp")
    temporary.unlink(missing_ok=True)

    conn = sqlite3.connect(temporary)

    try:
        for table, filename in TABLES.items():
            import_table(conn, table, filename)

        conn.commit()

        integrity = conn.execute("PRAGMA quick_check").fetchone()[0]
        if integrity != "ok":
            raise RuntimeError(integrity)

        print("\nDatabase integrity: PASSED")
    finally:
        conn.close()

    temporary.replace(OUTPUT)

    print(f"Database: {OUTPUT}")
    print(f"Size: {OUTPUT.stat().st_size / 1024**2:.2f} MB")


if __name__ == "__main__":
    main()
