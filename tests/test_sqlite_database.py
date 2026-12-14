from pathlib import Path
import sqlite3

import pandas as pd

from src.tourism_pipeline import build_sqlite_database


def test_sqlite_database_rebuilds_in_place_without_unlinking(tmp_path, monkeypatch):
    db_path = tmp_path / "tourism_analytics.db"

    # Simulate an existing database from a previous notebook run.
    with sqlite3.connect(db_path) as connection:
        connection.execute("CREATE TABLE stale_output (value TEXT)")
        connection.execute("INSERT INTO stale_output VALUES ('old')")
        connection.execute("CREATE TABLE raw_transaction (old_value TEXT)")

    original_unlink = Path.unlink

    def reject_database_unlink(path, *args, **kwargs):
        if path.resolve() == db_path.resolve():
            raise AssertionError("The SQLite database file must not be unlinked.")
        return original_unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", reject_database_unlink)

    tables = {
        "Transaction": pd.DataFrame({"TransactionId": ["T1"]}),
        "User": pd.DataFrame({"UserId": ["U1"]}),
    }
    enriched = pd.DataFrame({
        "UserId": ["U1"],
        "AttractionId": ["A1"],
        "VisitYear": [2024],
        "VisitMonth": [6],
    })
    catalogue = pd.DataFrame({"AttractionId": ["A1"]})

    build_sqlite_database(tables, enriched, catalogue, db_path)

    with sqlite3.connect(db_path) as connection:
        table_names = {
            row[0] for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        transaction = pd.read_sql_query("SELECT * FROM raw_transaction", connection)
        visit_count = connection.execute(
            "SELECT COUNT(*) FROM fact_visit_enriched"
        ).fetchone()[0]

    assert "stale_output" not in table_names
    assert "raw_transaction" in table_names
    assert transaction.loc[0, "TransactionId"] == "T1"
    assert visit_count == 1
