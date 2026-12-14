from pathlib import Path
import sqlite3
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from bond_trade_extractor import config, storage  # noqa: E402


def main() -> int:
    if storage._backend(config.DATABASE_URL) != "sqlite":
        print(f"Non-SQLite backend configured: {config.DATABASE_URL}")
        return 1
    db_path = Path(storage._sqlite_path(config.DATABASE_URL))
    if not db_path.is_absolute():
        db_path = ROOT / db_path
    if not db_path.exists():
        print(f"Database file not found: {db_path}")
        return 1

    conn = sqlite3.connect(str(db_path))
    try:
        conn.row_factory = sqlite3.Row
        for table in ("transactions", "bonds", "messages"):
            count = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            print(f"\n=== {table} ({count} total) ===")
            rows = conn.execute(f"SELECT * FROM {table} LIMIT 25").fetchall()
            if not rows:
                print("No records found.")
                continue
            columns = rows[0].keys()
            print(" | ".join(columns))
            print("-" * 80)
            for row in rows:
                print(" | ".join(str(row[c]) for c in columns))
    finally:
        conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())