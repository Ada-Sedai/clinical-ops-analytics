"""Database bootstrap and connection helper for Local PostgreSQL 17 & Cloud PostgreSQL (Neon/Supabase)."""

from pathlib import Path
import psycopg2
from psycopg2.extensions import ISOLATION_LEVEL_AUTOCOMMIT
from sqlalchemy import create_engine, text

from src.config import (
    DB_HOST,
    DB_NAME,
    DB_PASSWORD,
    DB_PORT,
    DB_USER,
    PROJECT_ROOT,
    get_psycopg2_dsn,
    get_sqlalchemy_url,
    is_cloud_database,
)


def get_psycopg2_conn():
    """Open a raw psycopg2 connection (for high-speed execute_values bulk loads) on Local or Cloud."""
    dsn = get_psycopg2_dsn()
    if isinstance(dsn, str):
        return psycopg2.connect(dsn)
    return psycopg2.connect(**dsn)


def ensure_database_exists() -> None:
    """On localhost, create DB_NAME if missing; on managed Cloud Postgres, verify connectivity directly."""
    if is_cloud_database():
        with get_psycopg2_conn() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT current_database();")
                cloud_db = cur.fetchone()[0]
        print(f"[OK] Connected to Cloud PostgreSQL database: {cloud_db}")
        return

    if not DB_PASSWORD:
        raise ValueError(
            "DB_PASSWORD is empty in .env! Open .env and set your PostgreSQL password or DATABASE_URL."
        )

    conn = psycopg2.connect(
        host=DB_HOST,
        port=DB_PORT,
        dbname="postgres",
        user=DB_USER,
        password=DB_PASSWORD,
    )
    conn.set_isolation_level(ISOLATION_LEVEL_AUTOCOMMIT)
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT 1 FROM pg_database WHERE datname = %s;", (DB_NAME,))
            exists = cur.fetchone() is not None
            if not exists:
                cur.execute(f'CREATE DATABASE "{DB_NAME}";')
                print(f"[OK] Created local PostgreSQL database: {DB_NAME}")
            else:
                print(f"[OK] Local PostgreSQL database already exists: {DB_NAME}")
    finally:
        conn.close()


def get_engine():
    """Return a pooled SQLAlchemy engine connected to Local or Cloud PostgreSQL."""
    return create_engine(get_sqlalchemy_url(), pool_pre_ping=True, pool_recycle=300)


def apply_sql_file(relative_sql_path: str) -> None:
    """Execute a .sql migration/view script idempotently."""
    sql_path: Path = PROJECT_ROOT / relative_sql_path
    sql_script = sql_path.read_text(encoding="utf-8")

    engine = get_engine()
    with engine.begin() as conn:
        conn.execute(text(sql_script))
    print(f"[OK] Applied SQL script: {relative_sql_path}")


def verify_schema() -> list[str]:
    """Return the list of public base tables currently present."""
    engine = get_engine()
    query = text(
        """
        SELECT table_name
        FROM information_schema.tables
        WHERE table_schema = 'public' AND table_type = 'BASE TABLE'
        ORDER BY table_name;
        """
    )
    with engine.connect() as conn:
        rows = conn.execute(query).fetchall()
    return [r[0] for r in rows]


if __name__ == "__main__":
    ensure_database_exists()
    apply_sql_file("sql/01_schema.sql")
    tables = verify_schema()
    print(f"[READY] Verified {len(tables)} tables: {', '.join(tables)}")
