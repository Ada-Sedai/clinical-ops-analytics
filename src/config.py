"""Centralized configuration loader supporting Local (.env), Cloud (DATABASE_URL), and Streamlit Secrets."""

from __future__ import annotations

from pathlib import Path
import os
from urllib.parse import quote_plus
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = PROJECT_ROOT / ".env"

load_dotenv(ENV_PATH)


def _get_setting(key: str, default: str = "") -> str:
    """Resolve configuration from OS env / .env first, then Streamlit st.secrets when hosted."""
    val = os.getenv(key)
    if val is not None and val != "":
        return val.strip().strip('"').strip("'")
    try:
        import streamlit as st
        if key in st.secrets:
            return str(st.secrets[key]).strip().strip('"').strip("'")
    except Exception:
        pass
    return default


DATABASE_URL = _get_setting("DATABASE_URL", "")
DB_HOST = _get_setting("DB_HOST", "localhost")
DB_PORT = int(_get_setting("DB_PORT", "5432"))
DB_NAME = _get_setting("DB_NAME", "clinical_ops_db")
DB_USER = _get_setting("DB_USER", "postgres")
DB_PASSWORD = _get_setting("DB_PASSWORD", "")
DB_SSLMODE = _get_setting("DB_SSLMODE", "prefer")


def is_cloud_database() -> bool:
    """Return True if pointing to an external/cloud PostgreSQL host rather than localhost."""
    if DATABASE_URL:
        return "localhost" not in DATABASE_URL and "127.0.0.1" not in DATABASE_URL
    return DB_HOST not in ("localhost", "127.0.0.1")


def get_sqlalchemy_url(database: str | None = None) -> str:
    """Build a safe SQLAlchemy URL supporting both Cloud DATABASE_URL (with SSL) and local settings."""
    if DATABASE_URL and database is None:
        url = DATABASE_URL.strip()
        if url.startswith("postgres://"):
            url = "postgresql+psycopg2://" + url[len("postgres://") :]
        elif url.startswith("postgresql://"):
            url = "postgresql+psycopg2://" + url[len("postgresql://") :]
        if is_cloud_database() and "sslmode=" not in url:
            sep = "&" if "?" in url else "?"
            url = f"{url}{sep}sslmode=require"
        return url

    target_db = database or DB_NAME
    encoded_pw = quote_plus(DB_PASSWORD)
    base = f"postgresql+psycopg2://{DB_USER}:{encoded_pw}@{DB_HOST}:{DB_PORT}/{target_db}"
    if is_cloud_database():
        return f"{base}?sslmode=require"
    return base


def get_psycopg2_dsn() -> str | dict:
    """Return connection arguments compatible with psycopg2.connect() for both Cloud and Local."""
    if DATABASE_URL:
        dsn = DATABASE_URL.strip()
        if is_cloud_database() and "sslmode=" not in dsn:
            sep = "&" if "?" in dsn else "?"
            dsn = f"{dsn}{sep}sslmode=require"
        return dsn

    kwargs: dict = {
        "host": DB_HOST,
        "port": DB_PORT,
        "dbname": DB_NAME,
        "user": DB_USER,
        "password": DB_PASSWORD,
    }
    if is_cloud_database():
        kwargs["sslmode"] = "require"
    return kwargs
