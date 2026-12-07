"""Generate a double-clickable Power BI Data Source (.pbids) file from DATABASE_URL."""

from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import urlparse

import sys
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import os
from src.config import DATABASE_URL, DB_HOST, DB_NAME, DB_PORT


def build_pbids() -> Path:
    # Prefer direct/unpooled endpoint for Power BI metadata discovery & cloud scheduled refresh
    target_url = os.getenv("DATABASE_URL_UNPOOLED") or DATABASE_URL
    if target_url:
        parsed = urlparse(target_url.strip().strip('"').strip("'"))
        host = parsed.hostname or DB_HOST
        port = parsed.port or 5432
        dbname = (parsed.path or "").lstrip("/") or DB_NAME
        out_path = PROJECT_ROOT / "powerbi" / "clinical_ops_cloud.pbids"
    else:
        host, port, dbname = DB_HOST, DB_PORT, DB_NAME
        out_path = PROJECT_ROOT / "powerbi" / "clinical_ops_local.pbids"

    payload = {
        "version": "0.1",
        "connections": [
            {
                "details": {
                    "protocol": "postgresql",
                    "address": {
                        "server": f"{host}:{port}",
                        "database": dbname,
                    },
                    "authentication": None,
                    "query": None,
                },
                "options": {},
                "mode": None,
            }
        ],
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[READY] Generated Power BI launcher: {out_path}")
    return out_path


if __name__ == "__main__":
    build_pbids()
