from __future__ import annotations

"""Database helpers for pipelines + API.

This module centralizes:
- engine creation (SQLAlchemy)
- reading queries into pandas DataFrames
- bulk upserts from DataFrames using temp tables
"""

import json
from typing import Any, Optional

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from .settings import settings

_ENGINE: Optional[Engine] = None


def get_engine() -> Engine:
    """Return a single SQLAlchemy engine."""
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = create_engine(settings.pgsql_dsn(), pool_pre_ping=True)
    return _ENGINE


def run_sql_file(path: str) -> None:
    """Execute a .sql file against the database."""
    engine = get_engine()
    sql_text = ""
    with open(path, "r", encoding="utf-8") as f:
        sql_text = f.read()

    with engine.begin() as conn:
        conn.execute(text(sql_text))


def read_df(query: str, params: Optional[dict[str, Any]] = None) -> pd.DataFrame:
    """Run a SELECT query and return pandas DataFrame."""
    engine = get_engine()
    if params is None:
        params = {}
    return pd.read_sql_query(text(query), engine, params=params)


def upsert_dataframe(df: pd.DataFrame, table: str, keys: list[str]) -> None:
    """Upsert a DataFrame into a Postgres table.
    
    - write df into a temp table
    - INSERT INTO target SELECT FROM temp
    - ON CONFLICT(keys) DO UPDATE SET ...
    **NOTE**
    - Requires the target table to have a PRIMARY KEY.
    - For JSONB columns: store JSON as text and CAST in SQL.
    """
    if df is None or df.empty:
        return

    engine = get_engine()
    tmp = f"_tmp_{table}"
    df2 = df.copy()

    # Write temp table
    with engine.begin() as conn:
        df2.to_sql(tmp, conn, if_exists="replace", index=False)

        cols = list(df2.columns)
        col_list = ", ".join([f'"{c}"' for c in cols])

        key_list = ", ".join([f'"{k}"' for k in keys])
        update_cols = []
        for c in cols:
            if c not in keys:
                update_cols.append(c)

        set_clause_parts = []
        for c in update_cols:
            set_clause_parts.append(f'"{c}" = EXCLUDED."{c}"')
        set_clause = ", ".join(set_clause_parts)

        sql = f'''
        INSERT INTO {table} ({col_list})
        SELECT {col_list} FROM {tmp}
        ON CONFLICT ({key_list})
        DO UPDATE SET {set_clause};
        '''
        conn.execute(text(sql))
        conn.execute(text(f'DROP TABLE IF EXISTS {tmp};'))


def write_json(table: str, key_col: str, key_val: str, json_col: str, obj: Any) -> None:
    """Write JSON into JSONB column for an existing row."""
    engine = get_engine()
    payload = json.dumps(obj)
    with engine.begin() as conn:
        conn.execute(
            text(f"UPDATE {table} SET {json_col} = CAST(:js AS jsonb) WHERE {key_col} = :kv"),
            {"js": payload, "kv": key_val},
        )
