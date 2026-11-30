"""Schema text for prompts: tables, columns, foreign keys and a few sample rows."""
from __future__ import annotations

import sqlite3
from pathlib import Path


def schema_digest(db: Path, sample_rows: int = 3) -> str:
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        tables = [r[0] for r in con.execute(
            "SELECT name FROM sqlite_master WHERE type='table' "
            "AND name NOT LIKE 'sqlite_%' AND sql IS NOT NULL")]
        parts: list[str] = []
        for t in tables:
            info = con.execute(f'PRAGMA table_info("{t}")').fetchall()
            parts.append(f"TABLE {t} (" + ", ".join(f"{r[1]} {r[2]}" for r in info) + ")")
            for fk in con.execute(f'PRAGMA foreign_key_list("{t}")').fetchall():
                parts.append(f"  FK {t}.{fk[3]} -> {fk[2]}.{fk[4]}")
            try:
                cur = con.execute(f'SELECT * FROM "{t}" LIMIT {sample_rows}')
                names = [d[0] for d in cur.description]
                for row in cur.fetchall():
                    parts.append("  e.g. " + ", ".join(f"{n}={v!r}" for n, v in zip(names, row)))
            except sqlite3.Error:
                pass
        return "\n".join(parts)
    finally:
        con.close()
