"""File helpers: JSONL in/out, atomic writes, numeric walks."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Iterable


def load_jsonl(path: Path | str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def save_jsonl_atomic(rows: Iterable[dict], path: Path | str) -> None:
    """Write the whole file to a sibling temp file, then rename over it."""
    path = Path(path)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def walk_numeric(d, path: tuple[str, ...] = ()):
    """Yield (path, value) for every int/float leaf of a nested JSON object."""
    if isinstance(d, dict):
        for k, v in d.items():
            yield from walk_numeric(v, path + (str(k),))
    elif isinstance(d, list):
        for i, v in enumerate(d):
            yield from walk_numeric(v, path + (str(i),))
    elif isinstance(d, (int, float)) and not isinstance(d, bool):
        yield path, d
