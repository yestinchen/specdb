"""Data layout. Everything lives under `DATA` (`<repo>/data`, or `$SPECDB_DATA`).

    databases/    BIRD and Spider SQLite dbs
    benchmarks/   SpecBench (3 request styles) and SpecProgram
    cache/        recorded model outputs (contracts and support-check replies)
    results/      per-pair verdicts (`*_rows.jsonl`) and reports (`*.json`)
    tables/       recorded paper tables and figure
    build/        benchmark construction intermediates
    models/       fine-tuned extractors
    logs/         run records
"""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("SPECDB_DATA", ROOT / "data")).resolve()
DATABASES = DATA / "databases"
BENCHMARKS = DATA / "benchmarks"
CACHE = DATA / "cache"
RESULTS = DATA / "results"
TABLES = DATA / "tables"
BUILD = DATA / "build"
MODELS = DATA / "models"
LOGS = DATA / "logs"

SPECBENCH = BENCHMARKS / "specbench.jsonl"
SPECBENCH_STYLES = {"explicit": SPECBENCH, "scenario": BENCHMARKS / "specbench_scenario.jsonl",
                    "implicit": BENCHMARKS / "specbench_implicit.jsonl"}
SPECPROGRAM = BENCHMARKS / "specprogram.jsonl"


def database(path: str) -> str:
    """Absolute db path for a benchmark row (rows store it relative to `DATA`)."""
    p = Path(path)
    return str(p if p.is_absolute() else DATA / p)


def load_benchmark(path: Path) -> list[dict]:
    """Benchmark pairs with db paths resolved."""
    rows = []
    with open(path) as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                r["db"] = database(r["db"])
                rows.append(r)
    return rows
