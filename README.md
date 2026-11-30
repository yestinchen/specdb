# SpecDB

SpecDB checks whether a generated SQLite write matches a request contract, which describes the intended change. It handles single statements and multi-statement programs using structural, symbolic, and execution checks. [Checker source](specdb/check.py)

## Run the example

Use Python 3.11 or later and run these commands from the repository root.

```bash
python -m pip install .
python example.py
```

The example creates a temporary SQLite database and prints verdicts for a matching write and one that updates too many rows.

The [benchmark JSONL files](data/benchmarks/) contain SpecBench and SpecProgram. Each row’s `db` field gives the expected SQLite file path relative to `data/`. The databases come from [Spider 1.0](https://yale-lily.github.io/spider) and [BIRD](https://bird-bench.github.io/).

Recorded verdicts and summaries are in [data/results/](data/results/). Run `git lfs pull` to fetch the data files if needed.

## Experiments

See [scripts/README.md](scripts/README.md) to evaluate SpecDB on SpecBench and SpecProgram.
