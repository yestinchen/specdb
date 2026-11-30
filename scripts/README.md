# SpecDB experiments

Use Python 3.11+ and run from the repository root. Place the Spider and BIRD
SQLite databases at the paths in each benchmark's `db` field, relative to `data/`.

```bash
python -m pip install .
STAGE=reference bash scripts/experiments.sh  # benchmark contracts; no model calls
```

For contract extraction, serve Qwen3.5-9B in a separate vLLM environment
with the model downloaded to the Hugging Face cache:

```bash
MODEL=qwen9b bash scripts/serve.sh
STAGE=specbench,formats,styles bash scripts/experiments.sh
```

Stages: `reference`, `specbench`, `formats`, `styles`, `gpt6luna`,
`specprogram`, `abstention`. Omit `STAGE` to run all in order; API stages need
`OPENAI_API_KEY`. Abstention uses earlier stages' outputs.

Reports and per-pair verdicts go to `data/results/`. Set `URL` for an existing
model server, `SPECDB_DATA` for another data directory, or `DRY_RUN=1` to print
commands. `CACHED=1` requires separately supplied extractions in `data/cache/`.

`bash scripts/finetune.sh` trains and evaluates extractors; it requires separate
training data, model weights, and a GPU environment (`TRAIN_PY`) with torch,
transformers, and peft.
