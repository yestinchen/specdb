# Cleanup notes

Things found while reading the code that should be fixed or removed before release. Add an entry when
something is found; mark it done (with the commit) when it is fixed, rather than deleting it.
This file itself is not part of the release.

## Open

- [ ] **Remove the whole `tests/` folder** (the user's plan, 2026-11-13). These go with it: `scripts/tests.sh`,
  `pytest.ini` (`testpaths = tests`), and the README lines that mention them (`README.md:34`, `:35`, `:73`).
  Some docstrings point at tests as evidence, e.g. `specdb/dialect/sqlite_dyn.py` says each typing rule is
  run in `tests/symbolic/test_dynamic_typing.py`; reword those when the folder goes. `tests/` is
  skipped in the docstring and comment shortening pass.

### Unused code (found in the docstring and comment pass, 2026-11-13; line numbers are after that pass)

- [ ] `benchmarks/dbstate.py`: an empty module that nothing imports. Delete it.
- [ ] `specdb/dialect/sqlite.py:644-648`: the class attributes `_AGGREGATE`, `_NONDETERMINISTIC`, `_CLOCK` and
  `_SCALAR` are never read. `sqlite.py:1199`: `_STORE_CACHE` is never used.
- [ ] `specdb/dialect/sqlite_dyn.py:355`: `render_tenths` is only used by tests.
- [ ] `specdb/baselines/execution.py`: `_CMP`, `_MAX_SYNTH` and `_literal_value` are never used.
  `ExecSession.sample` and `_sample_prepare` aren't used outside the file (`experiments/end_to_end.py` only
  calls `.full`).
- [ ] `specdb/core/io.py`: `walk_numeric` has no callers.
- [ ] `specdb/core/sqltext.py`: `literals`, `statement_tables` and `where_sql` are never imported.
  `execution/engine.py` has its own `statement_tables`, and `execution/instances.py` `_where_clause` duplicates
  `where_sql`.
- [ ] `benchmarks/labels.py`: `judge_frozen(col_proj=...)` is never passed by any caller.
- [ ] `benchmarks/writer.py` `nl_user` / `_gloss`: the `profile` param is unused (`statement_user` passes None).
- [ ] `experiments/support_check.py:~262`: the reply always gets `"coverage": None`, and nothing reads it.
- [ ] `specdb/symbolic/program.py:~136`: `_norm()` is never called.
- [ ] `specdb/symbolic/bounded.py:~61`: the module-level `load_table_meta()` wrapper has no callers (everyone
  uses `d.load_table_meta`).
- [ ] `specdb/symbolic/solver.py`: `parse_stmt` and `_row_local` are only used by tests.
- [ ] `specdb/symbolic/canonical.py` `_canon_cmp`: the integer-boundary shift never runs, because its only
  caller (`bounded._subq_key`) passes `shape=None`.

### Redundant or odd code

- [ ] `specdb/dialect/base.py:~412`: in `PostgresDialect.literal`, the `hint in ("int", "bool") and ...` branch
  returns the same value as the line after it.
- [ ] `specdb/dialect/sqlite.py:~795` and `specdb/execution/program_oracle.py:~127`: local imports that repeat
  module-level ones (`TokenType`, `sqlite3`).
- [ ] `specdb/execution/instances.py` `_matching_row` is basically `_query_one(conn, table, _where_clause(...))`.
- [ ] `specdb/execution/coverage_instances.py:~172,~191`: `local is not None` is always true (`_local` returns a
  string).
- [ ] `specdb/execution/coverage_instances.py:~225`: the string suffix `'_v168'` looks like a plan/version id
  left in code.
- [ ] `benchmarks/labels.py:~67,~87`: `tables = None` is assigned twice.
- [ ] `benchmarks/witness.py` `_program_try`: the `program_witness(...)` try/except block appears twice.
- [ ] `benchmarks/profile.py` `profile_table`: `autoinc` checks `len(pk_cols) == 1` twice.
- [ ] `benchmarks/solvers.py` `clean()`: the `None` branch exists only for some old cached draws.
- [ ] `specdb/symbolic/bounded.py` `_is_v5()`, and the Abstain message "IR v5: lowered via its rendering", put a
  version tag in a name.
- [ ] `specdb/symbolic/solver.py:~284`: `_strip = strip_parens` is an alias used once. `bounded.py:~152`:
  `_eq_vals()` is a one-line wrapper around `same_value`.
- [ ] `specdb/symbolic/program_bounded.py` `_insert`: `present = [r for r in rows + new]` appears twice.
- [ ] `experiments/finetune/train_lora.py:~114`: the runlog stage is `"finetune.train_ir_lora"`, which doesn't match
  the module `train_lora`, so its logs go under `data/logs/finetune.train_ir_lora/`.
- [ ] `experiments/finetune/merge_adapter.py:~73-80`: the `--from-4bit` help text is a long measurement
  anecdote. It's a string, so the docstring pass left it alone.
- [ ] `benchmarks/program_templates.py` `p.cascade`: with foreign keys on, most builds may be dropped as
  `shape_mismatch_ordered`. Check how many survive.
## Done

- [x] **`specdb/contracts/autokey.py` was dead code: deleted** (uncommitted on `review`, 2026-11-13).
  `unstated_auto_keys` had no caller outside its test in `tests/symbolic/test_checker_fixes.py`, which was
  removed too. The checker stopped removing unstated automatic keys from candidates in db834f66, and
  SpecBench v6.0.5 (362b435f) drops the pairs whose candidate writes one.
- [x] **`specdb/contracts/anchors.py`: `is_anchored` docstring mentioned "operators" that don't exist.**
  Rewritten in the docstring shortening pass (uncommitted, 2026-11-13).
- [x] **`specdb/core/io.py:1`: module docstring listed "content hashes" that don't exist.** Fixed in the same
  pass. That pass also fixed about 40 other docstrings and comments that were wrong about the code. They named
  functions or test files that don't exist, or described different behavior: FK enforcement in statement
  execution, the `dup` instance family, IN case sensitivity, the `baselines/execution.py` time budget, and
  others.

## Sync of 2026-11-30

The checker, benchmarks (v6.1.2) and experiments were brought up to the development repository
(`~/workspace/sqlp`, plans 202-217) by `scripts/release/export_release_data.py` and
`scripts/release/export_release_caches.py` there plus a hand port of the checker and the evaluation modules.
New modules: `experiments/ablation.py`, `llm_baselines.py`, `verieql.py` (+ `verieql_run.py`,
`z3_formula_size.py`), `program_abstention.py`, `cost.py`, `stress.py`; `results.py` and `tables.py` rewritten
for the paper's current tables. The unused-code list above predates the port and was not re-checked; `tests/`
was kept (and extended) for the port's verification, pending the removal plan above.
