"""SpecDB on SpecBench end to end: request + candidate statement -> faithful / unfaithful.

The extractor writes the contract from the request + schema digest (`--format sql|clause|json`);
`check_statement` checks each candidate against it. `--reference-contract` uses the benchmark's contract (no model call).
No contract, or over `--verify-timeout` -> blocked; every pair gets a verdict.

Contracts are cached in `--contract-cache` (key: extractor, request, schema), so reruns make no calls for
seen requests; `--require-cached` makes a miss an error.

    python -m experiments.end_to_end --benchmark data/benchmarks/specbench.jsonl --format sql \\
        --extractor-url http://localhost:8003 --extractor-model qwen3.5-9b --insert-grammar \\
        --contract-cache data/cache/contracts_specbench_qwen9b_sql.jsonl \\
        --out data/results/specbench_qwen9b_sql.json --rows-out data/results/specbench_qwen9b_sql_rows.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import signal
import sqlite3
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path

import sqlglot

from common import runlog
from common.paths import load_benchmark
from specdb.check import check_statement
from specdb.contracts import ir as IR
from specdb.contracts import surface as contract_format
from specdb.contracts.canonical import canonical
from specdb.contracts.ground_columns import ground_insert
from specdb.contracts.spec import ir_from_contract
from specdb.core.io import load_jsonl
from specdb.core.llm import LLMError, chat
from specdb.core.schema import schema_digest

# Per-pair deadline. SIGALRM isn't delivered while SQLite runs in C, so a progress handler (installed on
# every connection by `_install_deadline_guard`) aborts the query; SIGALRM is the backstop for Python code.
_deadline = float("inf")
_sqlite_connect = sqlite3.connect


def _install_deadline_guard() -> None:
    def connect(*args, **kwargs):
        con = _sqlite_connect(*args, **kwargs)
        con.set_progress_handler(lambda: 1 if time.monotonic() > _deadline else 0, 40000)
        return con
    sqlite3.connect = connect


@dataclass(frozen=True)
class Config:
    """Run settings (go into the run record)."""
    format: str = "sql"                  # sql | clause | json
    clause_unknown: str = "strict"       # clause format: `drop-cell` drops an UNKNOWN INSERT cell
    insert_grammar: bool = False         # put the INSERT shape in the system prompt
    constrained: bool = False            # json format: constrained decoding
    exec_rows: int = 200                 # rows per table of the sampled copy (0 = stored db)


# ------------------------------------------------------------------ request contract

def nl_to_ir(nl: str, digest: str, timeout: float, url: str | None = None, model: str | None = None,
             json_schema: dict | None = None, reply_out: list | None = None, db: str | None = None,
             surface: str = "sql", insert_grammar: bool = False, clause_unknown: str = "strict"):
    """(contract or None, status) from request + schema digest. A bad reply is just a status (`no_reply`,
    `bad_*`, ...); only transport failures raise `LLMError`."""
    reply = chat(contract_format.system_prompt(surface, insert_grammar=insert_grammar),
                 f"Schema and sample rows:\n{digest}\n\nRequest: {nl}\n\nIR:",
                 temperature=0.0, max_tokens=500, timeout=timeout, url=url, model=model, json_schema=json_schema)
    if reply_out is not None:
        reply_out.append(reply)
    if not reply:
        return None, "no_reply"
    return contract_format.parse_reply(reply, surface, db=db, unknown=clause_unknown)


def _extract_one(task):
    """(base, contract, status, reply of a failed extraction or None)."""
    base, prompt, timeout, url, model, db, cfg = task
    schema = contract_format.json_decoding_schema() if cfg.constrained else None
    replies: list[str] = []
    # digest too long for the context -> retry with fewer sample rows
    for rows in (3, 1, 0):
        try:
            ir, status = nl_to_ir(prompt, schema_digest(Path(db), rows), timeout, url=url, model=model,
                                  json_schema=schema, reply_out=replies, db=db, surface=cfg.format,
                                  insert_grammar=cfg.insert_grammar, clause_unknown=cfg.clause_unknown)
            break
        except LLMError as e:
            if "maximum context length" not in str(e) or rows == 0:
                raise
    return base, ir, status, (replies[0] if replies and ir is None else None)


def _cache_key(prompt: str, digest: str, model: str) -> str:
    """Cache key over extractor (model+format), request and schema digest."""
    h = hashlib.sha256()
    for part in (model, prompt, digest):
        h.update(part.encode("utf-8", "replace"))
        h.update(b"\x00")
    return h.hexdigest()


def _base(task_id: str) -> str:
    return task_id.split("__", 1)[0]


# ------------------------------------------------------------------ one pair

def verify_pair(rec: dict, contract, status: str, shapes: dict, cfg: Config) -> dict:
    if contract is not None:     # drop INSERT columns the request doesn't state
        g = ground_insert(IR.to_dict(contract), rec.get("prompt", ""), rec["db"], drop_autopk=False)
        if g["changed"]:
            contract = contract_format.contract(g["new_ir"], db=rec["db"])
    v = (check_statement(rec["db"], contract, rec["candidate_sql"], shapes, cfg.exec_rows) if contract is not None
         else {"pred": "unfaithful", "check": "no_contract", "status": status})
    row = {"task_id": rec["task_id"], "label": rec["label"], "op": rec.get("op"),
           "specdb": v["pred"], "check": v["check"], "contract_status": v["status"],
           "contract": IR.to_dict(contract) if contract is not None else None,
           "contract_sql": rec["_contract_sql"]}
    return row


class _Timeout(BaseException):
    """BaseException so no `except Exception` in the checks swallows it."""


def _blocked_row(rec: dict, check: str) -> dict:
    """Row for a pair whose check did not finish: blocked by SpecDB."""
    return {"task_id": rec["task_id"], "label": rec["label"], "op": rec.get("op"), "specdb": "unfaithful",
            "check": check, "contract_status": check, "contract": None, "contract_sql": rec["_contract_sql"]}


def _verify_chunk(chunk: list[dict], contracts: dict, timeout: float, cfg: Config) -> tuple[list[dict], int, int]:
    """Verify a chunk in one worker, each pair under the deadline."""
    global _deadline
    _install_deadline_guard()
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(_Timeout()))
    rows, n_timeout, n_error = [], 0, 0
    shapes: dict = {}
    for rec in chunk:
        contract, status = contracts[_base(rec["task_id"])]
        t0 = time.monotonic()
        _deadline = t0 + timeout
        signal.setitimer(signal.ITIMER_REAL, timeout + 10.0)
        try:
            row = verify_pair(rec, contract, status, shapes, cfg)
            n_timeout += time.monotonic() - t0 > timeout
        except (_Timeout, sqlite3.OperationalError, sqlglot.errors.SqlglotError) as e:
            if isinstance(e, sqlite3.OperationalError) and str(e) != "interrupted":
                raise
            row = _blocked_row(rec, "verify_timeout" if isinstance(e, _Timeout) else "verify_error")
            if not isinstance(e, _Timeout):
                row["error"] = f"{type(e).__name__}: {e}"[:300]
            n_timeout += isinstance(e, _Timeout)
            n_error += not isinstance(e, _Timeout)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            _deadline = float("inf")
        rows.append(row)
    return rows, n_timeout, n_error


# ------------------------------------------------------------------ run

def _contracts(args, cfg: Config, recs: list[dict]) -> tuple[dict, list[dict], int]:
    """(base -> (contract, status), failed extractions with replies, number of cache misses)."""
    if args.reference_contract:
        out = {}
        for r in recs:
            c = ir_from_contract(r["contract"])
            out.setdefault(_base(r["task_id"]),
                           (canonical(c, db=r["db"]), "ok") if c is not None else (None, "no_reference_contract"))
        return out, [], 0
    model = args.extractor_model
    # key = extractor + format; the UNKNOWN mode only changes parsing, so drop-cell reuses strict's replies
    sig_model = model + (f"+{cfg.format}" if cfg.format != "json" else "")
    tasks, keys, digests = {}, {}, {}
    for r in recs:
        b = _base(r["task_id"])
        if b not in tasks:
            if r["db"] not in digests:
                digests[r["db"]] = schema_digest(Path(r["db"]))
            tasks[b] = (b, r["prompt"], args.chat_timeout, args.extractor_url, model, r["db"], cfg)
            keys[b] = _cache_key(r["prompt"], digests[r["db"]], sig_model)
    cache = {}
    if args.contract_cache.exists():
        for e in load_jsonl(args.contract_cache):
            cache[e["sig"]] = e
    out, failures, misses = {}, [], []
    for b, task in tasks.items():
        e = cache.get(keys[b])
        if e is None:
            misses.append(task)
        elif e.get("intent_ir"):
            out[b] = (contract_format.contract(e["intent_ir"], db=task[5]), e.get("intent_status"))
        elif "reply" in e:          # unparsed reply: reparse with the current reader
            ir, status = ((None, "no_reply") if not e["reply"] else
                          contract_format.parse_reply(e["reply"], cfg.format, db=task[5], unknown=cfg.clause_unknown))
            out[b] = (ir, status)
            if ir is None:
                failures.append({"base": b, "status": status, "reply": e["reply"]})
        else:
            out[b] = (None, e.get("intent_status"))
    print(f"contract cache: {len(tasks) - len(misses)} hit / {len(misses)} miss ({model})", flush=True)
    if misses and args.require_cached:
        raise SystemExit(f"--require-cached: {len(misses)} requests have no recorded extraction")
    if misses:
        args.contract_cache.parent.mkdir(parents=True, exist_ok=True)
        with args.contract_cache.open("a") as fh, ThreadPoolExecutor(max_workers=args.jobs) as ex:
            futs = [ex.submit(_extract_one, t) for t in misses]
            try:
                for i, fut in enumerate(as_completed(futs), 1):
                    b, ir, status, reply = fut.result()      # transport failure stops the run
                    out[b] = (ir, status)
                    entry = {"sig": keys[b], "model": model, "intent_ir": IR.to_dict(ir) if ir is not None else None,
                             "intent_status": status}
                    if ir is None:
                        entry["reply"] = reply
                        failures.append({"base": b, "status": status, "reply": reply})
                    fh.write(json.dumps(entry) + "\n")
                    fh.flush()
                    if i % 50 == 0 or i == len(futs):
                        print(f"  extracted [{i}/{len(futs)}]", flush=True)
            except BaseException:
                ex.shutdown(wait=False, cancel_futures=True)
                raise
    return out, failures, len(misses)


def _score(rows: list[dict], key: str) -> dict:
    """FN = approved unfaithful, FP = blocked faithful."""
    return {"FN": sum(r["label"] == "unfaithful" and r[key] == "faithful" for r in rows),
            "FP": sum(r["label"] == "faithful" and r[key] != "faithful" for r in rows)}


def main() -> int:
    ap = argparse.ArgumentParser(description="SpecDB end to end on SpecBench")
    ap.add_argument("--benchmark", type=Path, required=True)
    ap.add_argument("--format", choices=("sql", "clause", "json"), default="sql",
                    help="contract format the extractor writes")
    ap.add_argument("--clause-unknown", choices=("strict", "drop-cell"), default="strict",
                    help="clause format: `drop-cell` drops an UNKNOWN cell of an INSERT row instead of "
                         "rejecting the contract")
    ap.add_argument("--insert-grammar", action="store_true",
                    help="state the INSERT contract shape in the extractor's system prompt")
    ap.add_argument("--constrained", action="store_true",
                    help="json format: constrain decoding to the contract grammar")
    ap.add_argument("--extractor-url", default="http://localhost:8003")
    ap.add_argument("--extractor-model", default="qwen3.5-9b")
    ap.add_argument("--reference-contract", action="store_true",
                    help="each request's contract is the benchmark's reference contract (no model call)")
    ap.add_argument("--contract-cache", type=Path, help="recorded extractions (read, and appended to)")
    ap.add_argument("--require-cached", action="store_true", help="a cache miss is an error (no model call)")
    ap.add_argument("--exec-rows", type=int, default=200,
                    help="rows per table of the sampled copy the execution checks run on; 0 = the stored database")
    ap.add_argument("--jobs", type=int, default=32, help="concurrent extraction calls")
    ap.add_argument("--verify-jobs", type=int, default=24, help="worker processes of the checks")
    ap.add_argument("--chat-timeout", type=float, default=120.0)
    ap.add_argument("--verify-timeout", type=float, default=120.0,
                    help="seconds per pair; a pair whose check does not finish is blocked")
    ap.add_argument("--out", type=Path, required=True, help="report (JSON)")
    ap.add_argument("--rows-out", type=Path, required=True, help="one verdict row per pair (JSONL)")
    ap.add_argument("--failures-out", type=Path, help="failed extractions with their replies (JSONL)")
    ap.add_argument("--contract-sql-out", type=Path,
                    help="each request's extracted contract as SQL ({base, raw})")
    args = ap.parse_args()
    if not args.reference_contract and args.contract_cache is None:
        ap.error("--contract-cache is required unless --reference-contract")
    cfg = Config(format=args.format, clause_unknown=args.clause_unknown, insert_grammar=args.insert_grammar,
                 constrained=args.constrained, exec_rows=args.exec_rows)
    run = runlog.start("end_to_end", args, inputs=[args.benchmark], config=asdict(cfg))
    recs = load_benchmark(args.benchmark)
    contracts, failures, n_miss = _contracts(args, cfg, recs)

    contract_sql = {}
    for b, (c, _) in contracts.items():
        try:
            contract_sql[b] = IR.render_sql(c) if c is not None else None
        except ValueError:
            contract_sql[b] = None
    for r in recs:
        r["_contract_sql"] = contract_sql[_base(r["task_id"])]
    if args.failures_out is not None:
        args.failures_out.write_text("".join(json.dumps(f) + "\n" for f in failures))
    if args.contract_sql_out is not None:
        args.contract_sql_out.write_text("".join(json.dumps({"base": b, "raw": s}) + "\n"
                                                 for b, s in contract_sql.items()))

    # all pairs of a request go to one worker so request-level work is done once
    by_request: dict = {}
    for r in recs:
        by_request.setdefault(_base(r["task_id"]), []).append(r)
    chunks: list[list[dict]] = [[] for _ in range(args.verify_jobs)]
    for i, group in enumerate(by_request.values()):
        chunks[i % args.verify_jobs].extend(group)
    rows, n_timeout, n_error = [], 0, 0
    with ProcessPoolExecutor(max_workers=args.verify_jobs) as ex:
        futs = [ex.submit(_verify_chunk, ch, {_base(r["task_id"]): contracts[_base(r["task_id"])] for r in ch},
                          args.verify_timeout, cfg) for ch in chunks if ch]
        for i, fut in enumerate(as_completed(futs), 1):
            part, nt, ne = fut.result()
            rows.extend(part)
            n_timeout, n_error = n_timeout + nt, n_error + ne
            print(f"  verified [{i}/{len(futs)} chunks] ({len(rows)} pairs, {n_timeout} timeout, "
                  f"{n_error} error)", flush=True)
    rows.sort(key=lambda r: r["task_id"])

    per_request = {}
    for r in rows:
        per_request.setdefault(_base(r["task_id"]), r)
    report = {
        "benchmark": str(args.benchmark), "pairs": len(rows), "requests": len(per_request),
        "extractor": None if args.reference_contract else {"url": args.extractor_url, "model": args.extractor_model},
        "reference_contract": args.reference_contract, "config": asdict(cfg),
        "results": {"specdb": _score(rows, "specdb")},
        "checks": dict(Counter(r["check"] for r in rows)),
        "contract_status": dict(Counter(r["contract_status"] for r in per_request.values())),
        "verify_timeout": n_timeout, "verify_error": n_error,
    }
    args.rows_out.parent.mkdir(parents=True, exist_ok=True)
    args.rows_out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    args.out.write_text(json.dumps(runlog.stamp(report, run), indent=1) + "\n")
    print(json.dumps({k: report[k] for k in ("pairs", "results", "checks")}, indent=1))
    runlog.finish(run, outputs=[args.out, args.rows_out],
                  counts={"pairs": len(rows), "cache_misses": n_miss, "failed_extractions": len(failures)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
