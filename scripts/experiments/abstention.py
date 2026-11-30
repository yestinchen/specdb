"""Abstention: withhold a request's verdicts when a check on its contract fails. <= 1 extra model call
per request per rule.

    consistency  second reading in clause format (from the clause run, or extracted into `--second-cache`),
                 rendered as SQL and checked by SpecDB against the SQL-format contract like a candidate.
                 Readings differ -> withheld.
    support      support_check.py on the SQL-format contract.

    python -m experiments.abstention agree   --benchmark B --rows R --second-rows R2 --out A
    python -m experiments.abstention support --benchmark B --rows R --cache C --out S
    python -m experiments.abstention report  --name explicit --benchmark B --rows R --agree A --support S --out REPORT

`report`: misses, false alarms and coverage (share of pairs answered) with no rule, each rule, both.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

from common import runlog
from experiments.end_to_end import nl_to_ir
from common.paths import load_benchmark
from experiments.support_check import support_check
from specdb.check import check_statement
from specdb.contracts import ir as IR
from specdb.contracts import surface as contract_format
from specdb.core.io import load_jsonl
from specdb.core.llm import LLMError
from specdb.core.schema import schema_digest


def _base(task_id: str) -> str:
    return task_id.split("__", 1)[0]


def _requests(benchmark: Path) -> dict[str, dict]:
    out = {}
    for r in load_benchmark(benchmark):
        out.setdefault(_base(r["task_id"]), r)
    return out


def _contracts(rows: Path) -> dict[str, dict | None]:
    out = {}
    for r in load_jsonl(rows):
        out.setdefault(_base(r["task_id"]), r.get("contract"))
    return out


def agree_one(job) -> dict:
    """Do the two contracts describe the same change? Checks the second (as SQL) against the first."""
    base, rec, first, second = job
    if first is None or second is None:
        return {"base": base, "agree": False, "why": "missing reading"}
    try:
        sql = IR.render_sql(contract_format.contract(second, db=rec["db"]))
    except ValueError:
        return {"base": base, "agree": False, "why": "second reading not renderable"}
    v = check_statement(rec["db"], contract_format.contract(first, db=rec["db"]), sql)
    return {"base": base, "agree": v["pred"] == "faithful", "why": v["check"]}


def _clause_readings(recs: dict[str, dict], cache_p: Path, url: str, model: str, workers: int,
                     require_cached: bool) -> dict:
    """One clause-format contract per request (one call each), cached in `cache_p`."""
    done = {r["base"]: r["ir"] for r in load_jsonl(cache_p)} if cache_p.exists() else {}

    def one(b):
        q = recs[b]
        for rows in (3, 1, 0):          # digest too long for the context -> fewer sample rows
            try:
                ir, _ = nl_to_ir(q["prompt"], schema_digest(Path(q["db"]), rows), 600, url=url, model=model,
                                 db=q["db"], surface="clause", insert_grammar=True, clause_unknown="drop-cell")
                break
            except LLMError as e:
                if "maximum context length" not in str(e) or rows == 0:
                    raise
        return b, IR.to_dict(ir) if ir is not None else None

    todo = [b for b in recs if b not in done]
    if todo and require_cached:
        raise SystemExit(f"--require-cached: {len(todo)} requests have no recorded reading")
    if todo:
        cache_p.parent.mkdir(parents=True, exist_ok=True)
        with open(cache_p, "a") as fh, ThreadPoolExecutor(workers) as ex:
            for b, ird in ex.map(one, todo):
                fh.write(json.dumps({"base": b, "ir": ird}) + "\n")
                done[b] = ird
    return done


def cmd_agree(a) -> int:
    run = runlog.start("abstention.agree", a)
    recs = _requests(a.benchmark)
    first = _contracts(a.rows)
    if a.second_rows:
        second = _contracts(a.second_rows)
    else:
        second = _clause_readings(recs, a.second_cache, a.url, a.model, a.workers, a.require_cached)
    jobs = [(b, recs[b], first.get(b), second.get(b)) for b in sorted(recs)]
    with ProcessPoolExecutor(a.jobs) as ex:
        res = list(ex.map(agree_one, jobs, chunksize=8))
    a.out.write_text("".join(json.dumps(r) + "\n" for r in res))
    print(json.dumps({"requests": len(res), "agree": sum(r["agree"] for r in res),
                      "disagree_by": dict(Counter(r["why"] for r in res if not r["agree"]))}, indent=1))
    runlog.finish(run, outputs=[a.out])
    return 0


def cmd_support(a) -> int:
    run = runlog.start("abstention.support", a)
    recs, first = _requests(a.benchmark), _contracts(a.rows)
    cache = {r["key"]: r["rep"] for r in load_jsonl(a.cache)} if a.cache.exists() else {}
    out, todo = [], []
    for b, q in sorted(recs.items()):
        ext = first.get(b)
        if not isinstance(ext, dict):
            out.append({"base": b, "flagged": True, "why": "no contract"})
        else:
            todo.append((b, q, ext))
    a.cache.parent.mkdir(parents=True, exist_ok=True)
    with open(a.cache, "a") as fh, ThreadPoolExecutor(a.workers) as ex:
        res = list(ex.map(lambda t: support_check(f"{a.name}:{t[0]}", t[1]["prompt"], t[1]["db"], t[2], url=a.url,
                                                  model=a.model, timeout=600, cache=cache, cache_fh=fh,
                                                  require_cached=a.require_cached), todo))
    for (b, _, _), (flagged, score, status) in zip(todo, res):
        out.append({"base": b, "flagged": flagged, "score": score, "status": status})
    a.out.write_text("".join(json.dumps(r) + "\n" for r in out))
    print(json.dumps({"requests": len(out), "flagged": sum(r["flagged"] for r in out)}, indent=1))
    runlog.finish(run, outputs=[a.out, a.cache])
    return 0


def point(pairs: list[tuple], withheld: set[str]) -> dict:
    """FN/FP on answered pairs, plus coverage."""
    acc = [p for p in pairs if p[0] not in withheld]
    return {"coverage": round(len(acc) / len(pairs), 4) if pairs else None,
            "FN": sum(p[2] == "unfaithful" and p[3] == "faithful" for p in acc),
            "FP": sum(p[2] == "faithful" and p[3] != "faithful" for p in acc),
            "answered_unfaithful": sum(p[2] == "unfaithful" for p in acc),
            "answered_faithful": sum(p[2] == "faithful" for p in acc), "withheld_requests": len(withheld)}


def cmd_report(a) -> int:
    run = runlog.start("abstention.report", a)
    labels = {r["task_id"]: r["label"] for r in load_benchmark(a.benchmark)}
    pairs = [(_base(r["task_id"]), r["task_id"], labels[r["task_id"]], r.get("specdb"))
             for r in load_jsonl(a.rows) if r["task_id"] in labels]
    disagree = {r["base"] for r in load_jsonl(a.agree) if not r["agree"]}
    flagged = {r["base"] for r in load_jsonl(a.support) if r["flagged"]}
    rep = {"name": a.name, "no_gate": point(pairs, set()), "consistency": point(pairs, disagree),
           "support": point(pairs, flagged), "both": point(pairs, disagree | flagged)}
    a.out.write_text(json.dumps(runlog.stamp(rep, run), indent=1) + "\n")
    print(json.dumps({g: {k: v[k] for k in ("coverage", "FN", "FP")} for g, v in rep.items() if g != "name"}, indent=1))
    runlog.finish(run, outputs=[a.out])
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="abstention rules")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("agree", "support", "report"):
        p = sub.add_parser(name)
        p.add_argument("--benchmark", type=Path, required=True)
        p.add_argument("--rows", type=Path, required=True, help="the SQL-format end-to-end rows")
        p.add_argument("--out", type=Path, required=True)
    ag = sub.choices["agree"]
    ag.add_argument("--second-rows", type=Path, help="the clause-format end-to-end rows (the second reading)")
    ag.add_argument("--second-cache", type=Path, help="without --second-rows: clause-format readings, extracted here")
    ag.add_argument("--require-cached", action="store_true")
    sp = sub.choices["support"]
    sp.add_argument("--cache", type=Path, required=True, help="recorded support-check replies")
    sp.add_argument("--name", required=True, help="request-id prefix of the cache keys (the request style)")
    sp.add_argument("--require-cached", action="store_true")
    for p in (ag, sp):
        p.add_argument("--url", default="http://localhost:8003")
        p.add_argument("--model", default="qwen3.5-9b")
        p.add_argument("--workers", type=int, default=24)
    ag.add_argument("--jobs", type=int, default=24)
    rp = sub.choices["report"]
    rp.add_argument("--name", required=True)
    rp.add_argument("--agree", type=Path, required=True)
    rp.add_argument("--support", type=Path, required=True)
    a = ap.parse_args()
    if a.cmd == "agree" and not (a.second_rows or a.second_cache):
        ap.error("agree needs --second-rows or --second-cache")
    return {"agree": cmd_agree, "support": cmd_support, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
