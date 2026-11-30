"""Abstention on SpecProgram: withhold a request's verdicts when a test on its program contract fails.

The checked contract is the end-to-end run's SQL-format program contract. Both tests run once per request; a
flagged request's pairs get no decision (<= 1 extra model call per request per test).

    second    the second program contract in the clause format: one block per statement, each opened by a
              STEP line, read by the single-write clause reader -> data/cache/contracts_specprogram_<model>_clause.json
    agree     the consistency test: the second contract, rendered as SQL steps, checked against the SQL contract
              as a candidate program (contract rule, program symbolic check, bounded program search, execution
              check on the sampled instance) -> --out (one row per request)
    support   the request alignment test: one critic call per request over the program's parts and the
              whole program -> --out; replies cached in data/cache/support_check_specprogram_<model>.jsonl
    report    misses, false alarms and coverage with no test, each test, both -> --out

    python -m experiments.program_abstention second  --benchmark B --url U --model M --model-tag qwen9b
    python -m experiments.program_abstention agree   --benchmark B --first C --model-tag qwen9b --out A [--jobs 24]
    python -m experiments.program_abstention support --benchmark B --first C --url U --model M --model-tag qwen9b --out S
    python -m experiments.program_abstention report  --benchmark B --rows R --agree A --support S --out REPORT
"""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

from common import runlog
from common.paths import CACHE, load_benchmark
from experiments import support_check as SC
from experiments.abstention import point
from experiments.programs import extract_program, repair
from specdb import check as C
from specdb.contracts import ir as IR
from specdb.contracts import surface
from specdb.core.io import load_jsonl
from specdb.core.llm import chat, extract_json
from specdb.core.schema import schema_digest
from specdb.symbolic.solver import load_shape


def _requests(benchmark: Path) -> dict[str, dict]:
    out = {}
    for r in load_benchmark(benchmark):
        out.setdefault(r["base"], r)
    return out


def contract_irs(ext: list | None, db: str) -> list | None:
    """A recorded program contract as SpecDB checks it: each step in the canonical form, then the encoding
    repairs of the end-to-end run."""
    if ext is None:
        return None
    irs = [surface.contract(d, db=db) for d in ext]
    shapes = {}
    for i in irs:
        if i.table.lower() not in shapes:
            shapes[i.table.lower()] = load_shape(db, i.table) or {}
    return repair(irs, shapes)


# ------------------------------------------------------------------ the second contract

_CLAUSE_HEAD = "Line order does not matter. The claims are:\n"


def _program_clause_system() -> str:
    """The single-write clause format once per statement, in execution order, each statement's claims after
    a `STEP <n>` line; the single-write examples stay as written."""
    single = surface.system_prompt("clause", insert_grammar=True)
    grammar = single.split(_CLAUSE_HEAD, 1)[1]
    return ("You convert a natural-language data-maintenance request into a PROGRAM CONTRACT: the "
            "data-maintenance statements that carry it out, in execution order, using ONLY the request and "
            "the schema. Write each statement as a block that begins with a line STEP <n> (STEP 1, STEP 2, "
            "...) followed by that statement's claims, one claim per line. Output ONLY the blocks, no "
            "explanation and no code fence. Within a block, line order does not matter. The claims of one "
            "statement are:\n" + grammar +
            "\nThe examples show single statements separated by ---. In your output, start every statement "
            "with its STEP line.")


def _clause_blocks(reply: str) -> list[str]:
    """The statement blocks of a clause program reply: split at STEP lines and at --- lines."""
    blocks, cur = [], []
    for line in surface._strip_fence(reply or "").splitlines():
        if re.fullmatch(r"\s*(STEP\s*\d+\s*:?|-{3,})\s*", line, flags=re.I):
            blocks.append(cur)
            cur = []
        else:
            cur.append(line)
    blocks.append(cur)
    return ["\n".join(b).strip() for b in blocks if "\n".join(b).strip()]


def extract_program_clause(prompt: str, schema_ddl: str, db: str, url: str, model: str, timeout: float) -> list | None:
    """Program contract through the clause format, or None if a block does not read."""
    raw = chat(_program_clause_system(), f"Schema:\n{schema_ddl}\n\nRequest: {prompt}\n\nProgram contract:",
               temperature=0.0, max_tokens=1400, timeout=timeout, url=url, model=model)
    blocks = _clause_blocks(raw)
    if not blocks:
        return None
    out = []
    for b in blocks:
        ir, status = surface.parse_reply(b, "clause", db=db, unknown="drop-cell")
        if status != "ok":
            return None
        out.append(ir)
    return out


def _second_path(a) -> Path:
    return CACHE / f"contracts_specprogram_{a.model_tag}_{a.second}.json"


def cmd_second(a) -> int:
    run = runlog.start("program_abstention.second", a, inputs=[a.benchmark])
    reqs = _requests(a.benchmark)
    cache_p = _second_path(a)
    cache = json.loads(cache_p.read_text()) if cache_p.exists() else {}
    todo = {q["prompt"]: (q["schema_ddl"], q["db"]) for q in reqs.values() if q["prompt"] not in cache}
    print(f"second ({a.second}): {len(reqs)} requests, {len(todo)} to run", flush=True)
    if todo and a.require_cached:
        raise SystemExit(f"--require-cached: {len(todo)} requests have no recorded second contract")

    def one(item):
        p, (s, db) = item
        extract = extract_program_clause if a.second == "clause" else extract_program
        irs = extract(p, s, db, a.url, a.model, a.chat_timeout)
        return p, ([IR.to_dict(i) for i in irs] if irs else None)

    try:
        with ThreadPoolExecutor(a.workers) as ex:
            futs = [ex.submit(one, it) for it in todo.items()]
            for i, f in enumerate(as_completed(futs), 1):
                p, v = f.result()          # a transport failure stops the run
                cache[p] = v
                if i % 50 == 0 or i == len(futs):
                    print(f"  [{i}/{len(futs)}]", flush=True)
    finally:                               # keep what was extracted, so a rerun resumes
        cache_p.parent.mkdir(parents=True, exist_ok=True)
        cache_p.write_text(json.dumps(cache))
    print(json.dumps({"requests": len(reqs), "no_contract": sum(cache.get(q["prompt"]) is None for q in reqs.values())}))
    runlog.finish(run, outputs=[cache_p])
    return 0


# ------------------------------------------------------------------ consistency test

def agree_one(args) -> dict:
    """Do the two program contracts describe the same change? The SQL contract is the specification and the
    second contract, rendered as SQL steps, the candidate, decided as SpecDB decides a program."""
    base, db, ext_a, ext_b = args
    if ext_a is None or ext_b is None:
        return {"base": base, "agree": False, "why": "missing contract"}
    try:
        irs_a, irs_b = contract_irs(ext_a, db), contract_irs(ext_b, db)
    except ValueError:
        return {"base": base, "agree": False, "why": "malformed contract"}
    if C.contract_error(db, irs_a):
        return {"base": base, "agree": False, "why": "first contract fails"}
    if C.contract_error(db, irs_b):
        return {"base": base, "agree": False, "why": "second contract fails"}
    steps_b = [IR.render_sql(i) for i in irs_b]
    v = C.check_program(db, irs_a, steps_b)
    return {"base": base, "agree": v["pred"] == "faithful", "why": v["check"]}


def cmd_agree(a) -> int:
    run = runlog.start("program_abstention.agree", a, inputs=[a.benchmark, a.first, _second_path(a)])
    reqs = _requests(a.benchmark)
    first = json.loads(a.first.read_text())
    second = json.loads(_second_path(a).read_text())
    jobs = [(b, q["db"], first.get(q["prompt"]), second.get(q["prompt"])) for b, q in sorted(reqs.items())]
    with ProcessPoolExecutor(a.jobs) as ex:
        res = list(ex.map(agree_one, jobs, chunksize=4))
    a.out.write_text("".join(json.dumps(r) + "\n" for r in res))
    print(json.dumps({"requests": len(res), "agree": sum(r["agree"] for r in res),
                      "disagree_by": dict(Counter(r["why"] for r in res if not r["agree"]))}, indent=1))
    runlog.finish(run, outputs=[a.out])
    return 0


# ------------------------------------------------------------------ request alignment test

# The program variant of the single-write critic: the same two questions over a sequence of operations.
# Question (2) adds the program-level parts (every requested operation present once, an order that gives the
# requested result); order is not an atom, since many programs do not depend on it.
PROGRAM_SYSTEM = """You audit a mechanical database PROGRAM extracted from a user's
request: a sequence of operations that run in the listed order. You get the REQUEST,
the schema, optional DB EVIDENCE (values from the database linked to the request), a
DESCRIPTION of the whole program as numbered steps, and a numbered list of ATOMS
asserted by the steps (each step's target, written values, row conditions, how
conditions combine). Answer two questions.

(1) For each atom decide whether the request (or an explicit DB/schema link of a
request phrase) actually asks for it. Mark supported=false ONLY when the request
states something genuinely different or never mentions the atom's value/condition
at all (a hallucinated or altered atom). Formatting, casing, synonyms, and
DB-linked forms of a stated value are supported.

(2) Decide whether the program carries out everything the request asks for --
every requested operation, every condition on which rows are affected, and every
value written. Synonyms, casing, and formatting differences are fine. Answer
complete=false if the program leaves out any operation, condition or change the
request states, performs an operation the request does not ask for or performs one
twice, affects a broader or narrower set of rows than the request asks for, or runs
its steps in an order that does not give the result the request asks for.

Output {"atoms":[{"id","supported"}], "complete": true|false}."""


def program_parts(ext: list[dict]) -> list[dict]:
    """The parts of every step, numbered by step."""
    out = []
    for k, step in enumerate(ext, 1):
        for p in SC.contract_parts(step):
            out.append(dict(p, path=f"step{k}.{p['path']}", text=f"step {k}: {p['text']}"))
    return out


def program_evidence(db: str, tables: list[str], nl: str) -> dict:
    """Value links of the request and sample values of every table the steps touch."""
    ev = {"value_links": "", "samples": {}}
    for t in dict.fromkeys(tables):
        e = SC.db_evidence(db, t, nl)
        ev["value_links"] = ev["value_links"] or e["value_links"]
        ev["samples"].update({f"{t}.{c}": v for c, v in e["samples"].items()})
    return ev


def program_flags(base: str, nl: str, db: str, ext: list[dict], a, cache: dict, cache_fh) -> dict:
    """One critic call: flagged when an atom is unsupported, the program is incomplete, or the reply does
    not parse. Replies are recorded per request."""
    parts = program_parts(ext)
    key = f"{base}::program::one"
    rep = cache.get(key)
    if rep is None:
        if a.require_cached:
            raise SystemExit(f"--require-cached: no recorded alignment reply for {base}")
        desc = " ".join(f"Step {k}: {SC.describe(s)}" for k, s in enumerate(ext, 1))
        ev = program_evidence(db, [s.get("table") for s in ext], nl)
        evidence = []
        if ev["value_links"]:
            evidence.append("DB EVIDENCE (linked values):\n" + ev["value_links"])
        if ev["samples"]:
            evidence.append("DB EVIDENCE (sample values): " + json.dumps(ev["samples"], default=str)[:1200])
        listing = "\n".join(f"{i}. {p['text']}" for i, p in enumerate(parts))
        user = (f"REQUEST: {nl}\nSchema: {schema_digest(Path(db), sample_rows=0)}\n"
                f"{chr(10).join(evidence) + chr(10) if evidence else ''}DESCRIPTION: {desc}\n"
                f"ATOMS:\n{listing}\nReturn atoms for ids 0..{len(parts) - 1}.")
        obj = extract_json(chat(PROGRAM_SYSTEM, user, temperature=0.0, max_tokens=1400, timeout=a.chat_timeout,
                                url=a.url, model=a.model, json_schema=SC.SCHEMA))
        rep = obj if isinstance(obj, dict) and "atoms" in obj and "complete" in obj else None
        cache[key] = rep
        cache_fh.write(json.dumps({"key": key, "rep": rep}) + "\n")
        cache_fh.flush()
    if rep is None:
        return {"base": base, "flagged": True, "why": "bad reply", "atoms": len(parts)}
    sup = {x["id"]: x.get("supported", True) for x in rep["atoms"] if isinstance(x, dict) and "id" in x}
    unsupported = [parts[i]["path"] for i in range(len(parts)) if sup.get(i) is False]
    complete = bool(rep["complete"])
    return {"base": base, "flagged": bool(unsupported) or not complete, "unsupported": unsupported,
            "complete": complete, "atoms": len(parts)}


def cmd_support(a) -> int:
    run = runlog.start("program_abstention.support", a, inputs=[a.benchmark, a.first])
    reqs = _requests(a.benchmark)
    first = json.loads(a.first.read_text())
    cache_p = CACHE / f"support_check_specprogram_{a.model_tag}.jsonl"
    cache = {r["key"]: r["rep"] for r in load_jsonl(cache_p)} if cache_p.exists() else {}
    units, out = [], []
    for b, q in sorted(reqs.items()):
        try:
            irs = contract_irs(first.get(q["prompt"]), q["db"])
        except ValueError:
            irs = None
        if irs is None:
            out.append({"base": b, "flagged": True, "why": "no contract"})
            continue
        units.append((b, q["prompt"], q["db"], [IR.to_dict(i) for i in irs]))
    cache_p.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_p, "a") as fh, ThreadPoolExecutor(a.workers) as ex:
        out += list(ex.map(lambda u: program_flags(*u, a, cache, fh), units))
    out.sort(key=lambda r: r["base"])
    a.out.write_text("".join(json.dumps(r) + "\n" for r in out))
    print(json.dumps({"requests": len(out), "flagged": sum(r["flagged"] for r in out),
                      "incomplete": sum(r.get("complete") is False for r in out),
                      "unsupported_atom": sum(bool(r.get("unsupported")) for r in out),
                      "other": dict(Counter(r["why"] for r in out if "why" in r))}, indent=1))
    runlog.finish(run, outputs=[a.out, cache_p])
    return 0


# ------------------------------------------------------------------ report

def cmd_report(a) -> int:
    run = runlog.start("program_abstention.report", a)
    labels = {r["task_id"]: r["label"] for r in load_benchmark(a.benchmark)}
    pairs = [(r["base"], r["task_id"], labels[r["task_id"]], r.get("specdb"))
             for r in load_jsonl(a.rows) if r["task_id"] in labels]
    disagree = {r["base"] for r in load_jsonl(a.agree) if not r["agree"]}
    flagged = {r["base"] for r in load_jsonl(a.support) if r["flagged"]}
    rep = {"no_gate": point(pairs, set()), "consistency": point(pairs, disagree),
           "support": point(pairs, flagged), "both": point(pairs, disagree | flagged)}
    a.out.write_text(json.dumps(runlog.stamp(rep, run), indent=1) + "\n")
    print(json.dumps({g: {k: v[k] for k in ("coverage", "FN", "FP")} for g, v in rep.items()}, indent=1))
    runlog.finish(run, outputs=[a.out])
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=("second", "agree", "support", "report"))
    ap.add_argument("--benchmark", type=Path, required=True)
    ap.add_argument("--model-tag", default="qwen9b", help="names the recorded files of the extractor under test")
    ap.add_argument("--first", type=Path, help="agree / support: the end-to-end run's extraction cache (SQL format)")
    ap.add_argument("--second", choices=("clause", "sql"), default="clause", help="the second contract's format")
    ap.add_argument("--url", default="http://localhost:8003")
    ap.add_argument("--model", default="qwen3.5-9b")
    ap.add_argument("--chat-timeout", type=float, default=180.0)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--jobs", type=int, default=24)
    ap.add_argument("--require-cached", action="store_true")
    ap.add_argument("--rows", type=Path, help="report: the end-to-end rows")
    ap.add_argument("--agree", type=Path, help="report: the consistency test's rows")
    ap.add_argument("--support", type=Path, help="report: the alignment test's rows")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    if a.cmd in ("agree", "support") and a.first is None:
        ap.error(f"{a.cmd} needs --first")
    if a.cmd != "second" and a.out is None:
        ap.error(f"{a.cmd} needs --out")
    if a.cmd == "report" and None in (a.rows, a.agree, a.support):
        ap.error("report needs --rows, --agree and --support")
    return {"second": cmd_second, "agree": cmd_agree, "support": cmd_support, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
