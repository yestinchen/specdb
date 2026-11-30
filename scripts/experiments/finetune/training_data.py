"""Supervised fine-tuning data for the extractor, one contract format per file.

One example per training request: the same prompt eval sends (see `end_to_end.nl_to_ir`) -> the reference
contract, canonicalized and rendered in `--format`. Every target must parse back to the same contract, else
the build stops.

    python -m experiments.finetune.training_data --screened data/build/training_screened.jsonl \\
        --format sql --out data/finetune/sft_sql.jsonl
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from common import runlog
from specdb.contracts import ir as IR
from specdb.contracts import surface as S
from specdb.contracts.spec import ir_from_contract
from specdb.core.io import load_jsonl
from specdb.core.schema import schema_digest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--screened", type=Path, required=True, help="the screened requests of the training build")
    ap.add_argument("--format", choices=("json", "sql", "clause"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    run = runlog.start("finetune.training_data", a, inputs=[a.screened])
    system = S.system_prompt(a.format)
    digests: dict[str, str] = {}
    out, ops, skipped, failures = [], Counter(), Counter(), []
    for r in load_jsonl(a.screened):
        if not r["task_id"].endswith("__identity"):
            continue
        ir = ir_from_contract(r["contract"])
        if ir is None:
            skipped["no contract"] += 1
            continue
        target = IR.to_dict(S.contract(IR.to_dict(ir), db=r["db"]))
        if IR.to_dict(S.contract(json.loads(json.dumps(target)), db=r["db"])) != target:
            skipped["target does not round-trip"] += 1
            continue
        if a.format == "json":
            text = json.dumps(target, ensure_ascii=False)
        else:
            c = S.contract(json.loads(json.dumps(target)), db=r["db"])
            text = S.render(c, a.format)
            try:
                back = IR.to_dict(S.parse(text, a.format, db=r["db"]))
            except ValueError as e:
                back = f"{type(e).__name__}: {e}"
            if back != IR.to_dict(c):
                failures.append({"task_id": r["task_id"], "rendered": text, "parsed_back": back})
        if r["db"] not in digests:
            digests[r["db"]] = schema_digest(Path(r["db"]))
        out.append({"db": r["db"], "intent_key": r["task_id"].split("__")[0], "source": r.get("gen_source"),
                    "system": system,
                    "user": f"Schema and sample rows:\n{digests[r['db']]}\n\nRequest: {r['prompt']}\n\nIR:",
                    "target": text})
        ops[target.get("op")] += 1
    if failures:
        for f in failures[:5]:
            print(json.dumps(f, default=str)[:2000])
        raise SystemExit(f"{len(failures)} targets do not read back in the {a.format} format; nothing written")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in out))
    print(json.dumps({"examples": len(out), "ops": dict(ops), "skipped": dict(skipped),
                      "databases": len({x["db"] for x in out})}, indent=1))
    runlog.finish(run, outputs=[a.out], counts={"examples": len(out)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
