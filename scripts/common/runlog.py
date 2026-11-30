"""Run records for scripts that write results.

    run = runlog.start("end_to_end", args, inputs=[benchmark])
    ...
    runlog.finish(run, outputs=[report], counts={"pairs": n})

`start` sets up logging (stderr + `data/logs/<stage>/<run_id>.log`) and records argv, args, git commit,
host, start time and input sha256s (size+mtime for files over 256 MB). `finish` adds end time, outputs and
counts and writes `<output>.run.json` next to each output. `stamp` puts the record in a report.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import logging
import os
import socket
import subprocess
import sys
import uuid
from pathlib import Path

from common.paths import LOGS, ROOT

_HASH_LIMIT = 256 << 20

log = logging.getLogger("specdb")


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def _git() -> dict | None:
    def git(*a):
        return subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True)
    head = git("rev-parse", "HEAD")
    if head.returncode != 0:        # not a git checkout
        return None
    return {"commit": head.stdout.strip(), "dirty": bool(git("status", "--porcelain", "-uno").stdout.strip())}


def file_id(path: Path | str) -> dict:
    p = Path(path)
    st = p.stat()
    out = {"path": str(p), "bytes": st.st_size}
    if st.st_size <= _HASH_LIMIT:
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        out["sha256"] = h.hexdigest()
    else:
        out["mtime"] = int(st.st_mtime)
    return out


def _args_dict(args) -> dict:
    d = vars(args) if hasattr(args, "__dict__") else dict(args or {})
    return {k: (str(v) if isinstance(v, Path) else v) for k, v in d.items()}


def start(stage: str, args=None, inputs=(), config=None) -> dict:
    """Set up logging and return the run record."""
    run_id = f"{_dt.datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"
    log_dir = LOGS / stage
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{run_id}.log"
    logging.basicConfig(level=logging.INFO, force=True,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=[logging.StreamHandler(sys.stderr), logging.FileHandler(log_path)])

    def hook(t, e, tb):
        log.critical("uncaught exception", exc_info=(t, e, tb))
        sys.__excepthook__(t, e, tb)
    sys.excepthook = hook
    run = {"run_id": run_id, "stage": stage, "argv": sys.argv, "args": _args_dict(args),
           "config": config, "git": _git(), "host": socket.gethostname(), "pid": os.getpid(),
           "started": _now(), "inputs": [file_id(p) for p in inputs], "log": str(log_path)}
    log.info("run %s %s args=%s", run_id, stage, json.dumps(run["args"], default=str))
    return run


def finish(run: dict, outputs=(), counts: dict | None = None) -> dict:
    run.update(finished=_now(), outputs=[str(p) for p in outputs], counts=counts or {})
    text = json.dumps(run, indent=1, default=str)
    for p in outputs:
        Path(f"{p}.run.json").write_text(text)
    Path(run["log"]).with_suffix(".run.json").write_text(text)
    log.info("run %s finished: %s", run["run_id"], json.dumps(run["counts"], default=str))
    return run


def stamp(report: dict, run: dict) -> dict:
    """Report with the run record under `run`."""
    return {**report, "run": {k: run[k] for k in ("run_id", "stage", "args", "config", "git",
                                                   "started", "inputs") if k in run}}
