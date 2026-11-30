"""Chat-completion client for a vLLM server or the OpenAI API.

- Only transient failures (429, 5xx, connection errors, timeouts) are retried, with exponential backoff; any
  other error raises `LLMError` right away (endpoint, model, status, start of the body).
- An empty or badly formatted reply isn't an error: `chat` returns the text ("" if none).
- Env, read per call (explicit args win): LLM_URL, LLM_MODEL, OPENAI_API_KEY, LLM_REASONING_EFFORT.
- Each attempt appends a line (timestamp, tag, model, ok/error, time, tokens) to the usage log: LLM_USAGE_LOG,
  default <SPECDB_DATA or data>/logs/llm/usage.jsonl.
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import socket
import time
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

_REPO = Path(__file__).resolve().parents[2]
DEFAULT_URL = "http://localhost:8002"
DEFAULT_MODEL = "qwen3.5-9b"
# key a non-object JSON schema gets wrapped under for OpenAI
_WRAP_KEY = "ir"


class LLMError(RuntimeError):
    """A chat call that failed for good (out of retries, or a non-transient error)."""


def default_url() -> str:
    return os.environ.get("LLM_URL", DEFAULT_URL)


def default_model() -> str:
    return os.environ.get("LLM_MODEL", DEFAULT_MODEL)


def _is_openai(endpoint: str) -> bool:
    return "openai.com" in endpoint or "api.openai" in endpoint


def _reasoning_family(model: str) -> bool:
    """gpt-5.x / o-series: no `temperature` / `max_tokens`, and hidden reasoning tokens count against the
    completion budget, so the caller's budget is only a floor or the answer gets cut off."""
    return str(model).startswith(("gpt-5", "gpt-6", "o1", "o3", "o4"))


def _usage_path() -> Path:
    p = os.environ.get("LLM_USAGE_LOG")
    return Path(p) if p else Path(os.environ.get("SPECDB_DATA", _REPO / "data")) / "logs/llm/usage.jsonl"


def _log(rec: dict) -> None:
    p = _usage_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a") as fh:
        fh.write(json.dumps(rec) + "\n")


def _transient(e: Exception) -> bool:
    if isinstance(e, HTTPError):
        return e.code == 429 or e.code >= 500
    return isinstance(e, (URLError, TimeoutError, socket.timeout, ConnectionError))


def chat_body(system: str, user: str, *, temperature: float = 0.0, max_tokens: int = 1024,
              timeout: float = 180.0, url: str | None = None, model: str | None = None,
              retries: int = 5, json_schema: dict | None = None, extra: dict | None = None,
              tag: str = "") -> dict:
    """One chat completion -> the parsed response body. `extra` is merged into the payload (e.g. logprobs).
    Raises LLMError."""
    endpoint = url or default_url()
    openai = _is_openai(endpoint)
    payload = {"model": model or default_model(), "temperature": temperature,
               "max_tokens": max_tokens,
               "messages": [{"role": "system", "content": system},
                            {"role": "user", "content": user}]}
    headers = {"Content-Type": "application/json"}
    if json_schema is not None:
        # constrained decoding via response_format (vLLM and OpenAI take the same shape); vLLM 0.24
        # silently ignores the old top-level `guided_json`
        schema = json_schema
        if openai and schema.get("type") != "object":
            # OpenAI rejects a top-level anyOf/oneOf (the IR union): wrap it, `chat` unwraps
            schema = {"type": "object", "properties": {_WRAP_KEY: schema},
                      "required": [_WRAP_KEY], "additionalProperties": False}
            payload["_wrapped"] = True
        payload["response_format"] = {"type": "json_schema",
                                      "json_schema": {"name": "ir", "schema": schema}}
    wrapped = payload.pop("_wrapped", False)
    if openai:
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            raise LLMError(f"{endpoint}: OPENAI_API_KEY is not set")
        headers["Authorization"] = f"Bearer {key}"
        if _reasoning_family(payload["model"]):
            payload.pop("temperature")
            payload["max_completion_tokens"] = max(4 * max_tokens, 2048)
            del payload["max_tokens"]
            if os.environ.get("LLM_REASONING_EFFORT"):
                payload["reasoning_effort"] = os.environ["LLM_REASONING_EFFORT"]
    else:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    payload.update(extra or {})
    data = json.dumps(payload).encode()
    rec = {"ts": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"), "tag": tag,
           "model": payload["model"], "endpoint": endpoint}
    err = None
    for attempt in range(max(1, retries)):
        t0 = time.time()
        try:
            body = json.loads(urlopen(Request(f"{endpoint}/v1/chat/completions", data=data,
                                              headers=headers), timeout=timeout).read())
        except Exception as e:  # noqa: BLE001 -- classified just below, re-raised as LLMError
            detail = e.read()[:300].decode("utf-8", "replace") if isinstance(e, HTTPError) else ""
            err = f"{type(e).__name__}: {e} {detail}".strip()
            _log({**rec, "ok": False, "attempt": attempt, "error": err[:300],
                  "elapsed_s": round(time.time() - t0, 3)})
            if not _transient(e):
                raise LLMError(f"{endpoint} {payload['model']}: {err}") from e
            time.sleep(min(60.0, 2.0 * 2 ** attempt))
            continue
        usage = body.get("usage") or {}
        _log({**rec, "ok": True, "attempt": attempt, "elapsed_s": round(time.time() - t0, 3),
              "finish_reason": body["choices"][0].get("finish_reason"),
              "prompt_tokens": usage.get("prompt_tokens", 0),
              "completion_tokens": usage.get("completion_tokens", 0),
              "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0),
              "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)})
        body["_wrapped"] = wrapped
        return body
    raise LLMError(f"{endpoint} {payload['model']}: failed after {retries} attempts: {err}")


def chat(system: str, user: str, **kw) -> str:
    """The reply text ("" when the model produced none). Raises LLMError."""
    body = chat_body(system, user, **kw)
    content = body["choices"][0]["message"].get("content") or ""
    if body["_wrapped"] and content:      # undo the OpenAI object wrapper
        try:
            content = json.dumps(json.loads(content)[_WRAP_KEY])
        except (json.JSONDecodeError, KeyError, TypeError):
            pass      # bad format: the caller's parser records it
    return content


def extract_json(text: str) -> Any:
    """JSON object/array from a model reply, or None if there isn't one (the caller records that)."""
    s = (text or "").strip()
    if s.startswith("```"):
        s = s.split("```", 2)[1]
        if s.startswith("json"):
            s = s[4:]
        s = s.strip("` \n")
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        pass
    for opener, closer in (("[", "]"), ("{", "}")):
        i, j = s.find(opener), s.rfind(closer)
        if i != -1 and j != -1 and j > i:
            try:
                return json.loads(s[i:j + 1])
            except json.JSONDecodeError:
                continue
    return None
