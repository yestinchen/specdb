"""Contract formats: the text an extractor writes the contract in.

Each format = system prompt + renderer (IR -> text, also the fine-tuning target) + reader
(text -> dict). After the reader it's all shared: `contract` builds the IR and puts it in canonical form.

  render(ir, surface)     IR -> text
  parse(text, surface)    text -> canonical IR (ValueError)
  parse_reply(...)        parse, as (ir, status)
  contract(obj, db)       dict -> canonical IR
  system_prompt(surface)

Formats: `json`; `sql` (exactly `IR.render_sql`'s grammar, own recursive-descent parser); `clause`
(one line per part: ACTION, TARGET, ROWS, SET, ROW). Reader options: `insert_grammar`, `unknown`
(CLAUSE_UNKNOWN_MODES), `fitted` (clause idioms extractors actually write).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Callable

from specdb.contracts import ir as IR
from specdb.contracts.canonical import canonical


SURFACES = ("json", "sql", "clause")


class AbstainUnknown(ValueError):
    """The extractor wrote UNKNOWN in a slot.

    In the clause format UNKNOWN is a normal slot value, so the model can say it doesn't know instead
    of guessing. It ends up as an abstain (blocked)."""


# --------------------------------------------------------------- system prompts

# JSON format prompt. Fine-tuning data and eval use the same string.
_RECOVER_SYSTEM = (
    "You convert a natural-language data-maintenance request into a structured "
    "IR, using ONLY the request and the schema. Output ONLY a JSON object with "
    "the same grammar as authoring (op update, delete, or insert; assignments "
    "with literal/column/arith/scalar_subquery values; where_dnf of AND-groups; "
    "optional IN subquery; conditions may use =,!=,<,<=,>,>=,in,between,like,is null. "
    "A scalar subquery value is {kind:scalar_subquery,sub_table,sub_column,"
    "aggregate:min|max|sum|avg|count|null,sub_where:[conditions]}). "
    "Example:\n"
    '{"op":"update","table":"T","assignments":[{"column":"c","value":v}],'
    '"where_dnf":[[{"column":"c","op":">","value":10}]]}'
)

# appended with `insert_grammar`: the JSON prompt names `insert` but never says what its payload looks like
_INSERT_GRAMMAR_DOC = (
    " An insert is {\"op\":\"insert\",\"table\":T,\"rows\":[{...}]}: `rows` is a "
    "list of 1 to 3 row objects, each mapping a column name to a literal value "
    "(string, number, or null). An insert has no assignments, no where_dnf and "
    "no subquery. Example:\n"
    '{"op":"insert","table":"T","rows":[{"c1":1,"c2":"x"}]}'
)

_RECOVER_SYSTEM_INSERT_GRAMMAR = _RECOVER_SYSTEM + _INSERT_GRAMMAR_DOC

# Same grammar as the JSON prompt, just in SQL. On purpose nothing extra: no new ops, no hint about which
# columns to fill (`ground_columns` handles that).
SQL_SYSTEM = (
    "You convert a natural-language data-maintenance request into ONE SQL "
    "data-maintenance statement, using ONLY the request and the schema. Output "
    "ONLY the statement: no explanation, no code fence, no semicolon. Use this "
    "restricted grammar, with every table and column name double-quoted:\n"
    'UPDATE "T" SET "c" = <value>[, ...] [WHERE <pred>]\n'
    'DELETE FROM "T" [WHERE <pred>]\n'
    'INSERT INTO "T" ("c1", "c2") VALUES (v1, v2)   -- 1 to 3 value tuples\n'
    "A <value> is a literal (number, 'text' or NULL), another column of the "
    'same row ("c2"), an arithmetic expression ("c2" + 10, also - * /), or a '
    'scalar subquery (SELECT MIN("c") FROM "t2" WHERE ...) whose aggregate is '
    "MIN, MAX, SUM, AVG, COUNT or absent. A <pred> is an AND-chain of atoms, "
    'or two such chains as ("a" = 1) OR ("b" = 2), optionally AND-ed with one '
    'membership scope "c" IN (SELECT "sc" FROM "t2" WHERE ...) (or NOT IN). An '
    'atom is "c" = v (also != < <= > >=), "c" IN (v1, v2) with 2 to 4 '
    'literals, "c" BETWEEN lo AND hi, "c" LIKE \'pre%\' (only pre%, %suf or '
    '%infix%), "c" IS NULL or "c" IS NOT NULL. Example:\n'
    'UPDATE "T" SET "c" = 5 WHERE "c" > 10'
)


# Clause format: SQL's tokens without SQL's grammar. A flat list of claims, each checkable on its own; no
# significant whitespace; UNKNOWN is an ordinary slot value, so abstaining is easy.
CLAUSE_SYSTEM = (
    "You convert a natural-language data-maintenance request into a CONTRACT: "
    "a flat list of claims about the change, one claim per line, using ONLY "
    "the request and the schema. Output ONLY the lines, no explanation and no "
    "code fence. Line order does not matter. The claims are:\n"
    "ACTION update | delete | insert\n"
    "TARGET <table>\n"
    "ROWS all                     -- every row of the table\n"
    "ROWS <col> <op> <value> [AND <col> <op> <value> ...]\n"
    "                             -- which rows are affected; write one ROWS "
    "line per alternative, and a row matching ANY ROWS line is affected\n"
    "SET <col> = <value>          -- one per changed column (update only)\n"
    "ROW <col> = <value>, <col> = <value>, ...   -- one per inserted row "
    "(insert only). List ONLY the columns the request states, exactly as a "
    "SQL INSERT names only the columns it supplies; do not enumerate the rest "
    "of the table and do not pad it with UNKNOWN.\n"
    "A <value> is a number, 'text', NULL, another column of the same row "
    "(written bare, as col2), an arithmetic expression (col2 + 10, also "
    "- * /), a scalar subquery, or "
    "UNKNOWN. An aggregate may appear ONLY inside a scalar subquery, written "
    "exactly as (SELECT AVG(col) FROM t2 WHERE ...) with MIN, MAX, SUM, AVG or "
    "COUNT -- never as a bare AVG(col). "
    "Write UNKNOWN whenever the request does not determine that "
    "value or condition -- it is a normal answer, and a precise UNKNOWN is "
    "worth more than a plausible guess. An <op> is =, !=, <, <=, >, >=, "
    "IN (v1, v2), BETWEEN lo AND hi, LIKE 'pre%' (only pre%, %suf or "
    "%infix%), IS NULL, IS NOT NULL, or IN (SELECT col FROM t2 WHERE ...) "
    "(also NOT IN). Examples:\n"
    "ACTION update\nTARGET patient_addresses\nROWS all\n"
    "SET country_of_procurement = 'Canada'\n"
    "---\n"
    "ACTION update\nTARGET products\nROWS category = 'tools'\n"
    "SET price = (SELECT AVG(price) FROM products WHERE category = 'tools')\n"
    "---\n"
    "ACTION delete\nTARGET patient_addresses\nROWS country = 'USA'\n"
    "ROWS country = 'Mexico'\n"
    "---\n"
    "ACTION insert\nTARGET orders\nROW order_id = 7, status = 'open'"
)

# Extractors writing an INSERT often list every column and mark the unstated ones UNKNOWN, which strict
# mode rejects. Parsers take the mode as `unknown`:
#   "strict"     any UNKNOWN abstains (default, and what's reported)
#   "drop-cell"  UNKNOWN in a ROW cell drops just that cell. UNKNOWN in ACTION/TARGET/ROWS/SET still
#                abstains (nothing to fall back on), and so does a row with only UNKNOWN cells.
CLAUSE_UNKNOWN_MODES = ("strict", "drop-cell")


def json_decoding_schema() -> dict[str, Any]:
    """`IR.ir_json_schema()` widened to what extractors actually emit: an optional integer
    `ir_version`, and `where` (one AND group) on UPDATE / DELETE. Neither changes a parse. Without them a
    constrained decoder swaps in some other key for the one it was trained on."""
    base = IR.ir_json_schema()
    variants = [dict(v) for v in base["anyOf"]]
    for v in variants:
        props = dict(v["properties"])
        props["ir_version"] = {"type": "integer"}
        if props["op"]["const"] in ("update", "delete"):
            props["where"] = dict(v["properties"]["where_dnf"]["items"])
        v["properties"] = props
    return {"anyOf": variants}


def system_prompt(surface: str, insert_grammar: bool = False) -> str:
    """Extractor system prompt for `surface` (json: plus the INSERT paragraph if `insert_grammar`)."""
    return adapter(surface).system(insert_grammar)


# ------------------------------------------------------------------- rendering


def render(ir, surface: str) -> str:
    """Serialize an IR object in `surface`. This string is the fine-tuning target."""
    return adapter(surface).render(ir)


_NO_ALIAS = None


# --------------------------------------------------------------------- parsing


def _strip_fence(text: str) -> str:
    s = (text or "").strip()
    if s.startswith("```"):
        parts = s.split("```")
        if len(parts) >= 2:
            s = parts[1]
        for tag in ("sql", "yaml", "yml", "json"):
            if s.lower().startswith(tag):
                s = s[len(tag):]
                break
        s = s.strip("` \n")
    return s.strip()


def contract(obj: dict[str, Any], db: str | None = None):
    """Contract dict (reader output or a stored one) -> canonical IR. `db` turns on the schema
    rules. ValueError if malformed."""
    return canonical(IR.from_dict(obj), db=db)


def canonical_sql(sql: str, db: str | None = None) -> str | None:
    """Canonical contract SQL for a statement, or None outside the grammar. Same string = same effect.

    Strict read, since it may be a candidate: no code fence or leading prose, unlike `parse`."""
    try:
        return IR.render_sql(contract(_sql_to_dict(sql, True, True, db, exact=True), db))
    except (ValueError, KeyError, TypeError, IndexError, RecursionError):   # out of grammar
        return None


def parse(text: str, surface: str, db: str | None = None,
          unknown: str = "strict", fitted: bool = True, allow_lookup: bool = False):
    """Text -> canonical IR; ValueError if it doesn't parse. `db` turns on the schema rules;
    `unknown`, `fitted` and `allow_lookup` go to the readers."""
    obj = adapter(surface).read(text, ReadSettings(db, unknown, fitted, allow_lookup))
    if not isinstance(obj, dict):
        raise ValueError(f"no {surface} contract in reply")
    return contract(obj, db)


def parse_reply(reply: str, surface: str, db: str | None = None,
                unknown: str = "strict", fitted: bool = True,
                allow_lookup: bool = False) -> tuple[Any, str]:
    """`parse` as (ir, status). A reader failure gives the format's own status (`bad_json`,
    `bad_sql`, ...); text that reads but isn't a legal contract gives `bad_ir:<type>`. Same statuses on
    every format, so runs compare."""
    a = adapter(surface)
    try:
        obj = a.read(reply, ReadSettings(db, unknown, fitted, allow_lookup))
    except AbstainUnknown:
        # UNKNOWN is an answer, not a bad reply; separate status so "unreadable" and "model didn't know"
        # can be told apart. Both fail closed.
        return None, "abstain_unknown"
    except (ValueError, KeyError, TypeError):   # readers see raw model output
        return None, a.bad_status
    if not isinstance(obj, dict):
        return None, a.bad_status
    try:
        return contract(obj, db), "ok"
    except ValueError as e:   # malformed IR
        return None, f"bad_ir:{type(e.__cause__ or e).__name__}"


# --------------------------------------------------------- SQL surface parsing

# Recursive descent for exactly what `IR.render_sql` emits, plus some slack for model output (lowercase
# keywords, trailing `;`, backtick/bracket/bare identifiers, prose before the statement). Anything else
# -> ValueError -> blocked.

_KEYWORDS = {
    "UPDATE", "SET", "DELETE", "FROM", "INSERT", "INTO", "VALUES", "WHERE",
    "AND", "OR", "NOT", "IN", "IS", "NULL", "BETWEEN", "LIKE", "SELECT",
}
_AGGREGATES = {"MIN", "MAX", "SUM", "AVG", "COUNT"}
_CMP_OPS = {"=", "!=", "<>", "<", "<=", ">", ">="}
_ARITH = {"+", "-", "*", "/"}


class _Tok:
    __slots__ = ("kind", "text")

    def __init__(self, kind: str, text: Any):
        self.kind = kind      # id | str | num | word | op | punct
        self.text = text

    def __repr__(self) -> str:  # pragma: no cover -- debugging aid
        return f"{self.kind}:{self.text!r}"


def _tokenize(s: str) -> list[_Tok]:
    out: list[_Tok] = []
    i, n = 0, len(s)
    while i < n:
        ch = s[i]
        if ch in " \t\r\n":
            i += 1
            continue
        if ch == '"' or ch == "`" or ch == "[":
            close = {'"': '"', "`": "`", "[": "]"}[ch]
            i += 1
            buf = []
            while i < n:
                if s[i] == close:
                    if close != "]" and i + 1 < n and s[i + 1] == close:
                        buf.append(close)
                        i += 2
                        continue
                    i += 1
                    break
                buf.append(s[i])
                i += 1
            else:
                raise ValueError("unterminated quoted identifier")
            out.append(_Tok("id", "".join(buf)))
            continue
        if ch == "'":
            i += 1
            buf = []
            closed = False
            while i < n:
                if s[i] == "'":
                    if i + 1 < n and s[i + 1] == "'":
                        buf.append("'")
                        i += 2
                        continue
                    i += 1
                    closed = True
                    break
                buf.append(s[i])
                i += 1
            if not closed:
                raise ValueError("unterminated string literal")
            out.append(_Tok("str", "".join(buf)))
            continue
        if ch.isdigit() or (ch == "." and i + 1 < n and s[i + 1].isdigit()):
            j = i
            seen_e = False
            while j < n:
                c = s[j]
                if c.isdigit() or c == ".":
                    j += 1
                elif c in "eE" and not seen_e and j + 1 < n and (
                        s[j + 1].isdigit() or (s[j + 1] in "+-" and j + 2 < n
                                               and s[j + 2].isdigit())):
                    seen_e = True
                    j += 2 if s[j + 1].isdigit() else 3
                else:
                    break
            raw = s[i:j]
            try:
                val: Any = int(raw)
            except ValueError:
                try:
                    val = float(raw)
                except ValueError as e:
                    raise ValueError(f"bad number {raw!r}") from e
            out.append(_Tok("num", val))
            i = j
            continue
        if ch.isalpha() or ch == "_":
            j = i
            while j < n and (s[j].isalnum() or s[j] == "_" or s[j] == "$"):
                j += 1
            out.append(_Tok("word", s[i:j]))
            i = j
            continue
        two = s[i:i + 2]
        if two in ("<=", ">=", "!=", "<>"):
            out.append(_Tok("op", two))
            i += 2
            continue
        if ch in "=<>":
            out.append(_Tok("op", ch))
            i += 1
            continue
        if ch in "(),;+-*/":
            out.append(_Tok("punct", ch))
            i += 1
            continue
        raise ValueError(f"unexpected character {ch!r}")
    return out


def _is_word(t: _Tok, word: str) -> bool:
    return t.kind == "word" and t.text.upper() == word


def _ident(toks: list[_Tok], i: int) -> tuple[str, int]:
    t = toks[i]
    if t.kind == "id":
        return t.text, i + 1
    if t.kind == "word" and t.text.upper() not in _KEYWORDS:
        return t.text, i + 1
    raise ValueError(f"expected an identifier, got {t!r}")


def _expect_word(toks: list[_Tok], i: int, word: str) -> int:
    if i >= len(toks) or not _is_word(toks[i], word):
        raise ValueError(f"expected {word}")
    return i + 1


def _expect_punct(toks: list[_Tok], i: int, p: str) -> int:
    if i >= len(toks) or toks[i].kind != "punct" or toks[i].text != p:
        raise ValueError(f"expected {p!r}")
    return i + 1


def _at_punct(toks: list[_Tok], i: int, p: str) -> bool:
    return i < len(toks) and toks[i].kind == "punct" and toks[i].text == p


def _literal(toks: list[_Tok], i: int) -> tuple[Any, int]:
    """One literal: NULL, a (possibly signed) number, or a quoted string."""
    if i >= len(toks):
        raise ValueError("expected a literal")
    t = toks[i]
    if _is_word(t, "NULL"):
        return None, i + 1
    if t.kind == "punct" and t.text in ("-", "+") and i + 1 < len(toks) \
            and toks[i + 1].kind == "num":
        v = toks[i + 1].text
        return (-v if t.text == "-" else v), i + 2
    if t.kind == "num":
        return t.text, i + 1
    if t.kind == "str":
        return t.text, i + 1
    raise ValueError(f"expected a literal, got {t!r}")


def _matching(toks: list[_Tok], i: int) -> int:
    """Index just past the ')' matching the '(' at position i."""
    depth = 0
    j = i
    while j < len(toks):
        if toks[j].kind == "punct" and toks[j].text == "(":
            depth += 1
        elif toks[j].kind == "punct" and toks[j].text == ")":
            depth -= 1
            if depth == 0:
                return j + 1
        j += 1
    raise ValueError("unbalanced parentheses")


def _split_top(toks: list[_Tok], word: str) -> list[list[_Tok]]:
    """Split tokens on a depth-0 keyword. BETWEEN's AND isn't a separator."""
    parts: list[list[_Tok]] = []
    cur: list[_Tok] = []
    depth = 0
    pending_between = 0
    for t in toks:
        if t.kind == "punct" and t.text == "(":
            depth += 1
        elif t.kind == "punct" and t.text == ")":
            depth -= 1
        if depth == 0 and t.kind == "word":
            up = t.text.upper()
            if up == "BETWEEN":
                pending_between += 1
            elif up == word:
                if word == "AND" and pending_between:
                    pending_between -= 1
                else:
                    parts.append(cur)
                    cur = []
                    continue
        cur.append(t)
    parts.append(cur)
    return [p for p in parts if p]


def _paren_wrapped(toks: list[_Tok]) -> bool:
    return (len(toks) >= 2 and toks[0].kind == "punct" and toks[0].text == "("
            and _matching(toks, 0) == len(toks))


def _strip_parens(toks: list[_Tok]) -> list[_Tok]:
    while _paren_wrapped(toks):
        toks = toks[1:-1]
    return toks


def _scalar_subquery(toks: list[_Tok]) -> dict[str, Any]:
    """`(SELECT [AGG(]"c"[)] FROM "t" [WHERE conds])` -> the IR value dict."""
    inner = _strip_parens(toks)
    i = _expect_word(inner, 0, "SELECT")
    aggregate = None
    if inner[i].kind == "word" and inner[i].text.upper() in _AGGREGATES \
            and _at_punct(inner, i + 1, "("):
        aggregate = inner[i].text.lower()
        i = _expect_punct(inner, i + 1, "(")
        col, i = _ident(inner, i)
        i = _expect_punct(inner, i, ")")
    else:
        col, i = _ident(inner, i)
    i = _expect_word(inner, i, "FROM")
    table, i = _ident(inner, i)
    sub_where: list[dict[str, Any]] = []
    if i < len(inner):
        i = _expect_word(inner, i, "WHERE")
        for part in _split_top(inner[i:], "AND"):
            kind, obj = _atom(part)
            if kind != "cond":
                raise ValueError("subquery predicate must be conjunctive atoms")
            sub_where.append(obj)
        i = len(inner)
    if i != len(inner):
        raise ValueError("trailing tokens in scalar subquery")
    return {"kind": "scalar_subquery", "sub_table": table, "sub_column": col,
            "aggregate": aggregate, "sub_where": sub_where}


def _atom(toks: list[_Tok]) -> tuple[str, dict[str, Any]]:
    """One predicate atom -> ("cond", cond_dict) or ("subq", subquery_dict)."""
    toks = _strip_parens(toks)
    col, i = _ident(toks, 0)
    if i >= len(toks):
        raise ValueError("bare column is not a predicate")
    t = toks[i]

    if _is_word(t, "IS"):
        i += 1
        negated = i < len(toks) and _is_word(toks[i], "NOT")
        if negated:
            i += 1
        i = _expect_word(toks, i, "NULL")
        if i != len(toks):
            raise ValueError("trailing tokens after IS NULL")
        return "cond", {"column": col, "op": "is not null" if negated else "is null"}

    negated = False
    if _is_word(t, "NOT"):
        negated = True
        i += 1
        t = toks[i] if i < len(toks) else _Tok("word", "")
    if _is_word(t, "IN"):
        i += 1
        if not _at_punct(toks, i, "("):
            raise ValueError("IN without a parenthesized list")
        end = _matching(toks, i)
        if end != len(toks):
            raise ValueError("trailing tokens after IN (...)")
        inner = toks[i + 1:end - 1]
        if inner and _is_word(inner[0], "SELECT"):
            j = _expect_word(inner, 0, "SELECT")
            sub_col, j = _ident(inner, j)
            j = _expect_word(inner, j, "FROM")
            sub_table, j = _ident(inner, j)
            sub_where: list[dict[str, Any]] = []
            if j < len(inner):
                j = _expect_word(inner, j, "WHERE")
                for part in _split_top(inner[j:], "AND"):
                    kind, obj = _atom(part)
                    if kind != "cond":
                        raise ValueError("subquery predicate must be conjunctive")
                    sub_where.append(obj)
            return "subq", {"column": col, "sub_table": sub_table,
                            "sub_column": sub_col, "sub_where": sub_where,
                            "negated": negated}
        if negated:
            raise ValueError("NOT IN over a literal list is not in the grammar")
        values: list[Any] = []
        for part in _split_top_commas(inner):
            v, k = _literal(part, 0)
            if k != len(part):
                raise ValueError("bad IN list member")
            values.append(v)
        return "cond", {"column": col, "op": "in", "value": values}
    if negated:
        raise ValueError("NOT is only allowed before IN (SELECT ...)")

    if _is_word(t, "BETWEEN"):
        i += 1
        lo, i = _literal(toks, i)
        i = _expect_word(toks, i, "AND")
        hi, i = _literal(toks, i)
        if i != len(toks):
            raise ValueError("trailing tokens after BETWEEN")
        return "cond", {"column": col, "op": "between", "value": [lo, hi]}

    if _is_word(t, "LIKE"):
        i += 1
        pat, i = _literal(toks, i)
        if i != len(toks):
            raise ValueError("trailing tokens after LIKE")
        return "cond", {"column": col, "op": "like", "value": pat}

    if t.kind == "op" and t.text in _CMP_OPS:
        op = "!=" if t.text == "<>" else t.text
        i += 1
        if _at_punct(toks, i, "("):
            end = _matching(toks, i)
            if end != len(toks):
                raise ValueError("trailing tokens after a scalar subquery")
            return "cond", {"column": col, "op": op,
                            "value": _scalar_subquery(toks[i:end])}
        val, i = _literal(toks, i)
        if i != len(toks):
            raise ValueError("trailing tokens after a comparison")
        return "cond", {"column": col, "op": op, "value": val}

    raise ValueError(f"unsupported predicate atom near {t!r}")


def _split_top_commas(toks: list[_Tok]) -> list[list[_Tok]]:
    parts: list[list[_Tok]] = []
    cur: list[_Tok] = []
    depth = 0
    for t in toks:
        if t.kind == "punct" and t.text == "(":
            depth += 1
        elif t.kind == "punct" and t.text == ")":
            depth -= 1
        elif t.kind == "punct" and t.text == "," and depth == 0:
            parts.append(cur)
            cur = []
            continue
        cur.append(t)
    parts.append(cur)
    return [p for p in parts if p]


def _group(toks: list[_Tok]) -> list[dict[str, Any]]:
    conds = []
    for part in _split_top(toks, "AND"):
        kind, obj = _atom(part)
        if kind != "cond":
            raise ValueError("a membership scope cannot sit inside an OR-group")
        conds.append(obj)
    return conds


def _selector(toks: list[_Tok]) -> tuple[list[list[dict]], dict | None]:
    """WHERE -> (where_dnf, subquery).

    Tries the simple reader first (an AND chain, or two joined by OR, plus one scope). If that fails,
    the DNF reader: any nesting, at most MAX_OR_GROUPS, plus `NOT IN (...)` and `IS [NOT] v`. If both
    fail, the first error is raised."""
    try:
        return _selector_v2(toks)
    except ValueError as first:
        try:
            return _selector_dnf(toks)
        except ValueError:
            raise first from None


def _selector_v2(toks: list[_Tok]) -> tuple[list[list[dict]], dict | None]:
    """The SQL-surface selector (two OR-groups at most)."""
    or_parts = _split_top(toks, "OR")
    if len(or_parts) > 1:
        return [_group(_strip_parens(p)) for p in or_parts], None

    groups: list[list[dict]] | None = None
    subquery: dict | None = None
    flat: list[dict] = []
    for part in _split_top(toks, "AND"):
        if _paren_wrapped(part):
            inner = _strip_parens(part)
            inner_or = _split_top(inner, "OR")
            if len(inner_or) > 1:
                if groups is not None:
                    raise ValueError("more than one OR block in a selector")
                groups = [_group(_strip_parens(p)) for p in inner_or]
                continue
            part = inner
        kind, obj = _atom(part)
        if kind == "subq":
            if subquery is not None:
                raise ValueError("more than one membership scope")
            subquery = obj
        else:
            flat.append(obj)
    if groups is None:
        groups = [flat] if flat else []
    elif flat:
        raise ValueError("cannot mix an OR block with bare conjuncts")
    return groups, subquery


# Nested AND/OR in the SQL format, read into DNF. Predicate tree: ("or", kids) | ("and", kids) |
# ("dnf", groups) | ("subq", scope). Why the desugarings are exact in SQLite:
#   - `c NOT IN (v1..vn)` = NOT(c = v1 OR ...) (list members have no affinity) = `c != v1 AND ...`
#     (De Morgan holds in 3-valued logic).
#   - for non-NULL v, `IS`/`IS NOT` act like `=`/`!=` except when c is NULL (`IS NOT` true, `!=` unknown).
#     So `c IS NOT v` = `(c IS NULL) OR (c != v)`, and `c IS v` = `c = v` in a positive AND/OR WHERE
#     (unknown and false select the same rows there).
# `IS TRUE` / `IS FALSE` and NULL-literal forms aren't desugared.

def _desugar_atom(toks: list[_Tok]) -> list[list[dict]] | None:
    """The DNF of a SQL-only atom form, or None when `toks` is not one."""
    toks = _strip_parens(toks)
    if len(toks) < 3:
        return None
    try:
        col, i = _ident(toks, 0)
    except ValueError:
        return None
    if _is_word(toks[i], "NOT") and i + 1 < len(toks) and _is_word(toks[i + 1], "IN"):
        j = i + 2
        if not _at_punct(toks, j, "("):
            return None
        end = _matching(toks, j)
        inner = toks[j + 1:end - 1]
        if end != len(toks) or not inner or _is_word(inner[0], "SELECT"):
            return None
        group = []
        for part in _split_top_commas(inner):
            v, k = _literal(part, 0)
            if k != len(part):
                raise ValueError("bad NOT IN list member")
            group.append({"column": col, "op": "!=", "value": v})
        return [group]
    if _is_word(toks[i], "IS"):
        negated = i + 1 < len(toks) and _is_word(toks[i + 1], "NOT")
        j = i + 2 if negated else i + 1
        if j >= len(toks) or _is_word(toks[j], "NULL"):
            return None                       # IS [NOT] NULL: ordinary atom
        if toks[j].kind not in ("str", "num") and not (
                toks[j].kind == "punct" and toks[j].text in ("-", "+")):
            return None                       # IS TRUE / IS <column> etc.
        v, k = _literal(toks, j)
        if k != len(toks):
            return None
        if negated:
            return [[{"column": col, "op": "is null"}],
                    [{"column": col, "op": "!=", "value": v}]]
        return [[{"column": col, "op": "=", "value": v}]]
    return None


def _pred_tree(toks: list[_Tok]) -> tuple[str, Any]:
    toks = _strip_parens(toks)
    if not toks:
        raise ValueError("empty predicate")
    ors = _split_top(toks, "OR")
    if len(ors) > 1:
        return "or", [_pred_tree(p) for p in ors]
    ands = _split_top(toks, "AND")
    if len(ands) > 1:
        return "and", [_pred_tree(p) for p in ands]
    groups = _desugar_atom(toks)
    if groups is not None:
        return "dnf", groups
    kind, obj = _atom(toks)
    return ("subq", obj) if kind == "subq" else ("dnf", [[obj]])


def _tree_dnf(node: tuple[str, Any]) -> list[list[dict]]:
    kind, val = node
    cap = IR.MAX_OR_GROUPS
    if kind == "dnf":
        return val
    if kind == "subq":
        raise ValueError("a membership scope can only be a top-level conjunct")
    if kind == "or":
        out: list[list[dict]] = []
        for kid in val:
            out += _tree_dnf(kid)
            if len(out) > cap:
                raise ValueError(f"DNF has more than {cap} OR-groups")
        return out
    out = [[]]
    for kid in val:                                   # "and": distribute
        d = _tree_dnf(kid)
        if len(out) * len(d) > cap:
            raise ValueError(f"DNF has more than {cap} OR-groups")
        out = [g + h for g in out for h in d]
    return out


def _selector_dnf(toks: list[_Tok]) -> tuple[list[list[dict]], dict | None]:
    """Any AND/OR nesting -> (where_dnf, subquery). A membership scope only as a top-level conjunct."""
    tree = _pred_tree(toks)
    if tree[0] == "subq":
        return [], tree[1]
    kids = tree[1] if tree[0] == "and" else [tree]
    scopes = [k for k in kids if k[0] == "subq"]
    if len(scopes) > 1:
        raise ValueError("more than one membership scope")
    rest = [k for k in kids if k[0] != "subq"]
    groups = _tree_dnf(("and", rest)) if rest else []
    return [g for g in groups if g], (scopes[0][1] if scopes else None)


def _value_expr(toks: list[_Tok], i: int, fitted: bool) -> tuple[dict[str, Any], int]:
    """One SET right-hand side -> the assignment payload (without `column`)."""
    if i < len(toks) and _at_punct(toks, i, "("):
        end = _matching(toks, i)
        inner = toks[i + 1:end - 1]
        if fitted and inner and not _is_word(inner[0], "SELECT"):
            # fitted idiom 2: `SET x = (col * 1.5)`, parse the inside
            payload, j = _value_expr(inner, 0, fitted)
            if j != len(inner):
                raise ValueError("trailing tokens in a parenthesized value")
            return payload, end
        return {"expr": _scalar_subquery(toks[i:end])}, end
    if i < len(toks) and (toks[i].kind == "id" or (
            toks[i].kind == "word" and toks[i].text.upper() not in _KEYWORDS
            and not _is_word(toks[i], "NULL"))):
        src, j = _ident(toks, i)
        if j < len(toks) and toks[j].kind == "punct" and toks[j].text in _ARITH:
            op = toks[j].text
            val, j = _literal(toks, j + 1)
            return {"expr": {"kind": "arith", "column": src, "op": op,
                             "value": val}}, j
        return {"expr": {"kind": "column", "column": src}}, j
    val, j = _literal(toks, i)
    return {"value": val}, j


def _has_scalar_subquery(d: dict[str, Any]) -> bool:
    """ir_version isn't in the SQL, but it follows from the content: 4 iff there's a scalar subquery."""
    if isinstance(d, dict):
        if d.get("kind") == "scalar_subquery":
            return True
        return any(_has_scalar_subquery(v) for v in d.values())
    if isinstance(d, list):
        return any(_has_scalar_subquery(v) for v in d)
    return False


def _lookup_value(value: Any) -> Any:
    """Use a keyed read only when every filter is a literal key."""
    if not isinstance(value, dict) or value.get("kind") != "scalar_subquery":
        return value
    keys = value.get("sub_where") or []
    if value.get("aggregate") or not keys or any(
            c.get("op") != "=" or not isinstance(c.get("value"), (str, int, float, bool, type(None)))
            for c in keys):
        return value
    return IR._lookup_to_dict(IR.Lookup(value["sub_table"], value["sub_column"],
                                       tuple((c["column"], c.get("value")) for c in keys)))


def sql_to_dict(text: str, fitted: bool = True, allow_lookup: bool = False,
                db: str | None = None) -> dict[str, Any]:
    """One statement of `IR.render_sql`'s grammar -> IR dict.

    Every rejection is a ValueError: model output runs off the end of the tokens in lots of places, and
    an IndexError would crash instead of blocking. `fitted`: allow redundant parens on SET values.
    `allow_lookup`: keyed reads. `db`: column order for positional VALUES (without it they're rejected)."""
    try:
        return _sql_to_dict(text, fitted, allow_lookup, db)
    except (IndexError, RecursionError) as e:
        raise ValueError(f"malformed SQL: {type(e).__name__}") from e
    except ValueError:
        # prose around the statement ("Here is the SQL: UPDATE ...") may not tokenize; retry from the
        # first statement keyword
        cut = _statement_offset(text)
        if cut <= 0:
            raise
        try:
            return _sql_to_dict(text[cut:], fitted, allow_lookup, db)
        except (IndexError, RecursionError) as e:
            raise ValueError(f"malformed SQL: {type(e).__name__}") from e


def _statement_offset(text: str) -> int:
    up = text.upper()
    offs = [o for o in (up.find(k) for k in ("UPDATE", "DELETE", "INSERT")) if o > 0]
    return min(offs) if offs else -1


def _sql_to_dict(text: str, fitted: bool, allow_lookup: bool = False,
                 db: str | None = None, exact: bool = False) -> dict[str, Any]:
    toks = _tokenize(text)
    while toks and toks[-1].kind == "punct" and toks[-1].text == ";":
        toks = toks[:-1]
    # start at the first statement keyword (skip leading prose); `exact`: must be the first token
    start = next((k for k, t in enumerate(toks)
                  if t.kind == "word" and t.text.upper() in
                  ("UPDATE", "DELETE", "INSERT")), None)
    if start is None or (exact and start != 0):
        raise ValueError("no UPDATE/DELETE/INSERT statement in the reply")
    toks = toks[start:]
    head = toks[0].text.upper()

    if head == "INSERT":
        i = _expect_word(toks, 1, "INTO")
        table, i = _ident(toks, i)
        cols: list[str] = []
        if _at_punct(toks, i, "("):
            i += 1
            while True:
                c, i = _ident(toks, i)
                cols.append(c)
                if _at_punct(toks, i, ","):
                    i += 1
                    continue
                i = _expect_punct(toks, i, ")")
                break
        else:
            from specdb.dialect.base import resolve
            d = resolve(None, db)
            cols = d.insert_columns(d.load_shape(db, table)) if db is not None else None
            if not cols:
                raise ValueError("positional INSERT requires a declared column order")
        if len({c.lower() for c in cols}) != len(cols):
            raise ValueError("duplicate INSERT columns")
        i = _expect_word(toks, i, "VALUES")
        rows: list[dict[str, Any]] = []
        while i < len(toks):
            i = _expect_punct(toks, i, "(")
            vals: list[Any] = []
            while True:
                if allow_lookup and _at_punct(toks, i, "("):
                    end = _matching(toks, i)
                    v = _lookup_value(_scalar_subquery(toks[i:end]))
                    if v.get("kind") != "lookup":
                        raise ValueError("INSERT subquery must be a keyed lookup")
                    i = end
                else:
                    v, i = _literal(toks, i)
                vals.append(v)
                if _at_punct(toks, i, ","):
                    i += 1
                    continue
                i = _expect_punct(toks, i, ")")
                break
            if len(vals) != len(cols):
                raise ValueError("INSERT tuple arity does not match the column list")
            rows.append(dict(zip(cols, vals)))
            if _at_punct(toks, i, ","):
                i += 1
                continue
            break
        if i != len(toks):
            raise ValueError("trailing tokens after INSERT")
        out: dict[str, Any] = {"op": "insert", "table": table, "rows": rows}
        out["ir_version"] = IR.IR_VERSION
        return out

    if head == "DELETE":
        i = _expect_word(toks, 1, "FROM")
        table, i = _ident(toks, i)
        out = {"op": "delete", "table": table}
        assignments = None
    else:
        table, i = _ident(toks, 1)
        i = _expect_word(toks, i, "SET")
        assignments = []
        while True:
            col, i = _ident(toks, i)
            i2 = i
            if i2 >= len(toks) or toks[i2].kind != "op" or toks[i2].text != "=":
                raise ValueError("expected = in a SET assignment")
            payload, i = _value_expr(toks, i2 + 1, fitted)
            assignments.append({"column": col, **payload})
            if _at_punct(toks, i, ","):
                i += 1
                continue
            break
        out = {"op": "update", "table": table}

    where_dnf: list[list[dict]] = []
    subquery: dict | None = None
    if i < len(toks):
        i = _expect_word(toks, i, "WHERE")
        where_dnf, subquery = _selector(toks[i:])
    out["where_dnf"] = where_dnf
    if len(where_dnf) == 1:
        out["where"] = where_dnf[0]
    if subquery is not None:
        out["subquery"] = subquery
    if assignments is not None:
        out["assignments"] = assignments
    if allow_lookup:
        for a in assignments or []:
            if "expr" in a:
                a["expr"] = _lookup_value(a["expr"])
        for group in where_dnf:
            for c in group:
                if c["op"] == "=":
                    c["value"] = _lookup_value(c.get("value"))
    out["ir_version"] = (IR.SCALAR_SUBQUERY_IR_VERSION
                         if _has_scalar_subquery(out) else IR.IR_VERSION)
    return out


# ------------------------------------------------------ clause surface

# One claim per line, any order, each line parses alone, no nesting except the IR's scalar subqueries.
# SQL tokens so the model knows them, but no program to compose, just claims.

_SIMPLE_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*$")
_CLAUSE_KEYWORDS = _KEYWORDS | {"ACTION", "TARGET", "ROWS", "ROW", "SET",
                                "ALL", "UNKNOWN"}


def _c_ident(name: str) -> str:
    """Bare if it's a plain identifier, double-quoted if bare would clash with the grammar."""
    if _SIMPLE_IDENT.match(name) and name.upper() not in _CLAUSE_KEYWORDS:
        return name
    return '"' + str(name).replace('"', '""') + '"'


def _c_scalar_sub(s: IR.ScalarSubquery) -> str:
    proj = _c_ident(s.sub_column)
    if s.aggregate:
        proj = f"{s.aggregate.upper()}({proj})"
    inner = f"SELECT {proj} FROM {_c_ident(s.sub_table)}"
    if s.sub_where:
        inner += " WHERE " + " AND ".join(_c_cond(c) for c in s.sub_where)
    return f"({inner})"


def _c_cond(c: IR.Cond) -> str:
    op = c.op.lower().strip()
    col = _c_ident(c.column)
    if op == "is null":
        return f"{col} IS NULL"
    if op == "is not null":
        return f"{col} IS NOT NULL"
    if op == "in":
        return f"{col} IN (" + ", ".join(
            IR._render_literal(v) for v in (c.value or [])) + ")"
    if op == "between":
        lo, hi = c.value
        return (f"{col} BETWEEN {IR._render_literal(lo)} AND "
                f"{IR._render_literal(hi)}")
    if op == "like":
        return f"{col} LIKE {IR._render_literal(c.value)}"
    rhs = (_c_scalar_sub(c.value) if isinstance(c.value, IR.ScalarSubquery)
           else IR._render_literal(c.value))
    return f"{col} {op} {rhs}"


def _c_subquery(s: IR.SubqueryCond) -> str:
    inner = f"SELECT {_c_ident(s.sub_column)} FROM {_c_ident(s.sub_table)}"
    if s.sub_where:
        inner += " WHERE " + " AND ".join(_c_cond(c) for c in s.sub_where)
    return f"{_c_ident(s.column)} {'NOT IN' if s.negated else 'IN'} ({inner})"


def _c_value(e: IR.ValueExpr) -> str:
    if e.kind == "scalar_subquery" and e.subquery is not None:
        return _c_scalar_sub(e.subquery)
    if e.kind == "column":
        return _c_ident(e.column)
    if e.kind == "arith":
        return f"{_c_ident(e.column)} {e.op} {IR._render_literal(e.value)}"
    return IR._render_literal(e.value)


def render_clause(ir) -> str:
    """IR -> clause text. The `subquery` scope is ANDed into every ROWS line, which keeps the
    format flat."""
    op = IR.op_of(ir)
    lines = [f"ACTION {op}", f"TARGET {_c_ident(ir.table)}"]
    if op == "insert":
        for row in ir.rows:
            lines.append("ROW " + ", ".join(
                f"{_c_ident(k)} = {IR._render_literal(v)}" for k, v in row.items()))
        return "\n".join(lines)

    sub = _c_subquery(ir.subquery) if ir.subquery is not None else None
    groups = [g for g in ir.where_dnf if g]
    if groups:
        for g in groups:
            frag = " AND ".join(_c_cond(c) for c in g)
            lines.append("ROWS " + (f"{frag} AND {sub}" if sub else frag))
    elif sub:
        lines.append("ROWS " + sub)
    else:
        lines.append("ROWS all")
    if op == "update":
        for a in ir.assignments:
            lines.append(f"SET {_c_ident(a.column)} = {_c_value(a.expr)}")
    return "\n".join(lines)


# `fitted` (default on) accepts a few idioms extractors write, each with only one possible reading. It only
# widens what parses, so nothing that parsed before changes meaning.
#   1. `SET a = 1, b = 2`: comma list, like SQL and like ROW lines
#   2. `SET x = (col * 1.5)`: redundant parens, parse the inside (in the shared value parser, so SQL too)
#   3. `SET Home Town = 'x'`: everything before `=` is the column (real columns have spaces)
# Not fitted, these stay blocked since the IR can't say them or they're ambiguous: >2 OR-groups or >1
# membership scope, multi-statement replies, subquery in a ROW cell, `||`, `t.c` names, ORDER BY/LIMIT,
# LIKE without wildcards.


def _clause_ident_before_eq(part: list[_Tok], fitted: bool) -> tuple[str, int]:
    """Column name of a `col = value` cell: everything before the first top-level `=`
    (multi-word bare names are fine). A quoted name keeps its exact text."""
    eq = next((k for k, t in enumerate(part)
               if t.kind == "op" and t.text == "="), None)
    if eq is None:
        raise ValueError("expected `col = value`")
    if eq == 1:
        return _ident(part, 0)[0], eq
    if not fitted or eq < 1:
        raise ValueError("expected `col = value`")
    words = part[:eq]
    if not all(t.kind in ("word", "id") for t in words):
        raise ValueError("column name must be identifier words")
    return " ".join(str(t.text) for t in words), eq


def _c_check_unknown(toks: list[_Tok]) -> None:
    """Bare UNKNOWN = abstain; quoted 'UNKNOWN' is just a string."""
    for t in toks:
        if t.kind == "word" and t.text.upper() == "UNKNOWN":
            raise AbstainUnknown("extractor declared UNKNOWN")


def clause_to_dict(text: str, unknown: str = "strict",
                   fitted: bool = True) -> dict[str, Any]:
    """Clause text -> IR dict. ValueError if off-grammar, AbstainUnknown on UNKNOWN.
    `unknown`: one of CLAUSE_UNKNOWN_MODES (default "strict"); `fitted`: the extra idioms."""
    if unknown not in CLAUSE_UNKNOWN_MODES:
        raise ValueError(f"unknown clause UNKNOWN mode: {unknown}")
    try:
        return _clause_to_dict(text, unknown, fitted)
    except (IndexError, RecursionError) as e:
        raise ValueError(f"malformed clause contract: {type(e).__name__}") from e


def _clause_to_dict(text: str, mode: str, fitted: bool) -> dict[str, Any]:
    action = table = None
    rows_lines: list[list[_Tok]] = []
    set_lines: list[list[_Tok]] = []
    row_lines: list[list[_Tok]] = []

    for raw in (text or "").splitlines():
        line = raw.strip()
        if not line or set(line) <= set("-=*# "):   # separator lines
            continue
        if line.startswith("--"):
            continue
        head, _, rest = line.partition(" ")
        key = head.strip().upper()
        rest = rest.strip()
        if key not in ("ACTION", "TARGET", "ROWS", "ROW", "SET"):
            if line.upper() == "UNKNOWN":
                raise AbstainUnknown("extractor declared UNKNOWN")
            continue                                 # ignore stray prose
        toks = _tokenize(rest)
        # drop-cell: ROW UNKNOWNs are handled per cell below; any other slot still abstains
        if not (key == "ROW" and mode == "drop-cell"):
            _c_check_unknown(toks)
        if key == "ACTION":
            action = rest.strip().lower()
        elif key == "TARGET":
            table, i = _ident(toks, 0)
            if i != len(toks):
                raise ValueError("TARGET takes one table name")
        elif key == "ROWS":
            rows_lines.append(toks)
        elif key == "SET":
            set_lines.append(toks)
        else:
            row_lines.append(toks)

    if action not in ("update", "delete", "insert"):
        raise ValueError(f"bad or missing ACTION: {action!r}")
    if not table:
        raise ValueError("missing TARGET")

    out: dict[str, Any] = {"op": action, "table": table}

    if action == "insert":
        rows: list[dict[str, Any]] = []
        for toks in row_lines:
            row: dict[str, Any] = {}
            cells = _split_top_commas(toks)
            for part in cells:
                col, i = _clause_ident_before_eq(part, fitted)
                if i >= len(part) or part[i].kind != "op" or part[i].text != "=":
                    raise ValueError("ROW takes `col = value` pairs")
                if mode == "drop-cell" and any(
                        t.kind == "word" and t.text.upper() == "UNKNOWN"
                        for t in part[i + 1:]):
                    continue          # unstated column, drop it
                val, i = _literal(part, i + 1)
                if i != len(part):
                    raise ValueError("ROW value must be a single literal")
                row[col] = val
            if not row:
                if mode == "drop-cell" and cells:
                    # every cell UNKNOWN: nothing stated, abstain
                    raise AbstainUnknown("ROW states no known cell")
                raise ValueError("empty ROW line")
            rows.append(row)
        if not rows:
            raise ValueError("insert with no ROW line")
        out["rows"] = rows
        out["ir_version"] = IR.IR_VERSION
        return out

    groups: list[list[dict]] = []
    subquery: dict | None = None
    for toks in rows_lines:
        if len(toks) == 1 and _is_word(toks[0], "ALL"):
            continue                                 # ROWS all -> no predicate
        group: list[dict] = []
        for part in _split_top(toks, "AND"):
            kind, obj = _atom(part)
            if kind == "subq":
                # renderer repeats the scope on every ROWS line; two different ones can't be in the IR
                if subquery is not None and subquery != obj:
                    raise ValueError("two different membership scopes")
                subquery = obj
            else:
                group.append(obj)
        if group:
            groups.append(group)

    if action == "update":
        assigns: list[dict] = []
        for toks in set_lines:
            # fitted idiom 1: comma-separated SET list
            parts = (_split_top_commas(toks) if fitted else [toks])
            for part in parts:
                col, i = _clause_ident_before_eq(part, fitted)
                if i >= len(part) or part[i].kind != "op" or part[i].text != "=":
                    raise ValueError("SET takes `col = value`")
                payload, i = _value_expr(part, i + 1, fitted)
                if i != len(part):
                    raise ValueError("trailing tokens in a SET line")
                assigns.append({"column": col, **payload})
        if not assigns:
            raise ValueError("update with no SET line")
        out["assignments"] = assigns

    out["where_dnf"] = groups
    if len(groups) == 1:
        out["where"] = groups[0]
    if subquery is not None:
        out["subquery"] = subquery
    _reject_null_predicates(out)
    out["ir_version"] = (IR.SCALAR_SUBQUERY_IR_VERSION
                         if _has_scalar_subquery(out) else IR.IR_VERSION)
    return out


def _reject_null_predicates(d: dict[str, Any]) -> None:
    """Reject NULL as a predicate operand (`c = NULL`, `c < NULL`, BETWEEN / LIKE / IN with NULL).

    It never matches in SQL, and the clause grammar only writes NULL scope as IS [NOT] NULL, so the
    contract is invalid (-> bad_clause). NULL is fine as a SET / ROW value. Checked in ROWS, the
    scope's WHERE, and every scalar subquery's WHERE."""
    def conds(cs):
        for c in cs or []:
            op = str(c.get("op", "")).lower()
            v = c.get("value")
            if op in ("=", "!=", "<", "<=", ">", ">=", "like") and v is None:
                raise ValueError(f"comparison with NULL in a predicate ({c.get('column')} {op} NULL)")
            if op == "between" and isinstance(v, (list, tuple)) and any(x is None for x in v):
                raise ValueError(f"BETWEEN with a NULL bound ({c.get('column')})")
            if op == "in" and isinstance(v, (list, tuple)) and any(x is None for x in v):
                raise ValueError(f"NULL member of an IN list ({c.get('column')})")
            if isinstance(v, dict):
                conds(v.get("sub_where"))
    for g in d.get("where_dnf") or []:
        conds(g)
    if isinstance(d.get("subquery"), dict):
        conds(d["subquery"].get("sub_where"))
    for a in d.get("assignments") or []:
        e = a.get("expr")
        if isinstance(e, dict) and e.get("kind") == "scalar_subquery":
            conds(e.get("sub_where"))


# ------------------------------------------------------------------- adapters

# a format = system prompt + renderer + reader, nothing else differs

@dataclass(frozen=True)
class ReadSettings:
    db: str | None = None
    unknown: str = "strict"
    fitted: bool = True
    allow_lookup: bool = False


@dataclass(frozen=True)
class Adapter:
    name: str
    system: Callable[[bool], str]               # insert_grammar -> system prompt
    render: Callable[[Any], str]                # contract -> surface text
    read: Callable[[str, ReadSettings], Any]    # reply text -> contract dict (raises ValueError)
    bad_status: str                             # parse_reply's status for a reader failure


def _read_json(text: str, _s: ReadSettings) -> Any:
    from specdb.core.llm import extract_json
    return extract_json(text)


def _render_json(ir) -> str:
    return json.dumps(IR.to_dict(ir), separators=(",", ":"), ensure_ascii=False)


ADAPTERS: dict[str, Adapter] = {a.name: a for a in (
    Adapter("json", lambda g: _RECOVER_SYSTEM_INSERT_GRAMMAR if g else _RECOVER_SYSTEM,
            _render_json, _read_json, "bad_json"),
    Adapter("sql", lambda g: SQL_SYSTEM, IR.render_sql,
            lambda t, s: sql_to_dict(_strip_fence(t), fitted=s.fitted, allow_lookup=s.allow_lookup, db=s.db),
            "bad_sql"),
    Adapter("clause", lambda g: CLAUSE_SYSTEM, render_clause,
            lambda t, s: clause_to_dict(_strip_fence(t), unknown=s.unknown, fitted=s.fitted), "bad_clause"),
)}
assert tuple(sorted(ADAPTERS)) == tuple(sorted(SURFACES))


def adapter(surface: str) -> Adapter:
    if surface not in ADAPTERS:
        raise ValueError(f"unknown IR surface: {surface}")
    return ADAPTERS[surface]
