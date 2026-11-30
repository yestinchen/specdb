"""SQLite's dynamic typing as an exact value model (bounded check).

A value is `SqlVal` = I(Int) | R(Real) | T(String), plus the core's NULL flag. No BLOB: a stored BLOB
in a column under this model abstains (`exact_instance_ok`).

SQLite rules (https://www.sqlite.org/datatype3.html):
- storage by affinity (`column_var`; `typing="typed"`: declared class only):
    TEXT -> T;  INTEGER / NUMERIC -> I, R not integral (or > 64-bit), T not a number;
    REAL -> R, T not a number;  none -> I, R, T
- store (`store`): TEXT renders numbers; INTEGER/NUMERIC turn numeric text and integral reals into I;
  REAL turns I and numeric text into R
- comparison affinity (`_cmp_affinity`, sqlite3CompareAffinity): both sides have one -> NUMERIC if
  either is numeric, else none; one side has one -> that; applied to both sides. Literals, COALESCE /
  IFNULL / NULLIF results, arithmetic and IN-list items have none
- order: NULL unknown; numbers < text; numbers by value; text by BINARY (any COLLATE abstains)
- CAST: INTEGER truncates reals / takes a text's int prefix; REAL takes the real prefix; NUMERIC takes
  the prefix, I if integral, numbers unchanged; TEXT renders; BLOB abstains. Result has the target's
  affinity
- arithmetic: text operands convert by prefix (int form -> I, else R); I op I stays I (`/` truncates
  toward zero), else R; x / 0 is NULL
- LIKE / GLOB: numbers are rendered as text first

Exactness (no z3 str<->int functions, too slow):
- "well-formed number" (`wf`) is a regex: exact
- number-as-text vs a constant text (`CAST(x AS TEXT) > '46.0'`) -> intervals per digit count from
  SQLite's rendering: exact for 64-bit INTEGERs and REALs with <= 4 decimals and < 15 digits
- constants: converted by SQLite at encoding time
- symbolic text -> number: exact on a pool of texts (literals, renderings, small numbers, '') and on
  letter-initial texts (value 0)
Everything else is an uninterpreted function, so a proof (UNSAT) still holds. Each such use adds a guard
to `env.exact_guards`, and a difference only counts if it survives with all guards true, so every
witness is a real SQLite difference.

Abstains: BLOB, CAST AS BLOB, `%`, COLLATE, subqueries / aggregates over these columns, int overflow
to REAL (ints unbounded, reals exact rationals). REAL arithmetic is uninterpreted (any rounding) and
guarded so witnesses use int operands only.
"""
from __future__ import annotations

import sqlite3
from fractions import Fraction

import sqlglot.expressions as exp
import z3

from specdb.core.z3text import string_of, string_val

from specdb.symbolic.solver import VALUE_SORTS, Abstain, FN_OK, fn_args, strip_parens, trunc_div

# ------------------------------------------------------------------ the sort

_DT = z3.Datatype("SqlVal")
_DT.declare("I", ("ival", z3.IntSort()))
_DT.declare("R", ("rval", z3.RealSort()))
_DT.declare("T", ("tval", z3.StringSort()))
SV = _DT.create()
I, R, T = SV.I, SV.R, SV.T
is_I, is_R, is_T = SV.is_I, SV.is_R, SV.is_T
ival, rval, tval = SV.ival, SV.rval, SV.tval

NUMERIC_AFF = ("INTEGER", "REAL", "NUMERIC")
_I64 = 2 ** 63


def num(v):
    """Numeric value of an I / R (junk for T)."""
    return z3.If(is_I(v), z3.ToReal(ival(v)), rval(v))


def is_num(v):
    return z3.Or(is_I(v), is_R(v))


def lift(e):
    """Typed-path value -> SqlVal (Int -> I, Real -> R, String -> T)."""
    s = e.sort()
    if s == SV:
        return e
    if s == z3.IntSort():
        return I(e)
    if s == z3.RealSort():
        return R(e)
    if s == z3.StringSort():
        return T(e)
    raise Abstain(f"no SqlVal for sort {s}")


def same(a, b):
    """Same stored value: equal numbers (I 1 == R 1.0, as SQLite compares them) or equal texts."""
    return z3.Or(z3.And(is_num(a), is_num(b), num(a) == num(b)),
                 z3.And(is_T(a), is_T(b), tval(a) == tval(b)))


VALUE_SORTS[SV] = (lift, same)


def _const_sv(py):
    """Python int / Fraction-able / str -> SqlVal."""
    if isinstance(py, str):
        return T(string_val(py))
    if isinstance(py, int):
        return I(z3.IntVal(py))
    return R(z3.RealVal(Fraction(py)))


# --------------------------------------------------- SQLite, asked directly

_CON = None
_CACHE: dict = {}


def _sq(sql: str, params=()):
    global _CON
    if _CON is None:
        _CON = sqlite3.connect(":memory:")
        _CON.execute("CREATE TABLE n (v NUMERIC)")
    return _CON.execute(sql, params).fetchone()


def _py(typeof: str, v):
    if typeof == "integer":
        return int(v)
    if typeof == "real":
        return Fraction(v)
    return v


def text_facts(s: str) -> dict:
    """SQLite's conversions of text `s`, asked from SQLite: wf (+ affinity value), CAST AS INTEGER /
    REAL / NUMERIC, and as an arithmetic operand (`s + 0`)."""
    key = ("t", s)
    if key not in _CACHE:
        _sq("SELECT 1")                                 # opens _CON
        _CON.execute("DELETE FROM n")
        _CON.execute("INSERT INTO n VALUES (?)", (s,))
        t, v = _CON.execute("SELECT typeof(v), v FROM n").fetchone()
        ci = _sq("SELECT CAST(? AS INTEGER)", (s,))[0]
        cr = _sq("SELECT CAST(? AS REAL)", (s,))[0]
        tn, vn = _sq("SELECT typeof(CAST(? AS NUMERIC)), CAST(? AS NUMERIC)", (s, s))
        ta, va = _sq("SELECT typeof(? + 0), ? + 0", (s, s))
        _CACHE[key] = {"wf": t != "text", "affinity": _py(t, v) if t != "text" else None,
                       "integer": int(ci), "real": Fraction(cr), "numeric": _py(tn, vn),
                       "arith": _py(ta, va)}
    return _CACHE[key]


def number_text(py) -> str:
    """SQLite's text for a number (TEXT affinity, CAST AS TEXT)."""
    key = ("n", py)
    if key not in _CACHE:
        x = int(py) if isinstance(py, int) else float(py)
        _CACHE[key] = _sq("SELECT CAST(? AS TEXT)", (x,))[0]
    return _CACHE[key]


# ------------------------------------------------------------ text shapes

def _alt(*cs):
    return z3.Union(*[z3.Re(c) for c in cs]) if len(cs) > 1 else z3.Re(cs[0])


_DIG = z3.Range("0", "9")
_SIGN = z3.Option(_alt("+", "-"))
_WS = z3.Star(_alt(" ", "\t", "\n", "\x0b", "\x0c", "\r"))
_MANT = z3.Union(z3.Concat(z3.Plus(_DIG), z3.Option(z3.Concat(z3.Re("."), z3.Star(_DIG)))),
                 z3.Concat(z3.Re("."), z3.Plus(_DIG)))
_EXP = z3.Option(z3.Concat(_alt("e", "E"), _SIGN, z3.Plus(_DIG)))
WF_RE = z3.Concat(_WS, _SIGN, _MANT, _EXP, _WS)          # well-formed number
_LETTER = z3.Union(z3.Range("a", "z"), z3.Range("A", "Z"))
ALPHA_RE = z3.Concat(_LETTER, z3.Star(z3.AllChar(z3.ReSort(z3.StringSort()))))


def wf(s):
    return z3.InRe(s, WF_RE)


def alpha(s):
    """Starts with an ASCII letter: no numeric prefix, never wf."""
    return z3.InRe(s, ALPHA_RE)


def wf_py(t: str) -> bool:
    return text_facts(t)["wf"]


def alpha_py(t: str) -> bool:
    return t[:1].isascii() and t[:1].isalpha()


def _regex_term(cx, s, kind):
    """`wf(s)` / `alpha(s)` of a derived text as an uninterpreted predicate. Regexes are slow, so the
    definition is only asserted in the full-space witness check (`exact_axioms`) and pinned on pool
    texts in the sub-spaces. Proofs skip it, which is sound: the predicate is just free."""
    if z3.is_string_value(s):
        t = string_of(s)
        return z3.BoolVal(wf_py(t) if kind == "wf" else alpha_py(t))
    cx.terms.append(s)
    return _u(f"is_{kind}", z3.StringSort(), z3.BoolSort())(s)


_FUN: dict = {}


def _u(name, *sorts):
    """Uninterpreted function `name`, one per name, shared by every use."""
    if name not in _FUN:
        _FUN[name] = z3.Function(f"sqlite_{name}", *sorts)
    return _FUN[name]


def _trunc(r):
    return z3.If(r >= 0, z3.ToInt(r), -z3.ToInt(-r))


# ------------------------------------------------------------- the context

class Ctx:
    """Per-check state: guards, sound facts, regex terms, text pool."""

    def __init__(self, env):
        self.g = env.exact_guards
        self.aux = env.aux                 # sound facts, always asserted
        st = env.dialect_state
        self.terms = st.setdefault("regex_terms", [])
        if "pool" not in st:
            st["pool"] = _pool(env.consts)
        self.pool = st["pool"]


_BASE_POOL = ("", "0", "1", "-1", "2", "9", "10", "11", "99", "100", "1000", "0.5", "1.5", "-0.5", "1.0")


def _pool(consts) -> tuple:
    """Texts with exact numeric conversions: literals, their renderings and neighbors, small numbers."""
    out = list(_BASE_POOL)
    for is_str, txt in consts:
        if is_str:
            out.append(txt)
            continue
        try:
            v = int(txt) if not any(ch in txt for ch in ".eE") else Fraction(txt)
        except (ValueError, ZeroDivisionError):
            continue
        for w in (v, v - 1, v + 1):
            out.append(number_text(w))
            if isinstance(w, int) or (isinstance(w, Fraction) and w.denominator == 1):
                out.append(str(int(w)))
                out.append(f"{int(w)}.0")
        if isinstance(v, Fraction) and v.denominator != 1:
            out.append(number_text(v * 10))
    seen, pool = set(), []
    for t in out:
        if t not in seen:
            seen.add(t)
            pool.append(t)
    return tuple(pool)


def _prefix_parts(s):
    """Uninterpreted (P, Pi, A) of a text, shared by all its conversions. SQLite reads the numeric
    prefix with one routine (sqlite3AtoF), so CAST AS REAL / NUMERIC, arithmetic and affinity all see
    the same P(s) (checked by _rule_prefix in test_dynamic_typing.py). Pi(s): CAST AS INTEGER's int
    prefix ('1e3' -> 1). A(s): arithmetic operand is an INTEGER (then P(s) is integral)."""
    P = _u("prefix", z3.StringSort(), z3.RealSort())(s)
    Pi = _u("prefix_int", z3.StringSort(), z3.IntSort())(s)
    A = _u("prefix_is_int", z3.StringSort(), z3.BoolSort())(s)
    return P, Pi, A


def _from_prefix(key, P, Pi, A):
    if key == "real":
        return R(P)
    if key == "integer":
        return I(Pi)
    if key == "arith":
        return z3.If(A, I(z3.ToInt(P)), R(P))
    # numeric / affinity: INTEGER if integral and 64-bit
    return z3.If(z3.And(z3.IsInt(P), P < _I64, P >= -_I64), I(z3.ToInt(P)), R(P))


def text_to_number(s, cx: Ctx, rel, key: str):
    """Conversion `key` (integer | real | numeric | arith | affinity) of text `s` as a SqlVal. Exact on
    the pool and letter-initial texts (guarded), else from the shared prefix functions."""
    if z3.is_string_value(s):
        f = text_facts(string_of(s))
        if key == "affinity" and not f["wf"]:
            return T(s)
        return _const_sv(f[key])
    is_alpha = _regex_term(cx, s, "alpha")
    cx.g.append(z3.Implies(rel, z3.Or(is_alpha, *[s == string_val(t) for t in cx.pool])))
    P, Pi, A = _prefix_parts(s)
    cx.aux.append(z3.Implies(A, z3.IsInt(P)))
    zero = {"integer": I(z3.IntVal(0)), "real": R(z3.RealVal(0)), "numeric": I(z3.IntVal(0)),
            "arith": I(z3.IntVal(0)), "affinity": T(s)}[key]   # letter-initial: not wf
    out = z3.If(is_alpha, zero, _from_prefix(key, P, Pi, A))
    for t in cx.pool:
        f = text_facts(t)
        if key == "affinity" and not f["wf"]:
            val = T(string_val(t))
        else:
            val = _const_sv(f[key])
        out = z3.If(s == string_val(t), val, out)
    return out


# -------------------------------------------------- number -> text (rendering)

_K = 4          # REALs with up to _K decimals render exactly


def num_text(v, cx: Ctx, rel):
    """Text of a number (CAST AS TEXT, TEXT affinity, LIKE): an uninterpreted string, tied exactly to
    each pool text via `rendered_cmp`; the guard keeps it inside the pool."""
    t = _u("num_text", SV, z3.StringSort())(v)
    for c in cx.pool:
        cx.aux.append((t == string_val(c)) == rendered_cmp(v, "=", c, cx, rel))
    cx.g.append(z3.Implies(rel, z3.Or(*[t == string_val(c) for c in cx.pool])))
    return t


def to_text(v, cx: Ctx, rel):
    """Text of a non-NULL value."""
    return z3.If(is_T(v), tval(v), num_text(v, cx, z3.And(rel, is_num(v))))


def _ranges_int():
    """(sign, lo, hi) blocks of |value| for 64-bit INTEGERs, one per digit count."""
    out = []
    for L in range(1, 20):
        lo, hi = (0 if L == 1 else 10 ** (L - 1)), min(10 ** L - 1, _I64 - 1)
        out.append((1, lo, hi))
        out.append((-1, max(lo, 1), min(10 ** L - 1, _I64)))
    return out


def _ranges_dec(k: int):
    """(sign, lo, hi) blocks of m = |value| * 10^k, one per integer-part length L (L + k <= 15), where
    the k-decimal rendering has fixed length and grows with m."""
    out = []
    for L in range(1, 16 - k):
        lo = 0 if L == 1 else 10 ** (L - 1) * 10 ** k
        hi = 10 ** L * 10 ** k - 1
        out.append((1, lo, hi))
        out.append((-1, max(lo, 1), hi))
    return out


def render_dec(m: int, k: int) -> str:
    """m / 10^k with exactly k decimals (= SQLite's '%!.15g' if the last decimal is non-zero, or k = 1)."""
    a = abs(m)
    return f"{'-' if m < 0 else ''}{a // 10 ** k}.{str(a % 10 ** k).zfill(k)}"


def render_tenths(m: int) -> str:
    """SQLite's text for the REAL m/10 (|m/10| < 1e14)."""
    return render_dec(m, 1)


def _block(render, lo, hi, op, c):
    """Sub-interval (a, b) of [lo, hi] where render(u) op c, or None. Binary search; needs render
    increasing on the block."""
    def less(u):
        return render(u) < c

    def leq(u):
        return render(u) <= c
    if op in ("<", "<="):
        p = less if op == "<" else leq
        if not p(lo):
            return None
        a, b = lo, hi
        while a < b:                          # last u with p(u)
            mid = (a + b + 1) // 2
            if p(mid):
                a = mid
            else:
                b = mid - 1
        return (lo, a)
    if op in (">", ">="):
        p = (lambda u: not leq(u)) if op == ">" else (lambda u: not less(u))
        if not p(hi):
            return None
        a, b = lo, hi
        while a < b:                          # first u with p(u)
            mid = (a + b) // 2
            if p(mid):
                b = mid
            else:
                a = mid + 1
        return (a, hi)
    if op == "=":
        r = _block(render, lo, hi, ">=", c)
        if r is None or render(r[0]) != c:
            return None
        return (r[0], r[0])
    raise ValueError(op)


_RCACHE: dict = {}


def _intervals(kind, op, c):
    """[(sign, a, b)]: magnitudes u (value = sign * u) whose rendering satisfies `op c`."""
    key = (kind, op, c)
    if key not in _RCACHE:
        out = []
        if kind == "int":
            for sign, lo, hi in _ranges_int():
                b = _block(lambda u, sg=sign: str(sg * u), lo, hi, op, c)
                if b is not None:
                    out.append((sign, b[0], b[1]))
        else:
            k = kind
            for sign, lo, hi in _ranges_dec(k):
                b = _block(lambda u, sg=sign: render_dec(sg * u, k), lo, hi, op, c)
                if b is not None:
                    out.append((sign, b[0], b[1]))
        _RCACHE[key] = out
    return _RCACHE[key]


def _in_blocks(x, blocks):
    parts = []
    for sign, a, b in blocks:
        if sign > 0:
            parts.append(z3.And(x >= a, x <= b))
        else:
            parts.append(z3.And(-x >= a, -x <= b, x < 0))
    return z3.Or(parts) if parts else z3.BoolVal(False)


def rendered_cmp(v, op: str, c: str, cx: Ctx, rel):
    """`text(v) op c` (v numeric, non-NULL; c constant) as linear arithmetic. Exact for 64-bit INTEGERs
    and REALs with <= _K decimals, |v| >= 1e-4 (or 0), < 15 digits; elsewhere uninterpreted + guarded.
    A REAL always renders with '.' or 'e', so `= c` for a c without them is just false."""
    if op == "<>":
        return z3.Not(rendered_cmp(v, "=", c, cx, rel))
    i = ival(v)
    int_exact = z3.And(i < _I64, i >= -_I64)
    cx.g.append(z3.Implies(z3.And(rel, is_I(v)), int_exact))
    int_part = z3.If(int_exact, _in_blocks(i, _intervals("int", op, c)),
                     _u(f"rendered_int_{op}_{c}", z3.IntSort(), z3.BoolSort())(i))
    r = rval(v)
    if op == "=" and not any(ch in c for ch in ".eE") and c not in ("Inf", "-Inf", "NaN"):
        real_part = z3.BoolVal(False)
    else:
        doms, parts = [], []
        for k in range(1, _K + 1):
            mk = r * (10 ** k)
            dom = z3.And(z3.IsInt(mk), mk < 10 ** 15, mk > -(10 ** 15),
                         z3.Or(r == 0, r >= z3.RealVal("1/10000"), r <= z3.RealVal("-1/10000")))
            if k > 1:
                dom = z3.And(dom, z3.Not(z3.IsInt(r * (10 ** (k - 1)))))
            doms.append(dom)
            parts.append(z3.And(dom, _in_blocks(z3.ToInt(mk), _intervals(k, op, c))))
        exact = z3.Or(doms)
        cx.g.append(z3.Implies(z3.And(rel, is_R(v)), exact))
        real_part = z3.If(exact, z3.Or(parts), _u(f"rendered_{op}_{c}", z3.RealSort(), z3.BoolSort())(r))
    return z3.If(is_I(v), int_part, real_part)


def _text_cmp(x, op, y):
    if op == "=":
        return x == y
    if op == "<>":
        return x != y
    return {"<": lambda: x < y, "<=": lambda: x <= y, ">": lambda: x > y, ">=": lambda: x >= y}[op]()


# ------------------------------------------------------------- conversions

def cast(a: "TV", aff: str, cx: Ctx) -> "TV":
    """CAST(a AS <type with affinity aff>)."""
    v, rel = a.v, z3.Not(a.n)
    if aff == "TEXT":
        if a.const is not None:
            return TV(T(string_val(a.const if isinstance(a.const, str) else number_text(a.const))),
                      a.n, aff, const=a.const if isinstance(a.const, str) else number_text(a.const))
        return TV(None, a.n, aff, numsrc=v, thunk=lambda: T(to_text(v, cx, rel)))
    t_rel = z3.And(rel, is_T(v))
    if aff == "REAL":
        out = z3.If(is_T(v), text_to_number(tval(v), cx, t_rel, "real"), R(num(v)))
    elif aff == "INTEGER":
        out = z3.If(is_T(v), text_to_number(tval(v), cx, t_rel, "integer"),
                    z3.If(is_I(v), v, I(_trunc(rval(v)))))
    elif aff == "NUMERIC":
        out = z3.If(is_T(v), text_to_number(tval(v), cx, t_rel, "numeric"), v)
    else:
        raise Abstain("CAST AS BLOB")
    return TV(out, a.n, aff)


def apply_numeric(a: "TV", cx: Ctx):
    """Numeric affinity: a well-formed-number text becomes a number."""
    v = a.v
    if a.const is not None:
        if isinstance(a.const, str):
            f = text_facts(a.const)
            return _const_sv(f["affinity"]) if f["wf"] else v
        return v
    conv = z3.And(is_T(v), _regex_term(cx, tval(v), "wf"))
    return z3.If(conv, text_to_number(tval(v), cx, z3.And(z3.Not(a.n), conv), "affinity"), v)


def apply_text(a: "TV", cx: Ctx):
    v = a.v
    if a.const is not None:
        return v if isinstance(a.const, str) else T(string_val(number_text(a.const)))
    return z3.If(is_T(v), v, T(to_text(v, cx, z3.Not(a.n))))


def arith_operand(a: "TV", cx: Ctx):
    v = a.v
    if a.const is not None and isinstance(a.const, str):
        return _const_sv(text_facts(a.const)["arith"])
    return z3.If(is_T(v), text_to_number(tval(v), cx, z3.And(z3.Not(a.n), is_T(v)), "arith"), v)


def store_conv(a: "TV", aff: str, cx: Ctx):
    """Value stored into a column of affinity `aff`."""
    if aff == "TEXT":
        return apply_text(a, cx)
    if aff in ("INTEGER", "NUMERIC"):
        x = apply_numeric(a, cx)
        r = rval(x)
        return z3.If(z3.And(is_R(x), z3.IsInt(r), r < _I64, r >= -_I64), I(z3.ToInt(r)), x)
    if aff == "REAL":
        x = apply_numeric(a, cx)
        return z3.If(is_I(x), R(z3.ToReal(ival(x))), x)
    return a.v


# --------------------------------------------------------- column variables

def column_var(tag: str, lc: str, col, typing: str):
    """(value, null, [admissibility constraint]) of a column."""
    v = z3.Const(f"v_{tag}_{lc}", SV)
    n = z3.Bool(f"n_{tag}_{lc}")
    aff = col.affinity
    r = rval(v)
    real_ok = z3.And(is_R(v), z3.Or(z3.Not(z3.IsInt(r)), r >= _I64, r < -_I64))
    # stored TEXT under numeric affinity isn't wf (it'd have been converted); is_wf's regex is
    # asserted by `exact_axioms`
    text_ok = z3.And(is_T(v), z3.Not(_u("is_wf", z3.StringSort(), z3.BoolSort())(tval(v))))
    int_ok = z3.And(is_I(v), ival(v) < _I64, ival(v) >= -_I64)      # stored INTEGERs are 64-bit
    # typed mode binds exactly the declared types `SQLiteDialect.declared_classes` constrains (integer,
    # character, approximate / exact numeric); a bool, date / time or untyped column keeps SQLite's storage
    # rules (a BOOL column storing 'T' / 'F' holds text)
    declared = ((aff == "INTEGER" and col.sort == "int") or aff == "TEXT"
                or (col.sort == "real" and aff in ("REAL", "NUMERIC")))
    if typing == "typed" and declared:
        if col.sort == "str":
            ok = is_T(v)
        elif col.sort == "int":
            ok = int_ok
        elif col.sort == "bool":
            ok = z3.And(is_I(v), z3.Or(ival(v) == 0, ival(v) == 1))
        elif aff == "REAL":
            ok = is_R(v)
        else:                         # NUMERIC (or an int column promoted to real)
            ok = z3.Or(int_ok, real_ok)
    elif aff == "TEXT":
        ok = is_T(v)
    elif aff in ("INTEGER", "NUMERIC"):
        ok = z3.Or(int_ok, real_ok, text_ok)
    elif aff == "REAL":
        ok = z3.Or(is_R(v), text_ok)
    else:                             # no affinity: anything
        ok = z3.Or(int_ok, is_R(v), is_T(v))
    return v, n, [ok]


# --------------------------------------------------------- expression values

class TV:
    """Value during evaluation: SqlVal, NULL flag, affinity (None = none), python constant if it's a
    literal, and `numsrc` (what a CAST AS TEXT renders, for the interval encoding)."""
    __slots__ = ("_v", "_thunk", "n", "aff", "const", "numsrc")

    def __init__(self, v, n, aff, const=None, numsrc=None, thunk=None):
        self._v, self._thunk = v, thunk
        self.n, self.aff, self.const, self.numsrc = n, aff, const, numsrc

    @property
    def v(self):
        """The SqlVal. Lazy so a CAST AS TEXT only gets rendered (and guarded) if something needs the
        text, not when the interval encoding handles the comparison."""
        if self._v is None:
            self._v = self._thunk()
        return self._v


_T = exp.DataType.Type
_CAST_AFF = {}
for _t in (_T.INT, _T.BIGINT, _T.SMALLINT, _T.TINYINT, _T.MEDIUMINT, _T.UBIGINT, _T.UINT,
           _T.USMALLINT, _T.UTINYINT, _T.UMEDIUMINT, _T.INT128, _T.INT256):
    _CAST_AFF[_t] = "INTEGER"
for _t in (_T.TEXT, _T.VARCHAR, _T.CHAR, _T.NVARCHAR, _T.NCHAR, _T.MEDIUMTEXT, _T.LONGTEXT,
           _T.TINYTEXT):
    _CAST_AFF[_t] = "TEXT"
for _t in (_T.FLOAT, _T.DOUBLE):
    _CAST_AFF[_t] = "REAL"
for _t in (_T.VARBINARY, _T.BINARY, _T.BLOB):
    _CAST_AFF[_t] = "BLOB"


def cast_affinity(to: exp.DataType, dialect) -> str:
    """Affinity of a CAST target. sqlglot renames types (NUMERIC -> DECIMAL, ...), so map its enum;
    anything else goes through the declared-type rules (DECIMAL, BOOLEAN, DATE -> NUMERIC)."""
    t = to.this
    if t in _CAST_AFF:
        return _CAST_AFF[t]
    return dialect.type_class(str(t.value))


def _num_literal(txt: str):
    if "." in txt or "e" in txt.lower():
        return Fraction(txt)
    v = int(txt)
    return v if -_I64 <= v < _I64 else Fraction(v)


def ev(node, env, d) -> TV:
    """Value of a scalar expression."""
    cx = Ctx(env)
    if isinstance(node, exp.Paren):
        return ev(node.this, env, d)
    if isinstance(node, exp.Column):
        row, lc = env.resolve(node)
        v, n = row.column(lc)
        col = row.shape.get(lc) or d.rowid_col()
        return TV(lift(v), n, col.affinity)
    if isinstance(node, exp.Literal):
        if node.is_string:
            return TV(T(string_val(node.this)), z3.BoolVal(False), None, const=node.this)
        try:
            py = _num_literal(node.this)
        except (ValueError, ZeroDivisionError):
            raise Abstain(f"bad numeric literal {node.this!r}")
        return TV(_const_sv(py), z3.BoolVal(False), None, const=py)
    if isinstance(node, exp.Null):
        return TV(T(string_val("")), z3.BoolVal(True), None)
    if isinstance(node, exp.Boolean):
        return TV(I(z3.IntVal(1 if node.this else 0)), z3.BoolVal(False), None, const=int(bool(node.this)))
    if isinstance(node, exp.Neg):
        a = ev(node.this, env, d)
        if a.const is not None and not isinstance(a.const, str):
            return TV(_const_sv(-a.const), a.n, None, const=-a.const)
        x = arith_operand(a, cx)
        return TV(z3.If(is_I(x), I(-ival(x)), R(-rval(x))), a.n, None)
    if isinstance(node, (exp.Add, exp.Sub, exp.Mul, exp.Div)):
        a, b = ev(node.this, env, d), ev(node.expression, env, d)
        x, y = arith_operand(a, cx), arith_operand(b, cx)
        both = z3.And(is_I(x), is_I(y))
        name = {exp.Add: "add", exp.Sub: "sub", exp.Mul: "mul", exp.Div: "div"}[type(node)]
        if z3.is_true(z3.simplify(both)):
            real = None
        else:
            # REAL ops round (IEEE double), rationals don't. So with a REAL operand the result is
            # uninterpreted (any rounding: proofs stay sound, reassociation isn't provable) and a
            # guard keeps witnesses to int operands, where it's exact
            cx.g.append(z3.Implies(z3.And(z3.Not(a.n), z3.Not(b.n)), both))
            real = _u(f"real_{name}", z3.RealSort(), z3.RealSort(), z3.RealSort())(num(x), num(y))
        if isinstance(node, exp.Div):
            zero = num(y) == 0
            q = z3.If(both, I(trunc_div(ival(x), ival(y))),
                      R(z3.If(zero, z3.RealVal(0), real if real is not None else num(x) / num(y))))
            return TV(q, z3.Or(a.n, b.n, zero), None)
        op = {exp.Add: lambda p, q: p + q, exp.Sub: lambda p, q: p - q,
              exp.Mul: lambda p, q: p * q}[type(node)]
        return TV(z3.If(both, I(op(ival(x), ival(y))), R(real if real is not None else op(num(x), num(y)))),
                  z3.Or(a.n, b.n), None)
    if isinstance(node, exp.Cast):
        if not isinstance(node.to, exp.DataType):
            raise Abstain("CAST to an unknown type")
        return cast(ev(node.this, env, d), cast_affinity(node.to, d), cx)
    if isinstance(node, (exp.Coalesce, exp.Nullif)):
        if not node.meta.get(FN_OK):
            raise Abstain(f"unverified {type(node).__name__} call (argument count / spelling)")
        args = [ev(a, env, d) for a in fn_args(node)]
        if isinstance(node, exp.Nullif):
            a, b = args
            eq = z3.And(z3.Not(a.n), z3.Not(b.n), same(a.v, b.v))   # no affinity conversion
            return TV(a.v, z3.Or(a.n, eq), None)
        v, n = args[-1].v, args[-1].n
        for t in reversed(args[:-1]):
            v = z3.If(z3.Not(t.n), t.v, v)
            n = z3.And(t.n, n)
        return TV(v, n, None)
    raise Abstain(f"exact model: unsupported scalar {type(node).__name__}")


# ------------------------------------------------------------- comparisons

def _cmp_affinity(a1, a2):
    """sqlite3CompareAffinity: the affinity applied to both sides."""
    if a1 is not None and a2 is not None:
        return "NUMERIC" if (a1 in NUMERIC_AFF or a2 in NUMERIC_AFF) else None
    return a1 if a2 is None else a2


_FLIP = {"<": ">", "<=": ">=", ">": "<", ">=": "<=", "=": "=", "<>": "<>"}


def _rel(a: TV, b: TV, op: str, cx: Ctx):
    """`a op b` for non-NULL operands, after comparison affinity."""
    ca = _cmp_affinity(a.aff, b.aff)
    if ca not in NUMERIC_AFF:
        # rendered number vs constant text: interval encoding
        for p, q, o in ((a, b, op), (b, a, _FLIP[op])):
            qc = q.const if isinstance(q.const, str) else (
                number_text(q.const) if (q.const is not None and ca == "TEXT") else None)
            if p.numsrc is not None and qc is not None:
                src = p.numsrc
                known = z3.And(z3.Not(a.n), z3.Not(b.n))
                return z3.If(is_T(src), _text_cmp(tval(src), o, string_val(qc)),
                             rendered_cmp(src, o, qc, cx, z3.And(known, is_num(src))))
    if ca in NUMERIC_AFF:
        x, y = apply_numeric(a, cx), apply_numeric(b, cx)
    elif ca == "TEXT":
        x, y = apply_text(a, cx), apply_text(b, cx)
    else:
        x, y = a.v, b.v
    nx, ny = is_num(x), is_num(y)
    if op == "=":
        return same(x, y)
    if op == "<>":
        return z3.Not(same(x, y))
    if op in ("<", "<="):
        lt = z3.Or(z3.And(nx, is_T(y)), z3.And(nx, ny, num(x) < num(y)),
                   z3.And(is_T(x), is_T(y), tval(x) < tval(y)))
        return lt if op == "<" else z3.Or(lt, same(x, y))
    gt = z3.Or(z3.And(is_T(x), ny), z3.And(nx, ny, num(x) > num(y)),
               z3.And(is_T(x), is_T(y), tval(x) > tval(y)))
    return gt if op == ">" else z3.Or(gt, same(x, y))


_OPS = {exp.EQ: "=", exp.NEQ: "<>", exp.LT: "<", exp.LTE: "<=", exp.GT: ">", exp.GTE: ">="}


def _cmp(a: TV, b: TV, op: str, cx: Ctx):
    known = z3.And(z3.Not(a.n), z3.Not(b.n))
    r = _rel(a, b, op, cx)
    return z3.And(known, r), z3.And(known, z3.Not(r))


def _pattern(node, env, d, glob: bool, esc_node=None):
    pat = node.expression
    if not (isinstance(pat, exp.Literal) and pat.is_string):
        raise Abstain("LIKE / GLOB with a non-literal pattern")
    a = ev(node.this, env, d)
    s = tval(apply_text(a, Ctx(env)))
    if glob:
        m = d.glob_match(s, pat.this)
    else:
        esc = None
        if esc_node is not None:
            if not (isinstance(esc_node, exp.Literal) and esc_node.is_string):
                raise Abstain("LIKE ESCAPE with a non-literal escape")
            esc = esc_node.this
        m = d.like_match(s, pat.this, esc)
    known = z3.Not(a.n)
    return z3.And(known, m), z3.And(known, z3.Not(m))


def pred(node, env, d):
    """(true, false) conditions of a predicate atom."""
    if any(m.collate for m in env.meta.values()):
        raise Abstain("exact model under a COLLATE schema")
    cx = Ctx(env)
    if isinstance(node, exp.Paren):
        return pred(node.this, env, d)
    if type(node) in _OPS:
        return _cmp(ev(node.this, env, d), ev(node.expression, env, d), _OPS[type(node)], cx)
    if isinstance(node, exp.Is):
        if isinstance(node.expression, exp.Null):
            a = ev(node.this, env, d)
            return a.n, z3.Not(a.n)
        raise Abstain("IS TRUE / IS FALSE / IS <expr>")
    if isinstance(node, (exp.NullSafeEQ, exp.NullSafeNEQ)):
        for side in (node.this, node.expression):
            if strip_parens(side).find(exp.Boolean) is not None:
                raise Abstain("IS TRUE / IS FALSE")
        a, b = ev(node.this, env, d), ev(node.expression, env, d)
        both = z3.And(z3.Not(a.n), z3.Not(b.n))
        t = z3.Or(z3.And(a.n, b.n), z3.And(both, _rel(a, b, "=", cx)))
        return (t, z3.Not(t)) if isinstance(node, exp.NullSafeEQ) else (z3.Not(t), t)
    if isinstance(node, exp.In):
        if node.args.get("query") is not None:
            raise Abstain("exact model: IN (subquery)")
        x = ev(node.this, env, d)
        ts, fs = [], []
        for e in node.expressions:
            y = ev(e, env, d)
            y = TV(y.v, y.n, None, const=y.const)      # `x IN (y, ...)` is `x = +y OR ...`
            t, f = _cmp(x, y, "=", cx)
            ts.append(t)
            fs.append(f)
        return (z3.Or(ts) if ts else z3.BoolVal(False)), (z3.And(fs) if fs else z3.BoolVal(True))
    if isinstance(node, exp.Between):
        x = ev(node.this, env, d)
        lo, hi = ev(node.args["low"], env, d), ev(node.args["high"], env, d)
        t1, f1 = _cmp(x, lo, ">=", cx)
        t2, f2 = _cmp(x, hi, "<=", cx)
        return z3.And(t1, t2), z3.Or(f1, f2)
    if isinstance(node, exp.Like):
        if node.args.get("escape") is not None:
            raise Abstain("LIKE ... ESCAPE")
        return _pattern(node, env, d, glob=False)
    if isinstance(node, exp.Escape) and isinstance(node.this, exp.Like):
        return _pattern(node.this, env, d, glob=False, esc_node=node.expression)
    if isinstance(node, exp.Glob):
        return _pattern(node, env, d, glob=True)
    raise Abstain(f"exact model: unsupported predicate {type(node).__name__}")


def store(col, rhs, env, d):
    """(value, null) that `SET col = rhs` stores."""
    if col is None:
        raise Abstain("exact model: unknown SET column")
    a = ev(rhs, env, d)
    return store_conv(a, col.affinity, Ctx(env)), a.n


# ------------------------------------------------------------------ witness

def _number_pool(consts) -> tuple[tuple, tuple]:
    """(ints, non-integral reals) for the finite witness spaces: numeric literals, neighbors, small
    numbers."""
    ints = {0, 1, -1, 2, 3, 5, 9, 10, 11, 100}
    reals = {Fraction(1, 2), Fraction(3, 2), Fraction(-1, 2), Fraction(5, 2)}
    for is_str, txt in consts:
        try:
            v = Fraction(txt)
        except (ValueError, ZeroDivisionError):
            continue
        for w in (v, v - 1, v + 1, v - Fraction(1, 10), v + Fraction(1, 10), v * 10, v / 10):
            if w.denominator == 1:
                if -_I64 <= w < _I64:
                    ints.add(int(w))
            elif len(str(w.denominator)) <= 5:
                reals.add(w)
    return tuple(sorted(ints)), tuple(sorted(reals))


def witness_spaces(env) -> list:
    """Witness spaces tried before the full one (subsets of the admissible states; free strings are
    what makes z3 slow):
    1. no TEXT, numbers free
    2. everything from finite pools (texts: pool + 'a'; numbers: literals, neighbors, small ones)
    3. number pools only, no TEXT (for when 1 timed out)"""
    vs = [r.val[lc] for rows in env.tables.values() for r in rows for lc in sorted(r.exact)]   # stable order
    if not vs:
        return []
    st = env.dialect_state
    if "num_pool" not in st:
        st["num_pool"] = _number_pool(env.consts)
    ints, reals = st["num_pool"]
    texts = [string_val(t) for t in Ctx(env).pool + ("a",)]

    pool = Ctx(env).pool + ("a",)
    pins = []                                  # regex predicates fixed on the pool texts
    for s in [*st.get("regex_terms", []), *[tval(v) for v in vs]]:
        pins.append(z3.Or(*[z3.And(s == string_val(t),
                                   _u("is_wf", z3.StringSort(), z3.BoolSort())(s) == wf_py(t),
                                   _u("is_alpha", z3.StringSort(), z3.BoolSort())(s) == alpha_py(t))
                            for t in pool]))

    def num_ok(v):
        return z3.Or(z3.And(is_I(v), z3.Or(*[ival(v) == k for k in ints])),
                     z3.And(is_R(v), z3.Or(*[rval(v) == z3.RealVal(x) for x in (*reals, *ints)])))
    # every space includes the pins, so a model there is exact (with the guards)
    return [[*pins, *[z3.Not(is_T(v)) for v in vs]],
            [*pins, *[z3.Or(num_ok(v), z3.And(is_T(v), z3.Or(*[tval(v) == t for t in texts]))) for v in vs]],
            [*pins, *[num_ok(v) for v in vs]]]


def exact_axioms(env, proof: bool = False) -> list:
    """Regex definitions of is_wf / is_alpha. Stored column texts always (proofs need "no wf text under
    numeric affinity"); derived texts only with `proof=False` (full-space witnesses need them, proofs
    are sound without)."""
    out = []
    for rows in env.tables.values():
        for r in rows:
            for lc in sorted(r.exact):
                t = tval(r.val[lc])
                out.append(_u("is_wf", z3.StringSort(), z3.BoolSort())(t) == wf(t))
    if proof:
        return out
    for s in env.dialect_state.get("regex_terms", []):
        out.append(_u("is_wf", z3.StringSort(), z3.BoolSort())(s) == wf(s))
        out.append(_u("is_alpha", z3.StringSort(), z3.BoolSort())(s) == alpha(s))
    return out


def render(val) -> str:
    """Witness text of a model value: I as digits, R as a float repr, T as z3 prints strings; typed-path
    values via `str`."""
    if val.sort() != SV:
        return str(val)
    name = val.decl().name()
    inner = val.arg(0)
    if name == "I":
        return str(inner.as_long())
    if name == "R":
        return repr(float(inner.as_fraction()))
    return str(inner)
