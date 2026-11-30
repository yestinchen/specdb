"""Python text <-> z3 string values, exactly.

`z3.StringVal(s)` reads SMT-LIB escapes, so the six chars `\\u2013` become U+2013 and two different SQL
literals ('Feb 12\\u201315' vs 'Feb 12–15') turn into one z3 value -> a false equality. `string_val` escapes
every backslash first (`\\u{5c}`). `string_of` reads a value back by code points (`as_string()` gives z3's
escaped spelling)."""
from __future__ import annotations

import ctypes

import z3


def string_val(s: str, ctx=None) -> z3.SeqRef:
    return z3.StringVal(str(s).replace("\\", "\\u{5c}"), ctx)


def string_of(v) -> str:
    """Python text of a z3 string value. No new term is built if `v` already is a literal (leaves the shared
    context alone)."""
    if not z3.is_string_value(v):
        v = z3.simplify(v)
    ctx = v.ctx_ref()
    n = z3.Z3_get_string_length(ctx, v.as_ast())
    buf = (ctypes.c_uint * n)()
    z3.Z3_get_string_contents(ctx, v.as_ast(), n, buf)
    return "".join(chr(c) for c in buf)
