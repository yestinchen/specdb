"""DBMS semantics as a plug-in of the symbolic checker.

The checks themselves (solver.py / bounded.py / ir_method.py) never name a DBMS. Anything DBMS-specific
goes through a `Dialect`: catalog facts, parsing, the value model (sorts, literal typing, CAST, integer
division, COALESCE typing), text order and LIKE / GLOB, keys and defaults, and an optional exact
mixed-type model used only where the typed path abstains with `kind="class"`.

Unmodeled -> raise `Abstain` (the tier falls back). A statement the DBMS rejects on every instance ->
raise `StatementError` (an "aborts" outcome).

`SQLiteDialect` (sqlite.py) is the full one; `PostgresDialect` / `MySQLDialect` below are skeletons that
only encode the cheap, certain bits. The benchmarks are all SQLite.
"""
from __future__ import annotations


import sqlglot
import sqlglot.expressions as exp
import z3

from specdb.core.z3text import string_val


from specdb.symbolic.solver import Abstain, Col, StatementError, pattern_match

NO_WRITE = object()     # class_mismatch_write: the request doesn't write the column

class Dialect:
    """The interface. Defaults are conservative: abstain, or say an assumption may not hold."""

    name = "generic"
    parser: str | None = None          # sqlglot dialect name
    nulls_smallest = True              # NULL sorts first under ASC
    exact_model = False                # has the exact (mixed-type) value model

    # ------------------------------------------------------------- catalog
    def load_shape(self, db, table) -> dict[str, Col] | None:
        raise NotImplementedError

    def load_table_meta(self, db, table, fk_neutral: bool = False, no_insert: bool = False,
                        assigned_keys: bool = False):
        raise NotImplementedError

    def lookup_unique(self, shape, keys) -> bool:
        """Do the literal equalities cover a whole declared unique key?"""
        return False

    def lookup_model_safe(self, shape, column, keys) -> bool:
        """Are the lookup's key columns and projected column modeled?"""
        return self.row_model_safe(shape, {column, *(k for k, _ in keys)})

    def insert_columns(self, shape) -> list[str] | None:
        """Columns a positional INSERT takes, in order."""
        return None


    def plain_insert(self, tree) -> bool:
        """Is this a plain INSERT that InsertIR covers (no OR IGNORE / upsert / ...)?"""
        return False

    def foreign_keys(self, shape) -> tuple:
        return ()

    def has_triggers(self, db, tables) -> bool:
        return True

    def has_check(self, db, table) -> bool:
        """The table declares a CHECK constraint (the checks do not model one, so such a
        write is decided by execution). Unknown counts as one."""
        return True

    def omitted_is_null(self, db, table) -> frozenset[str] | None:
        """Columns (identifier keys) where an explicit NULL in an INSERT = omitting the column, so
        the canonical contract can drop those NULLs. None if unknown."""
        return None

    def witness_value(self, model_value) -> tuple:
        """(python value, storage class) of a model value; class is integer | real | text | blob."""
        from fractions import Fraction
        from specdb.core.z3text import string_of
        if z3.is_int_value(model_value):
            return model_value.as_long(), "integer"
        if z3.is_rational_value(model_value):
            f = model_value.as_fraction()
            return Fraction(f.numerator, f.denominator), "real"
        if z3.is_string_value(model_value):
            return string_of(model_value), "text"
        if z3.is_true(model_value) or z3.is_false(model_value):
            return int(z3.is_true(model_value)), "integer"
        return None, "unknown"

    def column_domain(self, col, consts) -> list[tuple]:
        """Candidate witness values [(value, class)] for a column: literals, neighbors, edge values,
        only ones the DBMS stores in that class for the declared type. Empty = unrestricted."""
        return []

    def storage_mismatches(self, meta, rows) -> list[tuple]:
        """[(row ref, column)] whose witness value the DBMS would store in a different class than the
        model assumed. `rows`: [(row ref, {column: (value, class)})]."""
        return []

    def statement_compiles(self, db, sql: str) -> bool | None:
        """Does `sql` compile against the schema? Every admissible instance shares it, so one that
        doesn't fails everywhere. None = unknown."""
        return None

    def schema_names(self, db, table) -> tuple[str, dict[str, str]] | None:
        """Declared spelling of `table` and its columns (key -> name), so the canonical contract
        spells identifiers like the schema. None = keep what was written."""
        return None

    def statement_effects(self, db, tree) -> frozenset[str]:
        """Effects beyond the written rows: 'fk_check' (written child key needs a parent),
        'fk_action' (referenced parent key changed / row deleted), 'trigger'. Empty = none."""
        return frozenset({"unmodeled_effects"})


    def symbolic_schema_safe(self, shape) -> bool:
        """Do symbolic transitions cover everything a write to this table does?"""
        return bool(shape) and not any(c.triggered or c.symbolic_unsafe for c in shape.values())

    def fk_neutral(self, ir, shape) -> bool:
        """The statement fires no FK check or action."""
        return False

    def fk_neutral_write(self, op, shape, written=frozenset()) -> bool:
        """`fk_neutral` for a parsed statement; op is "update" / "delete" / "insert"."""
        return False

    def foreign_key_match(self, child, parent):
        """A child key value references a parent key value (z3 values of the two columns' sorts). Used only by
        a search that confirms its witnesses by execution, so a dialect may under-approximate a comparison
        across column types. Default: the same value."""
        from specdb.symbolic.solver import same_value
        return same_value(child, parent)

    def statement_schema_safe(self, ir, shape, equal_rows: bool = False) -> bool:
        """`symbolic_schema_safe`, per operation. `equal_rows`: the caller only concludes from two INSERTs
        storing the same rows, so effects that depend on nothing but the inserted rows need no model."""
        return self.symbolic_schema_safe(shape)

    def insert_pair_identity(self, reference, candidate, shape) -> bool:
        """Both INSERTs feed identical rows in the same order (defaults and key allocation included)."""
        return False

    def sql_identity(self, reference, candidate, shape_for) -> bool:
        """The two statements are identical (up to identifier spelling)."""
        return False


    def row_model_safe(self, shape, columns=None) -> bool:
        """Does the typed row model cover the storage classes of these columns?"""
        return self.symbolic_schema_safe(shape)

    def program_step_safe(self, ir, shape, source_shape=None, typing: bool = True) -> bool:
        """Can this program step be composed row-locally? `typing=False` skips the typed-domain rule."""
        return self.symbolic_schema_safe(shape)

    def configure_execution(self, con) -> None:
        """Set up a connection before executing a program (e.g. turn FKs on)."""

    def execution_tables(self, con):
        """Tables in an execution post-state, key-allocation state included."""
        raise NotImplementedError

    def execution_rows(self, con, table, columns=None):
        """Observable rows of `table` for the execution check, optionally projected to `columns`."""
        raise NotImplementedError

    def instance_violations(self, db, metas: dict) -> dict:
        """{'pk_null', 'fk', 'unmodeled'} -> bool: does the stored data break an admissible-state
        assumption?"""
        return {"pk_null": True, "fk": True, "unmodeled": True}

    # ------------------------------------------------------------- parsing
    def identifier_key(self, name: str) -> str:
        """Key for identifier equality; default keeps the spelling as is."""
        return name

    def parse(self, sql: str):
        return sqlglot.parse_one(sql, read=self.parser)

    def preprocess(self, sql: str) -> str:
        """Source rewrite before parsing (extended bounded check)."""
        return sql

    def mark_functions(self, sql: str, tree) -> None:
        """Set `FN_OK` on function nodes whose spelling and arity the DBMS accepts; unmarked ones abstain."""

    def key_sql(self, node) -> str:
        """SQL text used only as an identity key for subexpressions."""
        tree = node.copy()
        for ident in tree.find_all(exp.Identifier):
            ident.set("this", self.identifier_key(ident.name))
        return tree.sql(dialect=self.parser)

    # --------------------------------------------------------- value model
    def column_sort(self, decl: str) -> str:
        """Typed-path z3 sort: int | real | str | bool."""
        raise NotImplementedError

    def type_class(self, decl: str) -> str:
        """Type class of a declared type (SQLite: the affinity)."""
        raise NotImplementedError

    def literal(self, node: exp.Literal, hint: str):
        """(value, null) of a literal compared with / written into a value of sort `hint`
        (int | real | str | bool | num)."""
        raise Abstain(f"{self.name}: literal typing not modeled", kind="class")

    def div_class(self, col: Col) -> str:
        """Division class of a column: int | real | ambiguous | other."""
        return "other"

    def int_div(self, a, b):
        raise Abstain(f"{self.name}: integer division not modeled")

    def check_arithmetic(self, a, b) -> None:
        """Abstain if exact SMT arithmetic on these operands wouldn't match the DBMS."""

    # ------------------------------------------------ stored values
    def canonical_cell(self, v):
        """A stored value as the execution comparison sees it: the equality the labels use."""
        return v

    def integer_range(self) -> tuple[int, int] | None:
        """The declared range of an integer column, or None when the dialect's integers are unbounded."""
        return None

    def arith(self, op: str, a, b):
        """The stored result of `a op b` (op in + - * /) on two stored numeric values; None for a NULL
        result. ValueError for operands the dialect does not model."""
        raise ValueError(f"{self.name}: arithmetic on stored values not modeled")

    def exact_arithmetic_comparable(self, intent_irs: list, impl_irs: list, shape_for) -> bool:
        """Whether a proof over unbounded integers may approve these two programs. True when the dialect's
        integers are unbounded."""
        return True

    def cast(self, node: exp.Cast, v, n):
        raise Abstain(f"{self.name}: CAST not modeled", kind="class")

    # ------------------------------------------- COALESCE / IFNULL / NULLIF
    def is_fn(self, node) -> bool:
        """COALESCE / IFNULL / NULLIF node?"""
        while isinstance(node, exp.Paren):
            node = node.this
        return isinstance(node, (exp.Coalesce, exp.Nullif))

    def fn_sort(self, node, col_of) -> str | None:
        return None

    def check_operands(self, a, b, col_of) -> None:
        """Typing check before comparing `a` and `b`; abstain (kind "class") if the fast path can't."""
        for side in (a, b):
            if self.is_fn(side):
                raise Abstain(f"{self.name}: function typing not modeled", kind="class")

    def lower_fn(self, node, lower, col_of, collated: bool, hint: str = "real"):
        raise Abstain(f"{self.name}: {type(node).__name__} not modeled", kind="class")

    # --------------------------------------------------------------- text
    def text_order_decidable(self, collated: bool) -> bool:
        return False

    def like_fragment(self, val, pat: str):
        raise Abstain(f"{self.name}: LIKE not modeled")

    def like_match(self, val, pat: str, esc: str | None = None):
        raise Abstain(f"{self.name}: LIKE not modeled")

    def glob_match(self, val, pat: str):
        raise Abstain(f"{self.name}: GLOB not modeled")

    def pattern_operand_ok(self, node, col_of) -> None:
        raise Abstain(f"{self.name}: pattern operand not modeled", kind="class")

    # --------------------------------------------------------------- keys
    def rowid_names(self) -> tuple:
        return ()

    def rowid_col(self) -> Col | None:
        return None

    def prepare_metas(self, trees, metas: dict) -> None:
        """Adjust the tables' admissible-state model to what the statements compare (SQLite: real
        promotion)."""


    def default_value(self, raw) -> tuple[bool, object]:
        """(known, python value) of a catalog DEFAULT."""
        return False, None

    def store_norm(self, col: Col, v):
        """A python literal as `col` would store it (INSERT tier)."""
        raise Abstain(f"{self.name}: stored form not modeled")

    def stored_pair(self, col: Col, v):
        """(storage class, value) as stored in `col`, or abstain."""
        raise Abstain(f"{self.name}: stored identity not modeled")

    def lookup_literal_equal(self, col, value, null, stored):
        """Symbolic lookup value == a concrete (class, value)?"""
        raise Abstain(f"{self.name}: lookup versus stored literal not modeled")

    def automatic_key_columns(self, shape, row) -> frozenset[str] | None:
        """Columns that get an auto-allocated key for this row; None if unknown."""
        return None

    def automatic_key_count(self, shape, rows) -> int | None:
        """How many rows get an allocated key; None if not modeled. The INSERT tier has to keep their
        order, and program comparison abstains if later steps depend on those keys."""
        return None

    def class_mismatch_write(self, col: Col, impl_value, ref_value) -> bool:
        """Candidate's literal gets stored in a class no value of the request's literal can equal
        (-> unfaithful at the IR level)."""
        return False

    # -------------------------------------------- exact (mixed-type) model
    def exact_var(self, tag: str, lc: str, col: Col):
        """(value, null, constraints) of a column under the exact model."""
        raise Abstain(f"{self.name}: no exact value model")

    def exact_pred(self, node, env):
        raise Abstain(f"{self.name}: no exact value model")

    def exact_store(self, col: Col, rhs, env):
        raise Abstain(f"{self.name}: no exact value model")

    def exact_instance_ok(self, db, metas: dict, dyn: dict) -> bool:
        """Does the stored data fit the exact model in the columns `dyn` (table -> names) puts under it?"""
        return False

    def initial_exact(self, trees, metas: dict) -> dict:
        """Columns (table -> names) under the exact model from the start."""
        return {}

    def exact_axioms(self, env, proof: bool = False) -> list:
        """Definitions to assert in a full-space check: only what a proof needs (`proof=True`), or all of
        them, which a full-space witness must satisfy."""
        return []

    def witness_spaces(self, env) -> list:
        """Cheaper sub-spaces (constraint lists) to search for a witness before the full space. Each
        must be a subset of the admissible states."""
        return []

    def render(self, model_value) -> str:
        """A witness value as text (the core handles NULL)."""
        return str(model_value)


# ===================================================================== Postgres


_PG_INT = ("INT", "SERIAL")
_PG_REAL = ("REAL", "FLOAT", "DOUBLE", "NUMERIC", "DECIMAL", "MONEY")
_PG_TEXT = ("CHAR", "TEXT", "CLOB")       # also hits VARCHAR / CHARACTER VARYING


class PostgresDialect(Dialect):
    """Skeleton. Postgres is statically typed, so the typed fast path is the whole model.

    - modeled: int / numeric / text / bool columns; `int_col = '5'` coerces; `int_col = 'abc'` and
      `text_col = 5` are statement errors; int division truncates; case-sensitive LIKE; one-type COALESCE
    - abstains: text order (collation), CAST, GLOB, rowid, mixed-type functions, INSERT stored forms
    - `catalog`: a dialect that reads the DDL. There's no live Postgres reader; tests pass the SQLite one."""

    name = "postgres"
    parser = "postgres"
    nulls_smallest = False              # NULLs last under ASC

    def __init__(self, catalog: Dialect | None = None):
        self.catalog = catalog

    # catalog: delegated, types re-derived from the declared type
    def load_shape(self, db, table):
        if self.catalog is None:
            raise Abstain("postgres: no catalog reader")
        shape = self.catalog.load_shape(db, table)
        if shape is None:
            return None
        return {lc: self._retype(c) for lc, c in shape.items()}

    def load_table_meta(self, db, table, fk_neutral: bool = False, no_insert: bool = False,
                        assigned_keys: bool = False):
        if self.catalog is None:
            raise Abstain("postgres: no catalog reader")
        m = self.catalog.load_table_meta(db, table)       # no flags: fk_neutral_write is always False here
        if m is None:
            return None
        m.shape = {lc: self._retype(c) for lc, c in m.shape.items()}
        m.rowid = False                  # no stable implicit row id
        m.ipk = None                     # serial / identity keys (nextval()) aren't modeled
        return m

    def _retype(self, c: Col) -> Col:
        decl = getattr(c, "decl", None) or ""
        c.sort, c.affinity = self.column_sort(decl), self.type_class(decl)
        c.rowid_alias = False
        return c

    def has_triggers(self, db, tables) -> bool:
        return True if self.catalog is None else self.catalog.has_triggers(db, tables)

    def instance_violations(self, db, metas):
        out = self.catalog.instance_violations(db, metas) if self.catalog else super().instance_violations(db, metas)
        return dict(out, unmodeled=out.get("unmodeled", False))

    def type_class(self, decl):
        t = (decl or "").upper()
        if "BOOL" in t:
            return "BOOLEAN"
        if any(k in t for k in _PG_INT):
            return "INTEGER"
        if any(k in t for k in _PG_REAL):
            return "REAL"
        if any(k in t for k in _PG_TEXT):
            return "TEXT"
        return "OTHER"

    def column_sort(self, decl):
        return {"INTEGER": "int", "REAL": "real", "TEXT": "str", "BOOLEAN": "bool"}.get(self.type_class(decl), "str")

    def literal(self, node, hint):
        if node.is_string:
            s = node.this
            if hint == "num":
                raise StatementError(f"text literal {s!r} in arithmetic")
            if hint in ("int", "bool"):
                try:
                    return z3.IntVal(int(s.strip())), z3.BoolVal(False)
                except ValueError:
                    raise StatementError(f"invalid input syntax for integer: {s!r}")
            if hint == "real":
                try:
                    return z3.RealVal(s.strip()), z3.BoolVal(False)
                except (z3.Z3Exception, ValueError):
                    raise StatementError(f"invalid input syntax for numeric: {s!r}")
            return string_val(s), z3.BoolVal(False)
        txt = node.this
        if hint == "str":
            raise StatementError("operator does not exist: text = numeric")
        if "." in txt or "e" in txt.lower() or hint == "real":
            if hint in ("int", "bool") and float(txt) != int(float(txt)):
                return z3.RealVal(txt), z3.BoolVal(False)      # int promoted to numeric
            return z3.RealVal(txt), z3.BoolVal(False)
        return z3.IntVal(int(txt)), z3.BoolVal(False)

    def div_class(self, col):
        return {"INTEGER": "int", "REAL": "real"}.get(col.affinity, "other")

    def int_div(self, a, b):
        from specdb.symbolic.solver import trunc_div
        return trunc_div(a, b)

    def fn_sort(self, node, col_of):
        from specdb.symbolic.solver import fn_args, strip_parens
        for a in fn_args(strip_parens(node)):
            a = strip_parens(a)
            if isinstance(a, exp.Column):
                c = col_of(a)
                if c is None:
                    raise Abstain(f"unknown column {a.sql()}")
                return c.sort
        return None

    def check_operands(self, a, b, col_of):
        return None

    def lower_fn(self, node, lower, col_of, collated, hint="real"):
        """COALESCE / NULLIF over one sort; literals are typed against it, so `COALESCE(int_col, '')`
        is a statement error."""
        from specdb.symbolic.solver import FN_OK, coalesce_fold, fn_args, nullif_value, strip_parens
        node = strip_parens(node)
        if not node.meta.get(FN_OK):
            raise Abstain("unverified function call")
        s = self.fn_sort(node, col_of) or hint
        vals = []
        for a in fn_args(node):
            b = strip_parens(a)
            if isinstance(b, exp.Null):
                vals.append(None)
                continue
            vals.append(lower(b, s))
        sorts = {v.sort() for v, _ in (x for x in vals if x is not None)}
        if len(sorts) != 1:
            raise Abstain("COALESCE over several types")
        ph = {z3.StringSort(): string_val(""), z3.IntSort(): z3.IntVal(0),
              z3.RealSort(): z3.RealVal(0)}.get(next(iter(sorts)))
        if ph is None:
            raise Abstain("COALESCE of an unsupported type")
        vals = [x if x is not None else (ph, z3.BoolVal(True)) for x in vals]
        return nullif_value(vals) if isinstance(node, exp.Nullif) else coalesce_fold(vals)

    def mark_functions(self, sql, tree):
        from specdb.symbolic.solver import FN_OK
        if tree is None:
            return
        up = sql.upper()
        if "IFNULL" in up or "NVL" in up:
            return                        # not Postgres functions
        for c in tree.find_all(exp.Coalesce, exp.Nullif):
            c.meta[FN_OK] = True

    def like_fragment(self, val, pat):
        return pattern_match(val, _tokens(pat, "%", "_", fold=False))

    def like_match(self, val, pat, esc=None):
        if esc is not None:
            raise Abstain("postgres: LIKE ESCAPE not modeled")
        return pattern_match(val, _tokens(pat, "%", "_", fold=False))

    def pattern_operand_ok(self, node, col_of):
        from specdb.symbolic.solver import strip_parens
        node = strip_parens(node)
        if isinstance(node, exp.Column):
            c = col_of(node)
            if c is None or c.affinity != "TEXT":
                raise StatementError("LIKE on a non-text operand")

    def default_value(self, raw):
        return False, None


# ======================================================================= MySQL


class MySQLDialect(PostgresDialect):
    """Skeleton. MySQL has its own coercions ('abc' = 0 with a warning), a case- and trailing-space-
    insensitive default collation, and decimal `/`. So only numeric comparisons with numeric literals,
    NULL logic and `+ - *` are modeled; text compares, LIKE, coercion, `/`, CAST, COALESCE, GLOB, rowid
    and INSERT stored forms abstain."""

    name = "mysql"
    parser = "mysql"
    nulls_smallest = True

    def literal(self, node, hint):
        if node.is_string or hint == "str":
            raise Abstain("mysql: text comparison / coercion not modeled", kind="class")
        txt = node.this
        if "." in txt or "e" in txt.lower() or hint == "real":
            return z3.RealVal(txt), z3.BoolVal(False)
        return z3.IntVal(int(txt)), z3.BoolVal(False)

    def div_class(self, col):
        return "other"                    # `/` is decimal division, not modeled

    def lower_fn(self, node, lower, col_of, collated, hint="real"):
        raise Abstain("mysql: function typing not modeled", kind="class")

    def like_fragment(self, val, pat):
        raise Abstain("mysql: LIKE under the default collation not modeled")

    def like_match(self, val, pat, esc=None):
        raise Abstain("mysql: LIKE under the default collation not modeled")

    def pattern_operand_ok(self, node, col_of):
        raise Abstain("mysql: LIKE not modeled")

    def mark_functions(self, sql, tree):
        return None


def _tokens(pat: str, any_ch: str, one_ch: str, fold: bool) -> list[tuple]:
    """Wildcard pattern -> [("any",) | ("one",) | ("ch", c, fold)]."""
    if not all(0x20 <= ord(ch) < 0x7F for ch in pat):
        raise Abstain("non-ASCII pattern")
    return [("any",) if ch == any_ch else ("one",) if ch == one_ch else ("ch", ch, fold) for ch in pat]


# ==================================================================== selection


_DEFAULT: Dialect | None = None


def default_dialect() -> Dialect:
    """SQLite, used when no dialect is given (every DB here is a SQLite file)."""
    global _DEFAULT
    if _DEFAULT is None:
        from specdb.dialect.sqlite import SQLiteDialect
        _DEFAULT = SQLiteDialect()
    return _DEFAULT


def dialect_for(db) -> Dialect:
    """`postgres(ql)://` / `mysql://` URL -> that skeleton; a file path (or None) -> SQLite."""
    s = str(db or "")
    if s.startswith(("postgres://", "postgresql://")):
        return PostgresDialect()
    if s.startswith("mysql://"):
        return MySQLDialect()
    return default_dialect()


def resolve(dialect, db=None) -> Dialect:
    return dialect if dialect is not None else (dialect_for(db) if db is not None else default_dialect())


def identifier_key(name: str, dialect=None) -> str:
    """Identifier equality key under `dialect` (default SQLite)."""
    return resolve(dialect).identifier_key(name)
