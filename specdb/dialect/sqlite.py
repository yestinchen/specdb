"""SQLite dialect.

Two value models:
- typed fast path: one z3 sort per column from its affinity (`column_sort`), literals coerced to it
- exact model (sqlite_dyn.py): storage class + payload, with SQLite's affinity / comparison / CAST /
  arithmetic rules. Only used for columns where the fast path abstained with `kind="class"`.

`typing`: "typed" (default) binds an integer, character or numeric column to its declared class, like the
fast path; bool, date / time and untyped columns keep the storage classes SQLite allows them. "strict" lets
every column hold any class its affinity allows (BLOB excluded; a stored BLOB abstains). Diagnostics:
`scope="all"` puts every referenced column under the exact model up front; `exact=False` turns off the exact
model and the fast path's type checks.
"""
from __future__ import annotations

import os
import re
import sqlite3
from dataclasses import replace
from functools import lru_cache
from math import isfinite
from pathlib import Path

import sqlglot
import sqlglot.expressions as exp
from sqlglot.errors import TokenError, SqlglotError
from sqlglot.tokens import TokenType
import z3

from specdb.core.z3text import string_val

from specdb.dialect.base import NO_WRITE, Dialect
from specdb.symbolic.solver import (
    FN_OK, Abstain, Col, _num, coalesce_fold, fn_args, nullif_value, pattern_match,
    strip_parens, trunc_div,
)


def _identifier_key(name):
    return name.translate(str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz"))


def _fk_catalog(db: str) -> dict:
    """`_fk_catalog_at`, keyed on the file's mtime/size so edits invalidate the cache."""
    st = Path(db).stat()
    return _fk_catalog_at(db, st.st_mtime_ns, st.st_size)


@lru_cache(maxsize=256)
def _fk_catalog_at(db: str, mtime_ns: int, size: int) -> dict:
    """Per table: `children` (its FKs' child-key tuples), `referenced` (its columns other FKs point at;
    '*' if the FK names no column and there's no PK), `triggers` (events), and `malformed` (tables
    with a mismatched FK)."""
    quote = lambda s: '"' + s.replace('"', '""') + '"'
    children, referenced, triggers, malformed = {}, {}, {}, set()
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        pk = {_identifier_key(t): [r[1] for r in sorted(con.execute(f"PRAGMA table_info({quote(t)})"),
                                                        key=lambda r: r[5]) if r[5]] for t in tables}
        # an expression index (column name None) can't be an FK parent key
        unique = {_identifier_key(t): [set(map(_identifier_key, cols)) for cols in (
            [c[2] for c in con.execute(f"PRAGMA index_info({quote(i[1])})")]
            for i in con.execute(f"PRAGMA index_list({quote(t)})") if i[2] and not i[4]) if None not in cols]
                  for t in tables}
        for t in tables:
            fks = {}
            for r in con.execute(f"PRAGMA foreign_key_list({quote(t)})"):
                fks.setdefault(r[0], []).append(r)
            for rows in fks.values():
                parent = _identifier_key(rows[0][2])
                children.setdefault(_identifier_key(t), []).append(tuple(_identifier_key(r[3]) for r in rows))
                to = [r[4] for r in rows if r[4]] or pk.get(parent) or ["*"]
                referenced.setdefault(parent, set()).update(_identifier_key(c) for c in to)
                # parent key that's not the PK or a UNIQUE index (or no parent table) = "foreign key
                # mismatch": SQLite then rejects every INSERT/DELETE on the child, not just key writes
                key = {_identifier_key(c) for c in to}
                if parent not in pk or (key != {_identifier_key(c) for c in pk[parent]}
                                        and key not in unique[parent]):
                    malformed.add(_identifier_key(t))
        d = SQLiteDialect()
        for tbl, sql in con.execute("SELECT tbl_name, sql FROM sqlite_master WHERE type='trigger'"):
            triggers.setdefault(_identifier_key(tbl), set()).add(d._trigger_event(sql))
    finally:
        con.close()
    return {"children": {k: tuple(v) for k, v in children.items()}, "referenced": referenced, "triggers": triggers,
            "malformed": malformed}


class SQLiteDialect(Dialect):
    name = "sqlite"
    parser = "sqlite"
    nulls_smallest = True
    exact_model = True

    def __init__(self, typing: str | None = None, scope: str = "retry", exact: bool = True):
        # declared types bind by default -- integer, character and numeric
        # columns hold their declared class (bool, date / time and untyped columns keep SQLite's storage
        # rules, `sqlite_dyn.column_var`); SPECDB_SQLITE_TYPING=strict restores the former model
        typing = typing or os.environ.get("SPECDB_SQLITE_TYPING", "typed")
        assert typing in ("strict", "typed"), typing
        assert scope in ("retry", "all"), scope
        self.typing = typing
        self.scope = scope
        self.exact_model = exact

    # ================================================================ catalog
    def identifier_key(self, name):
        """SQLite folds ASCII letters only, quoted identifiers too."""
        return _identifier_key(name)

    def key_sql(self, node):
        tree = node.copy()
        for ident in tree.find_all(exp.Identifier):
            ident.set("this", self.identifier_key(ident.name))
            ident.set("quoted", False)
        return tree.sql(dialect=self.parser)

    def _ddl_facts(self, ddl, column_names):
        """(collations, has ON CONFLICT, has AUTOINCREMENT) from the DDL tokens.

        Tokens, not sqlglot's DDL parser: it doesn't handle ON CONFLICT, and tokens keep quoted
        text from matching keywords."""
        tokens = sqlglot.Dialect.get_or_raise(self.parser).tokenize(ddl or "")
        collations = {}
        column, depth = None, 0
        for i, token in enumerate(tokens):
            if token.token_type == TokenType.L_PAREN:
                depth += 1
                if depth == 1 and i + 1 < len(tokens):
                    column = self.identifier_key(tokens[i + 1].text)
            elif token.token_type == TokenType.R_PAREN:
                depth -= 1
            elif token.token_type == TokenType.COMMA and depth == 1:
                column = self.identifier_key(tokens[i + 1].text)
            elif token.token_type == TokenType.COLLATE and depth == 1 and column in column_names:
                collations[column] = tokens[i + 1].text.upper() != "BINARY"
        conflict = any(t.token_type == TokenType.ON and i + 2 < len(tokens)
                       and tokens[i + 1].token_type == TokenType.VAR
                       and tokens[i + 1].text.upper() == "CONFLICT"
                       and tokens[i + 2].text.upper() != "ABORT"
                       for i, t in enumerate(tokens))
        automatic = any(t.token_type == TokenType.AUTO_INCREMENT for t in tokens)
        return collations, conflict, automatic

    def _ddl_has_check(self, ddl) -> bool:
        """The table declares a CHECK constraint (column or table level). A missing
        declaration counts as one: the fact is unknown."""
        if not ddl:
            return True
        tokens = sqlglot.Dialect.get_or_raise(self.parser).tokenize(ddl)
        return any(t.text.upper() == "CHECK" and t.token_type != TokenType.STRING
                   and i + 1 < len(tokens) and tokens[i + 1].token_type == TokenType.L_PAREN
                   for i, t in enumerate(tokens))

    def _trigger_event(self, ddl):
        tokens = sqlglot.Dialect.get_or_raise(self.parser).tokenize(ddl or "")
        for t in tokens:
            if t.token_type in (TokenType.INSERT, TokenType.UPDATE, TokenType.DELETE):
                return t.text.lower()
            if t.token_type == TokenType.ON:
                break
        return "unknown"

    def sql_identity(self, reference, candidate, shape_for):
        """Same parsed statement, up to identifier case/quoting. No rewrites.

        Unknown columns -> False, since a double-quoted unknown name is a string in SQLite."""
        trees = []
        for sql in (reference, candidate):
            try:
                parsed = sqlglot.parse(sql, read=self.parser)
            except SqlglotError:
                return False
            if len(parsed) != 1 or parsed[0] is None:
                return False
            tree = parsed[0]
            shapes = [shape_for(t.name) for t in tree.find_all(exp.Table)]
            if not shapes or any(not shape for shape in shapes):
                return False
            if any(not any(self.identifier_key(c.name) in shape for shape in shapes)
                   for c in tree.find_all(exp.Column)):
                return False
            for ident in tree.find_all(exp.Identifier):
                ident.set("this", self.identifier_key(ident.name))
                ident.set("quoted", False)
            trees.append(tree)
        return trees[0] == trees[1]

    def load_shape(self, db, table):
        """Identifier key -> Col, from PRAGMAs. None if unreadable or no such table."""
        try:
            con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
            rows = con.execute(f'PRAGMA table_info("{table}")').fetchall()
            # table_info gives the writable columns only; generated ones are tracked separately since
            # they can differ even when the writable values agree
            xinfo = con.execute(f'PRAGMA table_xinfo("{table}")').fetchall()
            generated = tuple(self.identifier_key(r[1]) for r in xinfo if r[6] in (2, 3))
            trigger_events = tuple(self._trigger_event(sql) for (sql,) in con.execute(
                "SELECT sql FROM sqlite_master WHERE type='trigger' AND lower(tbl_name)=lower(?)", (table,)))
            ddl = con.execute("SELECT sql FROM sqlite_master WHERE type = 'table' AND lower(name) = lower(?)",
                              (table,)).fetchone()
            table_info = next((r for r in con.execute("PRAGMA table_list")
                               if self.identifier_key(r[1]) == self.identifier_key(table) and r[0] == "main"), None)
            without_rowid = bool(table_info and table_info[4])
            strict = bool(table_info and table_info[5])
            collations, conflict, automatic = self._ddl_facts(
                ddl[0] if ddl else None, {self.identifier_key(r[1]) for r in rows})
            # partial / expression indexes don't make column equalities unique, and a non-BINARY
            # index collation doesn't either (lookup_unique checks column collations itself)
            unique_keys = []
            indexes = con.execute(f'PRAGMA index_list("{table}")').fetchall()
            index_collate = False
            unique_partial = False
            for idx in indexes:
                index_info = con.execute(f'PRAGMA index_xinfo("{idx[1]}")').fetchall()
                index_collate |= bool(idx[2]) and any(r[5] and r[4].upper() != "BINARY" for r in index_info)
                # a UNIQUE index over part of the rows or over an expression
                unique_partial |= bool(idx[2]) and (bool(idx[4]) or any(r[5] and r[2] is None for r in index_info))
                if not idx[2] or idx[4]:
                    continue
                info = index_info
                key_cols = [r for r in info if r[5]]
                if key_cols and all(r[2] is not None and r[4].upper() == "BINARY" for r in key_cols):
                    unique_keys.append(tuple(self.identifier_key(r[2]) for r in key_cols))
            pk = tuple(self.identifier_key(r[1]) for r in sorted(rows, key=lambda r: r[5]) if r[5])
            foreign_keys = tuple((self.identifier_key(r[3]), self.identifier_key(r[2]), self.identifier_key((r[4] or "")))
                                 for r in con.execute(f'PRAGMA foreign_key_list("{table}")'))
            # only the rowid-alias INTEGER PK counts here (other PKs may carry an index collation).
            # A "pk" index means it's not an alias, e.g. inline INTEGER PRIMARY KEY DESC
            pk_integer = (not without_rowid and len(pk) == 1 and not any(idx[3] == "pk" for idx in indexes)
                          and any(r[5] and (r[2] or "").strip().upper() == "INTEGER" for r in rows))
            if pk and pk_integer:
                unique_keys.append(pk)
            # FK checks/actions can abort or touch tables not in the IR: guard children and parents
            fk_related = bool(foreign_keys) or any(
                self.identifier_key(r[2]) == self.identifier_key(table)
                for (name,) in con.execute("SELECT name FROM sqlite_master WHERE type='table'")
                for r in con.execute('PRAGMA foreign_key_list("' + name.replace('"', '""') + '")'))
            con.close()
            # facts fk_neutral reads
            cat, tkey = _fk_catalog(str(db)), self.identifier_key(table)
            fk_facts = dict(fk_referenced=tuple(sorted(cat["referenced"].get(tkey, ()))),
                            fk_children=cat["children"].get(tkey, ()),
                            fk_malformed=tkey in cat["malformed"],
                            fk_self=any(parent == tkey for _, parent, _ in foreign_keys))
        except sqlite3.Error:   # the name comes from candidate SQL; an unreadable catalog abstains
            return None
        if not rows:
            return None
        # column collations are guarded per column; a non-BINARY index needs conflict modeling
        unsafe = tuple(reason for reason, present in (
            ("strict_table", strict), ("collation", index_collate),
            ("generated_columns", bool(generated)), ("hidden_columns", any(r[6] == 1 for r in xinfo)),
            ("foreign_keys", fk_related), ("schema_conflict", conflict),
            ("autoincrement", automatic),
            ("unknown_table", not ddl or not ddl[0])) if present)
        triggered = bool(trigger_events) or self.has_triggers(db, [table])
        return {self.identifier_key(r[1]): Col(r[1], self.column_sort(r[2]), bool(r[3]) or bool(r[5] and pk_integer), self.type_class(r[2]),
                                  dflt=r[4], has_default=r[4] is not None, pk=bool(r[5]),
                                  rowid_alias=bool(r[5]) and pk_integer,
                                  triggered=triggered, collate=collations.get(self.identifier_key(r[1]), False), decl=r[2] or "",
                                  unique_keys=tuple(unique_keys), foreign_keys=foreign_keys,
                                  generated_columns=generated,
                                  insert_conflict=conflict, symbolic_unsafe=unsafe,
                                  hidden_rowid=not without_rowid and not pk_integer,
                                  trigger_events=trigger_events, strict=strict,
                                  check=self._ddl_has_check(ddl[0] if ddl else None),
                                  unique_partial=unique_partial, **fk_facts)
                for r in rows}

    def lookup_unique(self, shape, keys) -> bool:
        """A scalar SELECT gives NULL on no match and an arbitrary row on several, so only a whole PK /
        UNIQUE key makes it functional. Nullable UNIQUE keys are fine: `= NULL` matches nothing."""
        if not self.symbolic_schema_safe(shape):
            return False  # collation / storage classes not modeled
        columns = {self.identifier_key(c) for c, _ in keys}
        if any(shape[c].collate for c in columns):
            return False
        return any(set(key) <= columns for col in shape.values() for key in col.unique_keys)

    def insert_columns(self, shape):
        # table_info order, minus generated/hidden columns, same as positional VALUES
        return [c.name for c in shape.values()] if shape else None


    def fk_neutral(self, ir, shape) -> bool:
        """No FK check or action fires (statement_effects' rule, on the contract IR):
        - UPDATE writes no referenced key and no child-key column
        - DELETE on a table nothing references
        - INSERT / copy into a table with no FKs
        Malformed FKs and self-referencing tables stay guarded (a witness row may need a parent row in
        the same table)."""
        from specdb.contracts import ir as IR
        if isinstance(ir, IR.DeleteIR):
            return self.fk_neutral_write("delete", shape)
        if isinstance(ir, IR.UpdateIR):
            return self.fk_neutral_write("update", shape, {self.identifier_key(a.column) for a in ir.assignments})
        if isinstance(ir, (IR.InsertIR, IR.CopyIR)):
            return self.fk_neutral_write("insert", shape)
        return False

    def fk_neutral_write(self, op, shape, written=frozenset()) -> bool:
        """`fk_neutral` without an IR: op, target shape, and the columns an UPDATE writes (keys)."""
        if not shape:
            return False
        col = next(iter(shape.values()))
        if col.fk_self:
            return False
        referenced = set(col.fk_referenced)
        if op == "delete":
            return not referenced and not col.fk_malformed
        if op == "update":
            written = set(written)
            if written & referenced or (written and "*" in referenced):
                return False
            return not any(written & set(key) for key in col.fk_children)
        if op == "insert":
            return not col.fk_children and not col.fk_malformed
        return False

    def statement_schema_safe(self, ir, shape, equal_rows: bool = False):
        from specdb.contracts import ir as IR
        if not shape:
            return False
        if isinstance(ir, (IR.UpdateIR, IR.DeleteIR)):
            # AUTOINCREMENT only matters for INSERT (sqlite_sequence only moves then); an UPDATE of
            # the key column is refused by the key rule anyway
            return not any(c.triggered or set(c.symbolic_unsafe) - {"autoincrement"} for c in shape.values())
        if not isinstance(ir, IR.InsertIR):
            return self.symbolic_schema_safe(shape)
        for col in shape.values():
            # an INSERT into a parent can't fire FK actions; a child still needs the identity proof
            allowed = {"strict_table"}
            if not col.foreign_keys:
                allowed.add("foreign_keys")
            if equal_rows:
                # the same stored rows pass or fail the same foreign-key checks and
                # leave the same AUTOINCREMENT state (the largest key the table ever held)
                allowed |= {"foreign_keys", "autoincrement"}
            if set(col.symbolic_unsafe) - allowed:
                return False
            if col.triggered and (not col.trigger_events or
                                  any(e in ("insert", "unknown") for e in col.trigger_events)):
                return False
        return True

    def insert_pair_identity(self, reference, candidate, shape):
        """Same stored rows in the same order (defaults, affinity, STRICT applied) -> same FK checks,
        generated values, triggers, conflicts and sqlite_sequence. Abstains (False) on lookups,
        unknown defaults, hidden columns."""
        from specdb.contracts import ir as IR
        if not shape or not isinstance(reference, IR.InsertIR) or not isinstance(candidate, IR.InsertIR):
            return False
        if self.identifier_key(reference.table) != self.identifier_key(candidate.table):
            return False
        if any(set(c.symbolic_unsafe) & {"hidden_columns", "unknown_table"} for c in shape.values()):
            return False
        rows = []
        for ir in (reference, candidate):
            full = []
            for row in ir.rows:
                payload = {self.identifier_key(k): v for k, v in row.items()}
                if any(k not in shape for k in payload):
                    return False
                allocated = self.automatic_key_columns(shape, payload)
                if allocated is None:
                    return False
                values = []
                for key, col in shape.items():
                    if key in allocated:
                        values.append(("allocated",))
                        continue
                    if key in payload:
                        value = payload[key]
                        if not isinstance(value, (int, float, str, bool, type(None))):
                            return False
                    else:
                        known, value = self.default_value(col.dflt) if col.has_default else (True, None)
                        if not known:
                            return False
                    try:
                        values.append(self.stored_pair(col, value))
                    except Abstain:
                        return False
                full.append(tuple(values))
            rows.append(full)
        return rows[0] == rows[1]

    def row_model_safe(self, shape, columns=None):
        # a string var can't stand for INTEGER/REAL/BLOB values, and a 0/1 var can't stand for
        # BOOLEAN (really NUMERIC, any value)
        modeled = [c for name, c in (shape or {}).items() if columns is None or name in columns]
        return self.symbolic_schema_safe(shape) and all(
            c.affinity != "BLOB" and c.sort != "bool" and
            not c.collate and not (c.affinity == "NUMERIC" and c.sort == "str") for c in modeled)

    def lookup_model_safe(self, shape, column, keys):
        # no collation check: lookup_unique does the keys, and projecting a column doesn't compare it
        modeled = [shape[c] for c in {column, *(k for k, _ in keys)}]
        return self.symbolic_schema_safe(shape) and all(
            c.affinity != "BLOB" and c.sort != "bool" and
            not (c.affinity == "NUMERIC" and c.sort == "str") for c in modeled)

    def program_step_safe(self, ir, shape, source_shape=None, typing: bool = True):
        """`typing=False` skips the strict-typing rule at the end (caller uses the exact model)."""
        from specdb.contracts import ir as IR
        if not self.statement_schema_safe(ir, shape):
            return False
        if isinstance(ir, IR.CopyIR):
            # scan order isn't modeled and auto keys would expose it
            payload = dict(zip((self.identifier_key(c) for c in ir.columns), ir.values))
            if self.automatic_key_count(shape, [payload]) != 0 or not source_shape:
                return False
        if isinstance(ir, IR.InsertIR):
            return True  # INSERTs have their own comparator
        tree = self.parse(IR.render_sql(ir))
        # only collated columns read in WHERE matter
        read_shape = source_shape if isinstance(ir, IR.CopyIR) else shape
        predicates = list(tree.find_all(exp.Where))
        if any(read_shape.get(self.identifier_key(c.name)) and read_shape[self.identifier_key(c.name)].collate
               for where in predicates for c in where.find_all(exp.Column)):
            return False
        if isinstance(ir, IR.UpdateIR):
            written = {self.identifier_key(a.column) for a in ir.assignments}
            keys = {c for col in shape.values() for key in col.unique_keys for c in key}
            keys |= {c for c, col in shape.items() if col.pk}
            preserved = {self.identifier_key(a.column) for a in ir.assignments
                         if isinstance(a.expr, IR.ValueExpr) and a.expr.kind == "column"
                         and self.identifier_key(a.expr.column) == self.identifier_key(a.column)}
            if (written & keys) - preserved:
                return False  # intermediate uniqueness errors aren't row-local
        # INTEGER affinity can still hold REAL/TEXT, so an Int var can't certify range rewrites or
        # arithmetic on it. Rowid aliases really are ints; "typed" mode skips this on purpose
        if typing and self.typing == "strict":
            if isinstance(ir, IR.CopyIR):
                select = tree.expression
                reads = [select.args.get("where")]
                reads += [e for e in select.expressions if not isinstance(e, exp.Column)]
                read_shape = source_shape
            else:
                reads = [tree.args.get("where")]
                read_shape = shape
            if isinstance(tree, exp.Update):
                reads += [eq.expression for eq in tree.expressions if isinstance(eq, exp.EQ)]
            if any(self.identifier_key(c.name) in read_shape and read_shape[self.identifier_key(c.name)].affinity == "INTEGER"
                   and not read_shape[self.identifier_key(c.name)].rowid_alias
                   for node in reads if node is not None for c in node.find_all(exp.Column)
                   if isinstance(ir, IR.CopyIR) or c.find_ancestor(exp.Select) is None):
                return False
        return True

    def plain_insert(self, tree):
        # OR IGNORE can insert fewer rows, REPLACE / UPSERT can change old ones: InsertIR has neither
        return isinstance(tree, exp.Insert) and not any(
            tree.args.get(k) for k in ("alternative", "conflict", "ignore", "overwrite", "returning"))

    def foreign_keys(self, shape):
        return next(iter(shape.values())).foreign_keys if shape else ()

    def load_table_meta(self, db, table, fk_neutral: bool = False, no_insert: bool = False,
                        assigned_keys: bool = False):
        """TableMeta (shape, unique keys, defaults, FKs) from PRAGMAs. None if unreadable/absent or the
        shape isn't safe.

        `fk_neutral`: caller showed no write fires an FK (`fk_neutral_write`), so drop the FK guard
        (like `fk_neutral_shapes` for the IR checks). `no_insert`: no INSERT, so drop AUTOINCREMENT.
        `assigned_keys`: the caller models AUTOINCREMENT key allocation (`TableMeta.autoincrement`), so that
        guard is dropped too."""
        from specdb.symbolic.bounded import TableMeta
        try:
            con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
            rows = con.execute(f'PRAGMA table_info("{table}")').fetchall()
            idx = con.execute(f'PRAGMA index_list("{table}")').fetchall()
            uniques: list[list[str]] = []
            for i in idx:
                # (seq, name, unique, origin, partial)
                if i[2]:
                    cols = [self.identifier_key(c[2]) for c in
                            con.execute(f'PRAGMA index_info("{i[1]}")').fetchall()
                            if c[2] is not None]
                    if cols:
                        uniques.append(cols)
            fk_rows = con.execute(f'PRAGMA foreign_key_list("{table}")').fetchall()
            ddl = con.execute("SELECT sql FROM sqlite_master WHERE type = 'table' AND lower(name) = lower(?)",
                              (table,)).fetchone()
            table_info = next((r for r in con.execute("PRAGMA table_list")
                               if self.identifier_key(r[1]) == self.identifier_key(table) and r[0] == "main"), None)
            without_rowid = bool(table_info and table_info[4])
            collations, _, _ = self._ddl_facts(ddl[0] if ddl else None,
                                             {self.identifier_key(r[1]) for r in rows})
            has_collate = any(collations.values())
            con.close()
        except sqlite3.Error:   # the name comes from candidate SQL; an unreadable catalog abstains
            return None
        if not rows:
            return None
        # rows: (cid, name, type, notnull, dflt_value, pk)
        shape = self.load_shape(db, table)
        autoincrement = bool(shape) and any("autoincrement" in c.symbolic_unsafe for c in shape.values())
        drop = ({"foreign_keys"} if fk_neutral else set()) | ({"autoincrement"} if no_insert or assigned_keys else set())
        if drop and shape:
            shape = {k: (replace(c, symbolic_unsafe=tuple(r for r in c.symbolic_unsafe if r not in drop))
                         if drop & set(c.symbolic_unsafe) else c) for k, c in shape.items()}
        if not self.symbolic_schema_safe(shape):
            return None
        order, defaults = [], {}
        pk_cols = []
        for r in rows:
            lc = self.identifier_key(r[1])
            order.append(lc)
            if r[4] is not None:
                defaults[lc] = str(r[4])
            if r[5] > 0:
                pk_cols.append((r[5], lc, str(r[2] or "")))
        if pk_cols:
            uniques.append([lc for _, lc, _ in sorted(pk_cols)])
        # a non-alias PK can hold NULL (SQLite quirk), so no NOT NULL is assumed for it. Only the rowid
        # alias auto-assigns a key for an omitted/NULL INSERT value
        ipk = None
        if len(pk_cols) == 1 and shape[pk_cols[0][1]].rowid_alias:
            ipk = pk_cols[0][1]
        by_id: dict = {}
        for r in fk_rows:  # (id, seq, table, from, to, on_update, on_delete, match)
            by_id.setdefault(r[0], []).append(r)
        fks = []
        for rs in by_id.values():
            rs.sort(key=lambda r: r[1])
            pcols = [r[4] for r in rs]
            if any(pc is None for pc in pcols):   # implicit reference to the parent PK
                pcols = None
            fks.append(([self.identifier_key(r[3]) for r in rs], self.identifier_key(rs[0][2]),
                        [self.identifier_key(pc) for pc in pcols] if pcols else None))
        return TableMeta(self.identifier_key(table), shape, order, uniques, defaults, ipk, fks,
                         rowid=(ipk is None and not without_rowid),
                         collate=has_collate, autoincrement=autoincrement)

    def foreign_key_match(self, child, parent):
        """SQLite applies the parent column's affinity to the child value before comparing.
        Same sort (or integer / real): the same value. A text against an integer column, in
        either direction: the text is the integer's canonical decimal form -- exact for a TEXT
        parent (an integer child value is converted to exactly that text), an under-approximation
        for an INTEGER parent (which also accepts e.g. '09' or ' 9')."""
        from specdb.symbolic.solver import same_value
        cs, ps = child.sort(), parent.sort()
        if {cs, ps} == {z3.StringSort(), z3.IntSort()}:
            text, number = (child, parent) if cs == z3.StringSort() else (parent, child)
            canonical = z3.If(number >= 0, z3.IntToStr(number),
                              z3.Concat(z3.StringVal("-"), z3.IntToStr(-number)))
            return text == canonical
        return same_value(child, parent)

    def omitted_is_null(self, db, table) -> frozenset[str] | None:
        """Columns with no default (or DEFAULT NULL), plus the rowid alias (allocates a key for NULL or
        omitted alike). Generated columns are never included: they take no INSERT value."""
        shape = self.load_shape(db, table)
        if not shape:
            return None
        generated = set(next(iter(shape.values())).generated_columns)
        return frozenset(k for k, c in shape.items() if k not in generated and (
            c.rowid_alias or c.dflt is None or str(c.dflt).strip().upper() == "NULL"))

    def witness_value(self, model_value) -> tuple:
        """Exact-model values are tagged I / R / T; plain sorts go to the base."""
        from specdb.dialect import sqlite_dyn as D
        if model_value.sort() == D.SV:
            tag = model_value.decl().name()
            inner = model_value.arg(0)
            if tag == "T":
                return super().witness_value(inner)[0], "text"
            v, _ = super().witness_value(inner)
            return v, ("integer" if tag == "I" else "real")
        return super().witness_value(model_value)

    def column_domain(self, col, consts) -> list[tuple]:
        """Numbers from the number pool, texts from the literals plus a few edge texts; only the
        column's sort, and only values SQLite keeps in that class under the declared type (e.g. no
        '5' for a numeric column, it'd become 5). At most 24."""
        from specdb.dialect import sqlite_dyn as D
        key = (col.decl or "", col.sort, tuple(consts))
        if key in _DOMAIN_CACHE:
            return _DOMAIN_CACHE[key]
        ints, reals = D._number_pool(consts)
        texts = ["", "a", "b", "A"]
        for is_str, txt in consts:
            texts.append(txt if is_str else str(txt))
        for w in ints[:12]:
            texts.append(str(w))
        cands = []
        if col.sort in ("int", "bool"):
            cands = [(k, "integer") for k in ints if col.sort != "bool" or k in (0, 1)]
        elif col.sort == "real":
            cands = [(k, "integer") for k in ints] + [(x, "real") for x in reals]
        else:
            cands = [(t, "text") for t in dict.fromkeys(texts)]
        out = [c for c in cands if _stored_class(col.decl or "", *c)]
        _DOMAIN_CACHE[key] = out[:24]
        return _DOMAIN_CACHE[key]

    def storage_mismatches(self, meta, rows) -> list[tuple]:
        """Insert each witness row into a scratch table with the same declared types (no constraints,
        those are modeled) and compare typeof() with the assumed class. INTEGER and REAL count as one
        family: an integral REAL can be stored as INTEGER and compares equal."""
        from fractions import Fraction
        cols = [lc for lc in meta.order if lc in meta.shape] or list(meta.shape)
        fam = {"integer": "number", "real": "number", "text": "text", "blob": "blob", "null": "null"}
        ddl = ", ".join('"' + lc.replace('"', '""') + '" ' + (meta.shape[lc].decl or "") for lc in cols)
        bad = []
        con = sqlite3.connect(":memory:")
        try:
            con.execute(f"CREATE TABLE w ({ddl})")
            for ref, row in rows:
                vals = []
                for lc in cols:
                    v, _cls = row.get(lc, (None, "null"))
                    vals.append(float(v) if isinstance(v, Fraction) else v)
                con.execute("DELETE FROM w")
                con.execute(f"INSERT INTO w VALUES ({', '.join('?' for _ in cols)})", vals)
                got = con.execute("SELECT " + ", ".join('typeof("' + lc.replace('"', '""') + '")' for lc in cols)
                                  + " FROM w").fetchone()
                for lc, g in zip(cols, got):
                    want = row.get(lc, (None, "null"))[1]
                    if want in fam and fam[g] != fam[want]:
                        bad.append((ref, lc))
        finally:
            con.close()
        return bad

    def statement_compiles(self, db, sql: str) -> bool | None:
        """EXPLAIN on a read-only connection (nothing runs): syntax errors and unknown tables/columns
        fail. Several statements or an unopenable DB -> None."""
        try:
            con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        except sqlite3.Error:
            return None
        try:
            con.execute("EXPLAIN " + sql).fetchall()
            return True
        except sqlite3.OperationalError as e:
            return None if "unable to open" in str(e) or "locked" in str(e) else False
        except (sqlite3.Warning, sqlite3.ProgrammingError):   # more than one statement
            return None
        finally:
            con.close()

    def schema_names(self, db, table) -> tuple[str, dict[str, str]] | None:
        """Declared spelling of `table` and its columns, by identifier key."""
        shape = self.load_shape(db, table)
        if not shape:
            return None
        try:
            con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
            try:
                row = con.execute("SELECT name FROM sqlite_master WHERE type='table' AND lower(name)=lower(?)",
                                  (str(table),)).fetchone()
            finally:
                con.close()
        except sqlite3.Error:   # the name comes from model output; unreadable: keep the spelling
            return None
        return (row[0] if row else str(table)), {k: c.name for k, c in shape.items()}

    def has_check(self, db, table) -> bool:
        """Any column of `table` carries the DDL's CHECK fact (`_ddl_has_check`); an unreadable
        table counts as having one."""
        shape = self.load_shape(db, table)
        return not shape or any(c.check for c in shape.values())

    def has_triggers(self, db, tables) -> bool:
        """Any trigger on `tables` or on tables an FK action (non-NO ACTION) can reach. Fails closed."""
        try:
            con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
            try:
                affected = {self.identifier_key(t) for t in tables}
                edges = [(self.identifier_key(r[2]), self.identifier_key(name))
                         for (name,) in con.execute("SELECT name FROM sqlite_master WHERE type='table'")
                         for r in con.execute('PRAGMA foreign_key_list("' + name.replace('"', '""') + '")')
                         if r[5].upper() != "NO ACTION" or r[6].upper() != "NO ACTION"]
                while True:
                    more = {child for parent, child in edges if parent in affected} - affected
                    if not more:
                        break
                    affected |= more
                for t in affected:
                    if con.execute("SELECT 1 FROM sqlite_master WHERE type = 'trigger' AND lower(tbl_name) = lower(?)",
                                   (t,)).fetchone():
                        return True
            finally:
                con.close()
        except sqlite3.Error:   # unreadable catalog: fail closed (abstain)
            return True
        return False

    # ------------------------------------------------- row-locality facts
    _AGGREGATE = {"count", "sum", "total", "avg", "group_concat", "string_agg", "groupconcat"}
    _NONDETERMINISTIC = {"random", "randomblob", "rand", "changes", "total_changes", "last_insert_rowid"}
    _CLOCK = {"date", "time", "datetime", "julianday", "unixepoch", "strftime", "timediff"}
    # deterministic scalars: SQLite spelling (Anonymous) or the lowercased sqlglot node name
    _SCALAR = {"abs", "coalesce", "ifnull", "nullif", "iif", "if", "case", "cast", "trycast", "replace", "trim",
               "ltrim", "rtrim", "lower", "upper", "length", "octet_length", "substr", "substring", "instr",
               "strposition", "round", "sign", "hex", "unhex", "unicode", "char", "chr", "quote", "typeof",
               "printf", "format", "likely", "unlikely", "likelihood", "glob", "like", "concat", "concatws",
               "ceil", "ceiling", "floor", "ln", "log", "log2", "log10", "exp", "pow", "power", "sqrt", "mod",
               "trunc", "pi", "sin", "cos", "tan", "radians", "degrees"}


    def statement_effects(self, db, tree):
        """FKs are on (configure_execution). A child key is checked only if written with no NULL part
        (MATCH SIMPLE); a parent only when a referenced column is written or the row deleted."""
        cat = _fk_catalog(str(db))
        target = tree.this.this if isinstance(tree.this, exp.Schema) else tree.this
        table = self.identifier_key(target.name)
        op = type(tree).__name__.lower()
        out = set()
        if cat["triggers"].get(table, set()) & {op, "unknown"}:
            out.add("trigger")
        if table in cat["malformed"] and op in ("insert", "delete"):
            out.add("fk_malformed")
        referenced = cat["referenced"].get(table, set())
        children = cat["children"].get(table, ())
        if isinstance(tree, exp.Delete):
            if referenced:
                out.add("fk_action")
        elif isinstance(tree, exp.Update):
            written = {self.identifier_key(eq.this.name) for eq in tree.expressions if isinstance(eq, exp.EQ)}
            if written & referenced or (written and "*" in referenced):
                out.add("fk_action")
            if any(written & set(cols) for cols in children):
                out.add("fk_check")
        elif children and self._insert_sets_child_key(db, tree, target.name, children):
            out.add("fk_check")
        return frozenset(out)

    def _insert_sets_child_key(self, db, tree, table, children) -> bool:
        from specdb.symbolic.solver import load_shape
        shape = load_shape(db, table, self) or {}
        if isinstance(tree.this, exp.Schema):
            cols = [self.identifier_key(c.name) for c in tree.this.expressions]
        else:
            cols = [self.identifier_key(c) for c in (self.insert_columns(shape) or [])]

        def null_default(c):
            col = shape.get(c)
            return col is None or col.dflt is None or str(col.dflt).strip().upper() == "NULL"

        src = tree.expression
        if not isinstance(src, exp.Values):
            # INSERT ... SELECT: key values aren't constants
            return any(all(c in cols or not null_default(c) for c in key) for key in children)
        for row in src.expressions:
            values = dict(zip(cols, row.expressions if isinstance(row, exp.Tuple) else [row]))
            for key in children:
                if not any(isinstance(values[c], exp.Null) if c in values else null_default(c) for c in key):
                    return True
        return False

    def configure_execution(self, con):
        # run FK checks and CASCADE / SET NULL for real instead of leaving them off
        con.execute("PRAGMA foreign_keys=ON")

    def execution_tables(self, con):
        # sqlite_sequence survives DELETE and decides future keys
        return {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table' "
                                          "AND (name NOT LIKE 'sqlite_%' OR name='sqlite_sequence')")}

    def execution_rows(self, con, table, columns=None):
        quote = lambda s: '"' + s.replace('"', '""') + '"'
        info = con.execute(f"PRAGMA table_xinfo({quote(table)})").fetchall()
        names = {self.identifier_key(r[1]) for r in info}
        selected = [quote(r[1]) for r in info if r[6] != 1 and
                    (columns is None or self.identifier_key(r[1]) in {self.identifier_key(c) for c in columns})]
        catalog = next((r for r in con.execute("PRAGMA table_list") if r[1] == table and r[0] == "main"), None)
        pk_index = any(r[3] == "pk" for r in con.execute(f"PRAGMA index_list({quote(table)})"))
        alias = (sum(bool(r[5]) for r in info) == 1 and not pk_index and
                 any(r[5] and r[2].upper() == "INTEGER" for r in info))
        if catalog and catalog[2] == "table" and not catalog[4] and not alias and table != "sqlite_sequence":
            hidden = next((n for n in self.rowid_names() if n not in names), None)
            if hidden:
                selected.insert(0, quote(hidden))
        return con.execute(f"SELECT {', '.join(selected) if selected else '*'} FROM {quote(table)}").fetchall()

    def instance_violations(self, db, metas: dict) -> dict:
        """`pk_null`: a non-alias PK column holds NULL. `fk`: a row breaks an FK whose parent is in
        `metas` (foreign_key_check). Read errors count as violations."""
        out = {"pk_null": False, "fk": False}
        try:
            con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        except sqlite3.Error:
            return {"pk_null": True, "fk": True}
        try:
            for name, m in metas.items():
                info = con.execute(f'PRAGMA table_info("{name}")').fetchall()
                pks = [r[1] for r in info if r[5]]
                if pks and not m.ipk:
                    cond = " OR ".join(f'"{c}" IS NULL' for c in pks)
                    if con.execute(f'SELECT 1 FROM "{name}" WHERE {cond} LIMIT 1').fetchone():
                        out["pk_null"] = True
                if not out["fk"] and any(ptab in metas for _, ptab, _ in m.fks):
                    for row in con.execute(f'PRAGMA foreign_key_check("{name}")').fetchall():
                        if self.identifier_key(str(row[2])) in metas:
                            out["fk"] = True
                            break
        except sqlite3.Error:   # e.g. "foreign key mismatch" on an external DB's FK declaration
            out = {"pk_null": True, "fk": True}
        finally:
            con.close()
        return out

    def exact_instance_ok(self, db, metas: dict, dyn: dict) -> bool:
        """False if a column under the exact model holds a BLOB (the model has no BLOBs)."""
        try:
            con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        except sqlite3.Error:
            return False
        try:
            for t, cols in dyn.items():
                m = metas.get(t)
                for lc in cols:
                    if m is None or lc not in m.shape:
                        continue
                    name = m.shape[lc].name
                    if con.execute(f'SELECT 1 FROM "{t}" WHERE typeof("{name}") = \'blob\' LIMIT 1').fetchone():
                        return False
        except sqlite3.Error:
            return False
        finally:
            con.close()
        return True

    # ================================================================ parsing
    def preprocess(self, sql: str) -> str:
        return sqlite_is_rewrite(sql)

    def mark_functions(self, sql: str, tree) -> None:
        """sqlglot parses COALESCE and IFNULL (and other spellings) to one `Coalesce` node, so it can't
        tell `IFNULL(a, b, c)` (an error in SQLite) from `COALESCE(a, b, c)`. So check the tokens:
        mark the nodes only if the COALESCE/IFNULL (NULLIF) call counts match, each COALESCE has
        >= 2 args, and with any IFNULL every node has exactly 2."""
        if tree is None:
            return
        co = list(tree.find_all(exp.Coalesce))
        nf = list(tree.find_all(exp.Nullif))
        if not co and not nf:
            return
        from sqlglot.dialects.sqlite import SQLite
        from sqlglot.tokens import TokenType
        try:
            toks = SQLite().tokenize(sql)
        except TokenError:   # untokenizable text: leave the nodes unmarked (they abstain)
            return
        names = [t.text.upper() for t, nxt in zip(toks, toks[1:])
                 if nxt.token_type == TokenType.L_PAREN and t.token_type != TokenType.STRING]
        n_co = sum(x in ("COALESCE", "IFNULL") for x in names)
        if n_co == len(co) and all(len(c.expressions) >= 1 for c in co) \
                and ("IFNULL" not in names or all(len(c.expressions) == 1 for c in co)):
            for c in co:
                c.meta[FN_OK] = True
        if names.count("NULLIF") == len(nf):
            for c in nf:
                c.meta[FN_OK] = True

    # ============================================================ value model
    def column_sort(self, decl: str) -> str:
        a = (decl or "").upper()
        if "INT" in a:
            return "int"
        if any(k in a for k in ("CHAR", "CLOB", "TEXT")):
            return "str"
        if any(k in a for k in ("REAL", "FLOA", "DOUB")):
            return "real"
        if "BOOL" in a:
            return "bool"
        if "NUM" in a or "DEC" in a:
            return "real"
        return "str"  # BLOB / unknown: opaque string

    def type_class(self, decl: str) -> str:
        """Column affinity, rules in SQLite's order. Separate from `column_sort`: a NUMERIC column can hold
        an int or a real, so its division depends on the value (abstain), unlike INTEGER."""
        t = (decl or "").upper()
        if "INT" in t:
            return "INTEGER"
        if any(k in t for k in ("CHAR", "CLOB", "TEXT")):
            return "TEXT"
        if "BLOB" in t or not t:
            return "BLOB"
        if any(k in t for k in ("REAL", "FLOA", "DOUB")):
            return "REAL"
        return "NUMERIC"

    def literal(self, node: exp.Literal, sort: str):
        """(value, null=False) of a literal, coerced toward `sort` like affinity would, so `int_col = '5'`
        stays numeric."""
        if node.is_string:
            s = node.this
            if sort == "num":
                # text in arithmetic: SQLite converts it by prefix, leave that to the exact model
                raise Abstain(f"string literal {s!r} in arithmetic", kind="class")
            if sort in ("int", "real", "bool"):
                # ask SQLite how it stores it; Python's int/float accept '1_0' (SQLite keeps it as TEXT)
                # and lose precision on big integers
                decl = "REAL" if sort == "real" else "INTEGER"
                value = self.store_norm(Col("literal", sort, False, decl, decl=decl), s)
                if type(value) is int:
                    return (z3.RealVal(value) if sort == "real" else z3.IntVal(value)), z3.BoolVal(False)
                if type(value) is float and sort == "real" and isfinite(value):
                    return z3.RealVal(value), z3.BoolVal(False)
                raise Abstain(f"string literal {s!r} vs numeric column", kind="class")
            return string_val(s), z3.BoolVal(False)
        txt = node.this
        if sort == "str":
            # TEXT affinity renders the number; if that differs from the source ('2011.00', '1e3'),
            # leave it to the exact model
            if self.exact_model and number_text(txt) != str(txt):
                raise Abstain(f"numeric literal {txt!r} renders as {number_text(txt)!r}", kind="class")
            return string_val(str(txt)), z3.BoolVal(False)
        try:
            # "num" keeps the literal's own type (so int/int truncates); "real" forces real
            if sort == "real" or ("." in txt or "e" in txt.lower()):
                val = float(txt)
                if sort in ("int", "bool"):
                    # non-integral literal vs an INTEGER column: the column may really hold reals, so
                    # an Int var would make the proof vacuous. '5.0' is fine, anything else abstains
                    if val != int(val):
                        raise Abstain(f"non-integral literal {txt!r} vs {sort} column", kind="class")
                    return z3.IntVal(int(val)), z3.BoolVal(False)
                return z3.RealVal(val), z3.BoolVal(False)
            return z3.IntVal(int(txt)), z3.BoolVal(False)
        except ValueError:
            raise Abstain(f"bad numeric literal {txt!r}")

    def div_class(self, col: Col) -> str:
        return {"INTEGER": "int", "REAL": "real",
                "NUMERIC": "ambiguous"}.get(col.affinity, "other")

    def int_div(self, a, b):
        """Integer division, truncating toward zero."""
        return trunc_div(a, b)

    def cast(self, node, v, n):
        """CAST on the typed path. Not the identity (that would equate `CAST(price * 1.1 AS INTEGER)` with
        `price * 1.1`): to INTEGER truncates toward zero, to REAL widens, text to TEXT is a no-op.
        Anything else (number <-> text, NUMERIC / DECIMAL, BLOB) abstains."""
        t = node.to.this if isinstance(node.to, exp.DataType) else None
        T = exp.DataType.Type
        ints = {T.INT, T.BIGINT, T.SMALLINT, T.TINYINT, T.MEDIUMINT}
        reals = {T.DOUBLE, T.FLOAT}
        texts = {T.TEXT, T.VARCHAR, T.CHAR, T.NVARCHAR, T.NCHAR}
        srt = v.sort()
        if t in ints and srt == z3.IntSort():
            return v, n
        if t in ints and srt == z3.RealSort():
            return z3.If(v >= 0, z3.ToInt(v), -z3.ToInt(-v)), n
        if t in reals and srt in (z3.IntSort(), z3.RealSort()):
            return _num(v), n
        if t in texts and srt == z3.StringSort():
            return v, n
        raise Abstain(f"CAST to {t} of a {srt} value", kind="class")

    # ============================== COALESCE / IFNULL / NULLIF
    # SQLite function semantics:
    #  - COALESCE = first non-NULL arg; IFNULL = COALESCE with exactly 2 args
    #  - NULLIF(a, b) is NULL if a is NULL or a = b with NO conversion (int never equals text), else a
    #  - function results have no affinity: `COALESCE(int_col, 0) = '5'` is false, `int_col = '5'`
    #    isn't. So literals next to / inside one must already match its class, else abstain
    #  - `COALESCE(text_col, '')` compares under BINARY, not the column's collation: any COLLATE abstains

    def fn_sort(self, node, col_of) -> str | None:
        """Sort of a COALESCE / NULLIF = sort of its first column argument (None if there's none)."""
        for a in fn_args(strip_parens(node)):
            a = strip_parens(a)
            if isinstance(a, exp.Column):
                c = col_of(a)
                if c is None:
                    raise Abstain(f"unknown column {a.sql()}")
                return c.sort
            if self.is_fn(a):
                s = self.fn_sort(a, col_of)
                if s is not None:
                    return s
        return None

    def check_operands(self, a, b, col_of) -> None:
        """Abstain (kind "class", the exact model decides) before comparing `a` and `b` when:
        - a function result faces a literal of the other class (no affinity, so no conversion)
        - a numeric literal faces a no-affinity column (the fast path reads that column as text)"""
        for fn, other in ((a, b), (b, a)):
            lit = _literal_of(other)
            if lit is None:
                continue
            fs = strip_parens(fn)
            if self.exact_model and isinstance(fs, exp.Column) and not lit.is_string:
                c = col_of(fs)
                if c is not None and c.sort == "str" and c.affinity != "TEXT":
                    raise Abstain("numeric literal against a column without affinity", kind="class")
            if not self.is_fn(fn):
                continue
            s = self.fn_sort(fn, col_of)
            if s is None:
                raise Abstain("literal opposite an argument-less-typed function", kind="class")
            if lit.is_string != (s == "str"):
                raise Abstain(f"literal class differs from the {s} result of {type(fs).__name__}",
                              kind="class")

    def lower_fn(self, node, lower, col_of, collated: bool, hint: str = "real"):
        """(value, null) of COALESCE / IFNULL / NULLIF. `lower(arg, hint)` lowers an arg in the caller's
        tier; `collated`: some involved table's DDL has a COLLATE."""
        node = strip_parens(node)
        if not node.meta.get(FN_OK):
            raise Abstain(f"unverified {type(node).__name__} call (argument count / spelling)")
        s = self.fn_sort(node, col_of)
        vals = []
        nulls = []                       # NULL args get a placeholder of the common sort
        for a in fn_args(node):
            b = strip_parens(a)
            if isinstance(b, exp.Null):
                nulls.append(len(vals))
                vals.append(None)
                continue
            lit = _literal_of(b)
            if lit is not None and lit.is_string:
                if b is not lit or s not in (None, "str"):
                    raise Abstain("text literal argument of a numeric function result", kind="class")
                vals.append((string_val(lit.this), z3.BoolVal(False)))
                continue
            if lit is not None and s == "str":
                raise Abstain("numeric literal argument of a text function result", kind="class")
            if isinstance(b, exp.Column):
                c = col_of(b)
                if c is not None and c.sort == "str" and c.affinity != "TEXT":
                    raise Abstain("text column argument without TEXT affinity (may hold numbers)",
                                  kind="class")
            vals.append(lower(b, s or ("num" if lit is not None else hint)))
        sorts = {v.sort() for v, _ in (x for x in vals if x is not None)}
        if not sorts:
            raise Abstain(f"{type(node).__name__} of NULLs only")
        numeric = (z3.IntSort(), z3.RealSort())
        if len(sorts) == 1:
            ph = {z3.StringSort(): string_val(""), z3.IntSort(): z3.IntVal(0),
                  z3.RealSort(): z3.RealVal(0)}.get(next(iter(sorts)))
        else:
            ph = z3.RealVal(0)
        if ph is None:
            raise Abstain(f"{type(node).__name__} of an unsupported sort", kind="class")
        for i in nulls:
            vals[i] = (ph, z3.BoolVal(True))
        if sorts == {z3.StringSort()}:
            if collated:
                raise Abstain("text function result under a COLLATE schema")
        elif sorts <= set(numeric):
            if len(sorts) > 1:
                vals = [(_num(v), n) for v, n in vals]
        else:
            raise Abstain(f"{type(node).__name__} arguments of different sorts", kind="class")
        if isinstance(node, exp.Nullif):
            return nullif_value(vals)
        return coalesce_fold(vals)

    # ================================================================== text
    def text_order_decidable(self, collated: bool) -> bool:
        """BINARY collation = memcmp on UTF-8 = code-point order = z3's string order."""
        return not collated

    def like_fragment(self, val, pat: str):
        """Simple LIKE (prefix%, %suffix, %infix%, exact; no '_') as an OR of z3 string ops over the
        ASCII case variants."""
        if "_" in pat:
            raise Abstain("LIKE with '_' single-char wildcard")
        leading = pat.startswith("%")
        core = pat[1:] if leading else pat
        trailing = core.endswith("%")
        if trailing:
            core = core[:-1]
        if "%" in core:
            raise Abstain("LIKE with interior '%'")

        variants = _ci_variants(core)
        if variants is None:
            raise Abstain("LIKE pattern with too many letters to case-fold")
        if not leading and not trailing:      # exact (case-insensitive equality)
            match = z3.Or([val == string_val(v) for v in variants])
        elif not leading and trailing:        # prefix%
            match = z3.Or([z3.PrefixOf(string_val(v), val) for v in variants])
        elif leading and not trailing:        # %suffix
            match = z3.Or([z3.SuffixOf(string_val(v), val) for v in variants])
        else:                                 # %infix%
            match = z3.Or([z3.Contains(val, string_val(v)) for v in variants])
        return match

    def like_match(self, val, pat: str, esc: str | None = None):
        """Any LIKE, exact for printable-ASCII patterns."""
        return pattern_match(val, _like_tokens(pat, esc))

    def glob_match(self, val, pat: str):
        return pattern_match(val, _glob_tokens(pat))

    def pattern_operand_ok(self, node, col_of) -> None:
        """Regex path needs a TEXT-affinity column; other columns may hold numbers, whose text form the
        fast path doesn't track."""
        node = strip_parens(node)
        if isinstance(node, exp.Column):
            c = col_of(node)
            if c is None or c.affinity != "TEXT":
                raise Abstain("LIKE / GLOB regex on a non-TEXT column", kind="class")

    # ================================================================== keys
    def rowid_names(self) -> tuple:
        return ROWID_NAMES

    def rowid_col(self) -> Col:
        return ROWID_COL

    def prepare_metas(self, trees, metas: dict) -> None:
        _promote_real_compared(trees, metas)

    def check_arithmetic(self, a, b) -> None:
        # REAL ops round each step, so exact rationals can't prove reassociation etc. No class retry:
        # the exact model uses rationals too
        if a.sort() == z3.RealSort() or b.sort() == z3.RealSort():
            raise Abstain("SQLite floating-point arithmetic is not modeled")

    # stored values as SQLite computes them and as the labels compare them
    def canonical_cell(self, v):
        # REAL cells compare at 12 significant digits, as the benchmark labels do: IEEE doubles that
        # denote the same amount differ in the last bit
        return float(f"{v:.12g}") if isinstance(v, float) else v

    def integer_range(self):
        return (-2 ** 63, 2 ** 63 - 1)

    def arith(self, op: str, a, b):
        """SQLite's + - * / on two stored numbers: an integer result outside the 64-bit range is computed in
        floating point instead, integer division truncates toward zero, division by zero is NULL."""
        if any(isinstance(x, bool) or not isinstance(x, (int, float)) for x in (a, b)):
            raise ValueError("sqlite: arithmetic on a non-numeric stored value is not modeled")
        if isinstance(a, int) and isinstance(b, int):
            if op == "/":
                if b == 0:
                    return None
                q = abs(a) // abs(b)
                r = q if (a < 0) == (b < 0) else -q
            else:
                r = {"+": a + b, "-": a - b, "*": a * b}[op]
            lo, hi = self.integer_range()
            if lo <= r <= hi:
                return r
            a, b = float(a), float(b)
        if op == "/":
            return None if b == 0 else float(a) / float(b)
        return {"+": a + b, "-": a - b, "*": a * b}[op]

    def exact_arithmetic_comparable(self, intent_irs: list, impl_irs: list, shape_for) -> bool:
        """An integer result that leaves the 64-bit range is computed in floating point, so two
        programs that reach the boundary with different operands can store different values although they
        agree over unbounded integers. A proof may approve them only when every arithmetic result on an INTEGER
        column is computed from the same operands on both sides: the operations that read the column they
        write (chained sums) must be the same in the same order, and the operations that read another column
        must be the same as a multiset with that column written by no arithmetic (its value does not depend on
        the order). Otherwise the comparison is left to the bounded search and to the execution check with its
        range instances."""
        from specdb.contracts import ir as IR

        def ops(irs):
            chained: dict[tuple, list] = {}      # (table, column) -> operations reading the written column, in order
            other: dict[tuple, list] = {}        # (table, column) -> operations reading another column, sorted
            written: set[tuple] = set()          # (table, column) written by any arithmetic
            for x in irs:
                if isinstance(x, IR.UpdateIR):
                    for a in x.assignments:
                        e = a.expr
                        if getattr(e, "kind", None) == "arith":
                            key, src = (x.table, self.identifier_key(a.column)), self.identifier_key(e.column or "")
                            written.add(key)
                            (chained if src == key[1] else other).setdefault(key, []).append((src, e.op, repr(e.value)))
            return chained, {k: sorted(v) for k, v in other.items()}, written

        gc, go, gw = ops(intent_irs)
        cc, co, cw = ops(impl_irs)
        for table, column in set(gc) | set(cc) | set(go) | set(co):
            key = (table, column)
            reads = go.get(key, []) + co.get(key, [])
            if (gc.get(key, []) == cc.get(key, []) and go.get(key, []) == co.get(key, [])
                    and not any((table, src) in gw | cw for src, _, _ in reads)):
                continue
            col = (shape_for(table) or {}).get(column)
            if col is None or col.affinity == "INTEGER":
                return False
        return True


    def default_value(self, raw) -> tuple[bool, object]:
        """Evaluate a constant DEFAULT with SQLite itself (in a no-affinity column; store_norm applies the
        real type later). Any function call (CURRENT_TIMESTAMP, random(), ...) -> unknown."""
        if raw is None:
            return True, None
        con = sqlite3.connect(":memory:")
        try:
            try:
                con.execute(f"CREATE TABLE t (v DEFAULT {raw})")
            except sqlite3.OperationalError:
                # PRAGMA strips the parens around expression defaults; try again with them. Not first,
                # since inside parens a double-quoted default would read as a name
                con.execute(f"CREATE TABLE t (v DEFAULT ({raw}))")
            # the authorizer doesn't see DEFAULT function calls, so look at the bytecode
            bytecode = con.execute("EXPLAIN INSERT INTO t DEFAULT VALUES").fetchall()
            if any(op[1].startswith(("Function", "PureFunc")) for op in bytecode):
                return False, None
            con.execute("INSERT INTO t DEFAULT VALUES")
            return True, con.execute("SELECT v FROM t").fetchone()[0]
        except sqlite3.Error:  # unsupported / invalid DEFAULT
            return False, None
        finally:
            con.close()

    def store_norm(self, col, v):
        """The value as SQLite actually stores it, via a scratch table with `col`'s declared type.

        Numbers go in as SQL literals (exact 64-bit ints, SQLite handles the rest); strings are bound
        as TEXT (so '1_0' never hits Python's parser). The type is quoted to keep catalog text out of
        the SQL."""
        if not isinstance(v, (int, float, str, bytes, type(None), bool)):
            raise Abstain("unsupported INSERT literal")
        if isinstance(v, float) and not isfinite(v):
            raise Abstain("non-finite INSERT literal")
        decl = col.decl or col.affinity or "BLOB"
        quoted_decl = decl.replace('"', '""')
        con = sqlite3.connect(":memory:")
        try:
            con.execute(f'CREATE TABLE t (v "{quoted_decl}")' + (" STRICT" if col.strict else ""))
            if isinstance(v, (int, float)):
                literal = repr(int(v) if isinstance(v, bool) else v)
                con.execute(f"INSERT INTO t VALUES ({literal})")
            else:
                con.execute("INSERT INTO t VALUES (?)", (v,))
            storage_class, value = con.execute("SELECT typeof(v), v FROM t").fetchone()
            assert storage_class in {"null", "integer", "real", "text", "blob"}, storage_class
            return value
        except sqlite3.IntegrityError as e:
            raise Abstain("STRICT INSERT conversion: " + str(e)) from e
        finally:
            con.close()


    def stored_pair(self, col, v):
        value = self.store_norm(col, v)
        storage = {type(None): "null", int: "integer", float: "real", str: "text", bytes: "blob"}
        return storage[type(value)], value

    def lookup_literal_equal(self, col, value, null, stored):
        storage, payload = stored
        if storage == "null":
            return null
        if value.sort() == z3.StringSort() and col.affinity in ("TEXT", "BLOB"):
            if storage != "text":
                return z3.BoolVal(False)
            return z3.And(z3.Not(null), value == string_val(payload))
        # a numeric lookup may need class / affinity conversion; the typed sort doesn't give the class
        raise Abstain("numeric lookup versus concrete stored value", kind="class")

    def automatic_key_columns(self, shape, row):
        payload = {self.identifier_key(k): v for k, v in row.items()}
        # a rowid alias gets a new key for omitted or NULL, ignoring any DEFAULT
        return frozenset(c for c, col in shape.items()
                         if col.rowid_alias and payload.get(c) is None)

    def automatic_key_count(self, shape, rows):
        aliases = [c for c, col in shape.items() if col.rowid_alias]
        if not aliases:
            # there may be a hidden rowid, so keep row order anyway
            return len(rows) if any(c.hidden_rowid for c in shape.values()) else 0
        allocations = [self.automatic_key_columns(shape, row) for row in rows]
        return None if any(a is None for a in allocations) else sum(bool(a) for a in allocations)

    def class_mismatch_write(self, col, impl_value, ref_value) -> bool:
        """A non-numeric string into a numeric-affinity column stays TEXT, so it can't match a request
        that writes a number, NULL or numeric text there (or doesn't write the column)."""
        if col is None or (col.affinity or "").upper() not in ("INTEGER", "REAL", "NUMERIC"):
            return False
        if not isinstance(impl_value, str) or _is_numeric_text(impl_value):
            return False
        return ref_value is NO_WRITE or ref_value is None or isinstance(ref_value, (int, float)) \
            or (isinstance(ref_value, str) and _is_numeric_text(ref_value))

    # ======================================= the exact value model
    def initial_exact(self, trees, metas: dict) -> dict:
        """scope="all" (diagnostic): every referenced column goes under the exact model up front."""
        if self.scope != "all":
            return {}
        names = {self.identifier_key(c.name) for t in trees for c in t.find_all(exp.Column)}
        out = {t: frozenset(lc for lc in m.shape if lc in names) for t, m in metas.items()}
        return {t: v for t, v in out.items() if v}

    def exact_var(self, tag, lc, col):
        from specdb.dialect import sqlite_dyn as D
        return D.column_var(tag, lc, col, self.typing)

    def exact_pred(self, node, env):
        from specdb.dialect import sqlite_dyn as D
        return D.pred(node, env, self)

    def exact_store(self, col, rhs, env):
        from specdb.dialect import sqlite_dyn as D
        return D.store(col, rhs, env, self)

    def witness_spaces(self, env) -> list:
        from specdb.dialect import sqlite_dyn as D
        return D.witness_spaces(env)

    def exact_axioms(self, env, proof: bool = False) -> list:
        from specdb.dialect import sqlite_dyn as D
        return D.exact_axioms(env, proof)

    def render(self, model_value) -> str:
        from specdb.dialect import sqlite_dyn as D
        return D.render(model_value)


_STORE_CACHE: dict = {}
_TEXT_CACHE: dict = {}


_DOMAIN_CACHE: dict = {}
_CLASS_CACHE: dict = {}


def _stored_class(decl: str, value, cls: str) -> bool:
    """Does a `decl` column keep `value` in class family `cls` (INTEGER and REAL are one family)?"""
    from fractions import Fraction
    key = (decl, cls, repr(value))
    if key not in _CLASS_CACHE:
        con = sqlite3.connect(":memory:")
        try:
            con.execute('CREATE TABLE w (c ' + decl + ')')
            con.execute("INSERT INTO w VALUES (?)", (float(value) if isinstance(value, Fraction) else value,))
            got = con.execute("SELECT typeof(c) FROM w").fetchone()[0]
        except sqlite3.Error:
            got = None
        finally:
            con.close()
        fam = {"integer": "number", "real": "number", "text": "text", "blob": "blob"}
        _CLASS_CACHE[key] = got is not None and fam.get(got) == fam.get(cls)
    return _CLASS_CACHE[key]


def number_text(txt: str) -> str | None:
    """SQLite's text for a numeric literal (TEXT affinity / CAST AS TEXT); None if it errors."""
    if txt not in _TEXT_CACHE:
        con = sqlite3.connect(":memory:")
        try:
            _TEXT_CACHE[txt] = con.execute(f"SELECT CAST({txt} AS TEXT)").fetchone()[0]
        except sqlite3.Error:
            _TEXT_CACHE[txt] = None
        finally:
            con.close()
    return _TEXT_CACHE[txt]


def _is_numeric_text(s: str) -> bool:
    try:
        float(s.strip())
        return True
    except ValueError:
        return False


def _literal_of(node):
    """The Literal in `lit` / `-lit` (parens skipped), else None."""
    node = strip_parens(node)
    inner = node.this if isinstance(node, exp.Neg) else node
    return inner if isinstance(inner, exp.Literal) else None


# ------------------------------------------------------- rowid, reals

ROWID_NAMES = ("rowid", "_rowid_", "oid")
ROWID_COL = Col("rowid", "int", True, "INTEGER")


def _promote_real_compared(trees, metas: dict) -> None:
    """An int column compared with a non-integral literal (`datapct = 93.4`) may hold reals, so an Int
    var would make the proof vacuous (that's why `literal` abstains). Retype every int/bool column of
    that name as real / NUMERIC: more states, so still sound, and its division stays undecided."""
    cmp_t = (exp.EQ, exp.NEQ, exp.GT, exp.GTE, exp.LT, exp.LTE)
    names = set()

    def nonint(x):
        neg = isinstance(x, exp.Neg)
        x = x.this if neg else x
        if isinstance(x, exp.Literal) and not x.is_string:
            try:
                v = float(x.this)
                return v != int(v)
            except (ValueError, OverflowError):
                return False
        return False
    for tree in trees:
        for node in tree.find_all(*cmp_t, exp.Between, exp.In):
            if isinstance(node, exp.Between):
                ops, lits = [node.this], [node.args.get("low"), node.args.get("high")]
            elif isinstance(node, exp.In):
                ops, lits = [node.this], list(node.expressions)
            else:
                ops, lits = [node.this, node.expression], [node.this, node.expression]
            if any(nonint(l) for l in lits if l is not None):
                names |= {_identifier_key(o.name) for o in ops if isinstance(o, exp.Column)}
    for m in metas.values():
        for lc in names:
            c = m.shape.get(lc)
            if c is not None and c.sort in ("int", "bool"):
                c.sort, c.affinity = "real", "NUMERIC"


# ------------------------------------------------- `a IS b` rewrite

_IS_NOT = re.compile(r"\bIS\s+NOT\s+(?!NULL\b|DISTINCT\b|TRUE\b|FALSE\b)", re.I)
_IS = re.compile(r"\bIS\s+(?!NOT\b|NULL\b|DISTINCT\b|TRUE\b|FALSE\b)", re.I)


def sqlite_is_rewrite(sql: str) -> str:
    """Rewrite `a IS b` / `a IS NOT b` (sqlglot can't parse them) to `IS NOT DISTINCT FROM` /
    `IS DISTINCT FROM`, which is what they mean. Skips quoted strings and identifiers."""
    out, i, n = [], 0, len(sql)
    while i < n:
        ch = sql[i]
        if ch in ("'", '"', "`", "["):
            close = {"'": "'", '"': '"', "`": "`", "[": "]"}[ch]
            j = i + 1
            while j < n:
                if sql[j] == close:
                    if close in ("'", '"') and j + 1 < n and sql[j + 1] == close:
                        j += 2
                        continue
                    break
                j += 1
            out.append(sql[i:j + 1])
            i = j + 1
            continue
        j = i
        while j < n and sql[j] not in ("'", '"', "`", "["):
            j += 1
        chunk = _IS_NOT.sub("IS DISTINCT FROM ", sql[i:j])
        chunk = _IS.sub("IS NOT DISTINCT FROM ", chunk)
        out.append(chunk)
        i = j
    return "".join(out)


# ------------------------------------------------- LIKE / GLOB
# Exact for printable-ASCII patterns. LIKE: ASCII-only case folding, '%' any run, '_' one char, an
# escaped char is literal but still case-folded. GLOB: case-sensitive, '*' and '?'. Abstains on
# non-ASCII / control chars, an ESCAPE that's not one printable char (or is '%' / '_'), a trailing
# escape, GLOB classes ([...]).

_MAX_LIKE_CASE_LETTERS = 8   # 2^letters variants; more letters -> abstain


def _ci_variants(s: str) -> list[str] | None:
    """All ASCII-case variants of `s`. LIKE folds only ASCII letters, so OR-ing over these is exact.
    None if too many letters."""
    letters = [i for i, ch in enumerate(s) if ch.isascii() and ch.isalpha()]
    if len(letters) > _MAX_LIKE_CASE_LETTERS:
        return None
    variants = [list(s)]
    for i in letters:
        nxt = []
        for v in variants:
            lo = list(v); lo[i] = s[i].lower()
            up = list(v); up[i] = s[i].upper()
            nxt.append(lo); nxt.append(up)
        variants = nxt
    return ["".join(v) for v in variants]


def _printable_ascii(s: str) -> bool:
    return all(0x20 <= ord(ch) < 0x7F for ch in s)


def _like_tokens(pat: str, esc: str | None) -> list[tuple]:
    """LIKE pattern -> [("any",) | ("one",) | ("ch", c, fold)]."""
    if not _printable_ascii(pat):
        raise Abstain("non-ASCII LIKE pattern")
    if esc is not None and (len(esc) != 1 or esc in "%_" or not _printable_ascii(esc)):
        raise Abstain("LIKE ESCAPE other than one printable character")
    toks, i = [], 0
    while i < len(pat):
        ch = pat[i]
        if esc is not None and ch == esc:
            if i + 1 >= len(pat):
                raise Abstain("LIKE escape at the end of the pattern")
            toks.append(("ch", pat[i + 1], True))     # escaped: literal, still case-folded
            i += 2
            continue
        toks.append(("any",) if ch == "%" else ("one",) if ch == "_" else ("ch", ch, True))
        i += 1
    return toks


def _glob_tokens(pat: str) -> list[tuple]:
    if not _printable_ascii(pat):
        raise Abstain("non-ASCII GLOB pattern")
    if "[" in pat or "]" in pat:
        raise Abstain("GLOB character class")
    return [("any",) if ch == "*" else ("one",) if ch == "?" else ("ch", ch, False) for ch in pat]
