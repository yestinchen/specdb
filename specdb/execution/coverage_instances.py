"""SQL-derived instances for the labeler (ref + candidate) and the execution check (contract + candidate).

Each obligation changes one row on its own copy of the seed. SQLite enforces PK/UNIQUE/NOT NULL/CHECK while
editing; FKs are checked relative to the seed (some stored DBs already have violations or malformed
declarations). Reads only the SQL -- never labels, contracts, verdicts or task ids.
"""
from __future__ import annotations

import shutil
import sqlite3
from collections import Counter
from contextlib import closing

import sqlglot
from sqlglot import expressions as exp

from specdb.core.sqlrun import guard
from specdb.execution.instances import Instance, _boundary_values, _py_literal


def qi(name):
    return '"' + name.replace('"', '""') + '"'


def fk_violations(con):
    """(Counter of FK violations by value, malformed declarations).

    Counts values with multiplicity, not rowids (those aren't stable). Malformed declarations are reported,
    not treated as valid; the well-formed ones are still checked.
    """
    violations, malformed = Counter(), []
    tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
    for table in tables:
        groups = {}
        for fk in con.execute(f"PRAGMA foreign_key_list({qi(table)})"):
            groups.setdefault(fk[0], []).append(fk)
        for idx, group in groups.items():
            parent = group[0][2]
            pinfo = con.execute(f"PRAGMA table_info({qi(parent)})").fetchall()
            pkeys = [r[1] for r in sorted(pinfo, key=lambda r: r[5]) if r[5]]
            parents = [r[4] or (pkeys[i] if i < len(pkeys) else '') for i, r in enumerate(group)]
            if not parents or not all(c.lower() in {r[1].lower() for r in pinfo} for c in parents):
                malformed.append((table, idx, parent))
                continue
            cols = [r[3] for r in group]
            nonnull = ' AND '.join(f'c.{qi(c)} IS NOT NULL' for c in cols)
            match = ' AND '.join(f'p.{qi(p)} = c.{qi(c)}' for p, c in zip(parents, cols))
            query = (f"SELECT {', '.join('c.' + qi(c) for c in cols)} FROM {qi(table)} c "
                     f"WHERE {nonnull} AND NOT EXISTS (SELECT 1 FROM {qi(parent)} p WHERE {match})")
            for row in con.execute(query):
                violations[(table, idx, parent, tuple(row))] += 1
    return violations, malformed


def admissible(con, baseline_fk):
    fk, _ = fk_violations(con)
    if fk - baseline_fk:
        return False, 'additional_foreign_key_violation'
    return True, None


def _scopes(steps):
    """Single-table predicate scopes, including nested SELECTs and both programs."""
    seen = set()
    for sql in steps:
        tree = sqlglot.parse_one(sql, read='sqlite')
        for node in tree.walk():
            if not isinstance(node, (exp.Select, exp.Update, exp.Delete)):
                continue
            table = node.this if isinstance(node, (exp.Update, exp.Delete)) else None
            if isinstance(node, exp.Select):
                frm = node.args.get('from_') or node.args.get('from')
                table = frm.this if frm else None
            if not isinstance(table, exp.Table):
                continue
            where = node.args.get('where')
            scoped_tables = [table]
            if isinstance(node, exp.Select):
                scoped_tables += [j.this for j in node.args.get('joins') or [] if isinstance(j.this, exp.Table)]
            for scoped_table in scoped_tables:
                key = (scoped_table.name, scoped_table.alias_or_name, where.sql(dialect='sqlite') if where else '',
                       tuple(sorted(c.sql(dialect='sqlite') for c in node.find_all(exp.Column))))
                if key not in seen:
                    seen.add(key)
                    yield scoped_table, where, node


def _local(expr, table):
    """This scope's WHERE minus its alias, keeping only conjuncts with no subquery or other-table column."""
    if expr is None:
        return ''
    root = expr.this if isinstance(expr, exp.Where) else expr
    terms = []
    def visit(node):
        if isinstance(node, exp.And):
            visit(node.this)
            visit(node.expression)
        else:
            terms.append(node)
    visit(root)
    kept = []
    for term in terms:
        if any(isinstance(n, (exp.Select, exp.Subquery)) for n in term.walk()):
            continue
        if any(c.table and c.table.lower() not in {table.name.lower(), table.alias_or_name.lower()}
               for c in term.find_all(exp.Column)):
            continue
        term = term.copy()
        for c in term.find_all(exp.Column):
            c.set('table', None)
        kept.append(term.sql(dialect='sqlite'))
    return 'WHERE ' + ' AND '.join('(' + t + ')' for t in kept) if kept else ''


def synthesize_coverage(seed, steps, workdir, stats=None):
    """Second matches, namesakes, NULL/empty and independent/boundary values, one change per copy.

    A failed constraint is counted in `stats`, never admitted. One change per copy so a uniqueness failure
    can't take every other boundary down with it. Fresh keys keep the template's parent links.
    """
    stats = stats if stats is not None else {}
    stats.update(attempted=0, admitted=0, rejected=Counter())
    workdir.mkdir(parents=True, exist_ok=True)
    out = []
    with closing(sqlite3.connect(f'file:{seed}?mode=ro', uri=True)) as con:
        guard(con)
        baseline, malformed = fk_violations(con)
        stats['malformed_foreign_keys'] = malformed
        obligations = []
        seen = set()
        for table, where, node in _scopes(steps):
            name = table.name
            info = con.execute(f'PRAGMA table_info({qi(name)})').fetchall()
            if not info:
                continue
            cols = [r[1] for r in info]
            local = _local(where, table)
            if isinstance(node, exp.Select):
                # sample the real join/filter, not rows that match column by column but miss the join
                selected = node.copy()
                alias = qi(table.alias_or_name)
                selected.set('expressions', [sqlglot.parse_one(f'{alias}.rowid', read='sqlite'),
                                             sqlglot.parse_one(f'{alias}.*', read='sqlite')])
                for arg in ('group', 'having', 'order', 'limit', 'offset', 'distinct'):
                    selected.set(arg, None)
                query = selected.sql(dialect='sqlite')
                ids = selected.copy()
                ids.set('expressions', ids.expressions[:1])
                predicate = f'WHERE rowid IN ({ids.sql(dialect="sqlite")})'
            else:
                query = f'SELECT rowid, * FROM {table.sql(dialect="sqlite")}'
                if where:
                    query += ' ' + where.sql(dialect='sqlite')
                ids = f'SELECT rowid FROM {table.sql(dialect="sqlite")}'
                if where:
                    ids += ' ' + where.sql(dialect='sqlite')
                predicate = f'WHERE rowid IN ({ids})'
            try:
                rows = con.execute(query + ' LIMIT 2').fetchall()
            except sqlite3.OperationalError as err:
                # the scope may be correlated, aliased or WITHOUT ROWID
                stats['rejected'][f'scope:{err}'] += 1
                continue
            if not rows:
                rows = con.execute(f'SELECT rowid, * FROM {qi(name)} LIMIT 1').fetchall()
            if not rows:
                stats['rejected']['empty_template'] += 1
                continue
            rowid, *values = rows[0]
            template = dict(zip(cols, values))
            # second row keeps all filter columns; a fresh PK only counts if the row still matches
            if local is not None:
                obligations.append(('second_match', name, info, template, None, None, predicate))
            columns = {c.name.lower() for c in node.find_all(exp.Column)
                       if not c.table or c.table.lower() in {table.name.lower(), table.alias_or_name.lower()}}
            # name columns too: SQL may use an entity's ID and never mention its name
            columns |= {ci[1].lower() for ci in info if 'name' in ci[1].lower()}
            literals = {}
            for cmp in node.find_all(exp.Condition):
                if isinstance(cmp, (exp.EQ, exp.NEQ, exp.GT, exp.GTE, exp.LT, exp.LTE)):
                    if isinstance(cmp.this, exp.Column) and isinstance(cmp.expression, exp.Literal):
                        literals.setdefault(cmp.this.name.lower(), []).append(_py_literal(cmp.expression))
            predicate_columns = {c.name.lower() for c in where.find_all(exp.Column)} if where else set()
            for ci in info:
                c = ci[1]
                if c.lower() not in columns:
                    continue
                if not ci[3] and not ci[5]:
                    obligations.append(('null', name, info, template, c, None, None))
                val = template[c]
                if not ci[5] and c.lower() not in predicate_columns and local is not None:
                    variant = val + 1 if isinstance(val, (int, float)) else (str(val or '') + '_x')
                    obligations.append(('second_match', name, info, template, c, variant, predicate))
                if isinstance(val, str):
                    for v in ('', val + '_x'):
                        obligations.append(('empty' if v == '' else 'near_miss', name, info, template, c, v, None))
                elif isinstance(val, (int, float)) and not ci[5]:
                    for v in (0, val + 1):
                        obligations.append(('independent', name, info, template, c, v, None))
                for lit in literals.get(c.lower(), []):
                    for v in _boundary_values(lit, '='):
                        obligations.append(('boundary', name, info, template, c, v, None))
                if isinstance(val, str) and ('name' in c.lower() or c.lower() in ('title', 'email')):
                    obligations.append(('namesake', name, info, template, c, val, None))
        for kind, table, info, template, column, value, predicate in obligations:
            key = (kind, table, repr(template), column, repr(value), predicate)
            if key in seen:
                continue
            seen.add(key)
            stats['attempted'] += 1
            path = workdir / f'coverage_{stats["attempted"]:04d}_{kind}.sqlite'
            shutil.copy(seed, path)
            with closing(sqlite3.connect(path)) as work:
                guard(work)
                try:
                    if kind in ('second_match', 'namesake'):
                        new = dict(template)
                        for ci in info:
                            if ci[5]:
                                old = new[ci[1]]
                                if isinstance(old, (int, float)):
                                    hi = work.execute(f'SELECT MAX({qi(ci[1])}) FROM {qi(table)}').fetchone()[0]
                                    new[ci[1]] = (hi or 0) + 1
                                else:
                                    new[ci[1]] = str(old) + '_v168'
                        if column is not None:
                            new[column] = value
                        names = ', '.join(qi(c) for c in new)
                        work.execute(f'INSERT INTO {qi(table)} ({names}) VALUES ({", ".join("?" for _ in new)})', list(new.values()))
                        if kind == 'second_match' and predicate:
                            identity = ' AND '.join(f'{qi(c)} IS ?' for c in new)
                            matches = work.execute(f'SELECT COUNT(*) FROM {qi(table)} {predicate} AND {identity}', list(new.values())).fetchone()[0]
                            if not matches:
                                stats['rejected']['second_match_unfulfilled'] += 1
                                path.unlink()
                                continue
                    else:
                        # edit in place: a clone of a keyed row isn't the row the program targets
                        cond = ' AND '.join(f'{qi(c)} IS ?' for c in template)
                        work.execute(f'UPDATE {qi(table)} SET {qi(column)}=? WHERE rowid=(SELECT rowid FROM {qi(table)} WHERE {cond} LIMIT 1)',
                                     [value, *template.values()])
                    valid, reason = admissible(work, baseline)
                    if not valid:
                        stats['rejected'][reason] += 1
                        path.unlink()
                        continue
                    work.commit()
                except sqlite3.Error as err:
                    stats['rejected'][f'sql:{err}'] += 1
                    path.unlink()
                    continue
            stats['admitted'] += 1
            out.append(Instance(f'coverage_{stats["attempted"]:04d}_{kind}', path))
    stats['rejected'] = dict(stats['rejected'])
    return out
