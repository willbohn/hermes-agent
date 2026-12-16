"""Worker adoption must not scan admission history under the writer mutex."""
import json
import sqlite3
from contextlib import closing

import pytest

from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.authority._runtime import _linked_worker_admission
from persistence.sqlite.housekeeping._settled_results import STATE_KEY, compact_settled_results


@pytest.mark.parametrize('existing', [False, True], ids=['fresh', 'upgrade'])
def test_worker_admission_uses_index(tmp_path, existing):
    path = tmp_path / 'state.db'
    if existing:
        with closing(StoreHolder(path)):
            pass
        with closing(sqlite3.connect(path)) as db:
            db.execute('DROP INDEX IF EXISTS session_admissions_worker_link')

    with closing(StoreHolder(path)) as holder, holder._read_ctx() as conn:
        statements = []
        conn.set_trace_callback(statements.append)
        try:
            _linked_worker_admission(conn, 'root', 3, 7, ('started', 'unknown'))
        finally:
            conn.set_trace_callback(None)
        (query,) = statements
        plan = [row[-1] for row in conn.execute('EXPLAIN QUERY PLAN ' + query)]
        assert any('SEARCH session_admissions' in step and 'session_admissions_worker_link' in step
                   for step in plan), plan


def test_compact_settled_results_keeps_primary_key_plan(tmp_path):
    path = tmp_path / 'state.db'
    with closing(StoreHolder(path)) as holder:
        def run(conn):
            conn.execute(
                'INSERT INTO state_meta(key,value) VALUES(?,?) '
                'ON CONFLICT(key) DO UPDATE SET value=excluded.value',
                (STATE_KEY, json.dumps({'marks': [[0, 100]], 'seq': 0, 'waiting': {}})),
            )
            statements = []
            conn.set_trace_callback(statements.append)
            try:
                compact_settled_results(conn, older_than=1)
            finally:
                conn.set_trace_callback(None)
            queries = [s for s in statements if 'FROM session_admissions WHERE seq>' in s]
            assert len(queries) == 1, statements
            return [row[-1] for row in conn.execute('EXPLAIN QUERY PLAN ' + queries[0])]

        plan = holder._execute_write(run)
    assert any('INTEGER PRIMARY KEY' in step for step in plan), plan
    assert not any('session_admissions_worker_link' in step or 'TEMP B-TREE' in step for step in plan), plan
