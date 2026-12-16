"""A managed Kanban run's lost-ACK recovery honours the exit its authority recorded.

``tasks.worker_pid`` is the dispatcher's spawned submitter, but the managed interpreter that ran
the turns lives under the profile authority and writes ``worker_result`` with ITS pid (the one
``worker_bound`` recorded). The dead-worker sweep must accept that result under the same claim,
so a quota wall (exit 75) requeues as rate-limited instead of booking a crash.
"""

from __future__ import annotations

import io
import json
import os
import subprocess
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd


@pytest.fixture
def conn(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kbd._recent_worker_exits.clear()
    kb.init_db()
    with kbc.connect() as c:
        yield c


def _dead_pid() -> int:
    proc = subprocess.Popen(["true"])
    proc.wait()
    return proc.pid


@pytest.mark.parametrize("bound_claim, expected", [("own", "rate_limited"), ("foreign", "crashed")])
def test_managed_exit_75_requeues_rate_limited_not_crashed(conn, bound_claim, expected):
    host = kb._claimer_id().split(":", 1)[0]
    tid = kb.create_task(conn, title="managed", assignee="w")
    task = kb.claim_task(conn, tid, claimer=f"{host}:owner")
    assert task is not None
    submitter, interpreter = _dead_pid(), _dead_pid()
    assert submitter != interpreter
    kbd._set_worker_pid(conn, tid, submitter)
    claim = task.claim_lock if bound_claim == "own" else "someone-else"
    with kb.write_txn(conn):
        kb._append_event(conn, tid, "worker_bound", {"pid": interpreter, "claim_lock": claim, "started_at": "x"},
                         run_id=task.current_run_id)
        kb._append_event(conn, tid, "worker_result", {"pid": interpreter, "claim_lock": task.claim_lock,
                         "exit_code": kb.KANBAN_RATE_LIMIT_EXIT_CODE, "last_output": ""}, run_id=task.current_run_id)

    crashed = kbd.detect_crashed_workers(conn)

    outcome = conn.execute("SELECT outcome FROM task_runs WHERE id=?", (task.current_run_id,)).fetchone()[0]
    assert outcome == expected
    assert (tid in kbd.detect_crashed_workers._last_rate_limited) is (expected == "rate_limited")
    assert (tid in crashed) is (expected == "crashed")


@pytest.mark.parametrize("sweep", ["crash", "heartbeat", "expired", "review", "loop", "goal", "restart"])
def test_interrupted_turn_parks_partial_work(conn, monkeypatch, sweep):
    from types import SimpleNamespace
    from agent.managed_worker import WorkerControls
    from gateway import session_kanban
    from gateway.run_runtime import _stop_managed_worker
    from gateway.session_managed_worker import ManagedWorker
    from hermes_cli.goals import kanban_loop

    tid = kb.create_task(conn, title="partial work", assignee="worker")
    task = kb.claim_task(conn, tid, claimer=f"{kb._host_prefix()}owner")
    assert task is not None
    if sweep == "review":
        assert kb.request_review(conn, tid, summary="done", reviewer="r", expected_run_id=task.current_run_id)
        task = kb.claim_review_task(conn, tid)
        assert task is not None
    if sweep == "loop":
        conn.execute("UPDATE tasks SET block_kind='needs_input', block_recurrences=? WHERE id=?",
                     (kb.BLOCK_RECURRENCE_LIMIT - 1, tid))
    kbd._set_worker_pid(conn, tid, _dead_pid())
    context = {"db": str(kb.kanban_db_path()), "task_id": tid,
               "run_id": task.current_run_id, "claim_lock": task.claim_lock}
    with kb.write_txn(conn):
        kb._append_event(conn, tid, "worker_bound", {
            "pid": os.getpid(), "claim_lock": task.claim_lock, "started_at": "fingerprint",
        }, run_id=task.current_run_id)
    turns: list[str] = []
    if sweep == "goal":
        context.update({"skills": [], "context": "", "goal_mode": True, "goal_text": "finish", "goal_max_turns": 4})
        def _fake_card_turn(_agent, _ctx, prompt, _history, **_kw):
            turns.append(prompt)
            return {"interrupted": True} if len(turns) == 2 else {"final_response": f"step {len(turns)}"}
        monkeypatch.setattr(session_kanban, "_run_card_turn", _fake_card_turn)
        monkeypatch.setattr(session_kanban, "_stored_conversation", lambda _a: [])
        monkeypatch.setattr(kanban_loop, "judge_goal", lambda *a, **kw: ("continue", "more", False, False, False))
    else:
        monkeypatch.setattr(session_kanban, "_run_task_turns", lambda *args: {"interrupted": True})
    worker = ManagedWorker(None)
    if sweep == "restart":
        _stop_managed_worker(worker, "Gateway restarting")
    else:
        worker.interrupt()
    stream = json.dumps(worker.commands.get_nowait()) + '\n{"type":"finish"}\n'
    controls = WorkerControls(None, "route", io.BytesIO(stream.encode()))
    assert controls.finish.wait(5) and controls.stopped.is_set()
    frame = {"text": "go", "policy": {"kanban_json": json.dumps(context)}}
    agent = SimpleNamespace(session_id="s1") if sweep == "goal" else None
    session_kanban._run_worker_turns(agent, frame, [], controls)
    if sweep == "goal":
        assert len(turns) == 2
    monkeypatch.setattr(kbd, "_worker_alive", lambda *args: False)
    monkeypatch.setattr(kb, "_worker_alive", lambda *args: False)
    if sweep == "heartbeat":
        with kb.write_txn(conn):
            conn.execute("UPDATE task_runs SET started_at=1 WHERE id=?", (task.current_run_id,))
            conn.execute("UPDATE tasks SET last_heartbeat_at=1 WHERE id=?", (tid,))
        kbd.detect_stale_running(conn, stale_timeout_seconds=1, signal_fn=lambda *args: None)
    elif sweep == "expired":
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET claim_expires=1 WHERE id=?", (tid,))
        kb.release_stale_claims(conn)
    else:
        kbd.detect_crashed_workers(conn)
    row = kb.get_task(conn, tid)
    outcome = conn.execute("SELECT outcome FROM task_runs WHERE id=?", (task.current_run_id,)).fetchone()[0]
    assert row is not None
    if sweep == "restart":
        assert (row.status, outcome) == ("ready", "crashed")
        return
    expected = "triage" if sweep == "loop" else "blocked"
    assert (row.status, row.consecutive_failures, outcome) == (expected, 0, "blocked")
    if sweep == "review":
        assert kb.unblock_task(conn, tid)
        resumed = kb.get_task(conn, tid)
        assert resumed and resumed.status == "review"
