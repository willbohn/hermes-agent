"""Dead Telegram DM-topic origin threads must be pruned after ``thread_fallback``.

Regression for #170778: a cron job created inside a Telegram DM topic stores
``origin.thread_id`` and adopts it into ``deliver="origin"`` as well as explicit
chat-only targets (``telegram:<chat_id>``). Once Telegram deletes the topic and
the adapter falls back to the chat root (``raw_response["thread_fallback"] = True``),
cron must clear the stale ``origin.thread_id`` in ``jobs.json`` so subsequent
fires deliver cleanly to the chat root instead of repeating the dead-topic
fallback and flagging ``delivery_failed`` on every fire.

Explicitly configured target threads (``telegram:<chat_id>:<thread_id>``) must
keep reporting a delivery error without mutating ``origin``, and concurrent
updates to ``origin.thread_id`` must never be overwritten.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from cron import jobs as cron_jobs
from cron.scheduler_delivery import _deliver_result
from gateway.config import Platform, PlatformConfig

CHAT_ID = "167384518"
DEAD_THREAD = "631677"


def _origin(thread_id: str | None = DEAD_THREAD) -> dict:
    return {
        "platform": "telegram",
        "chat_id": CHAT_ID,
        "chat_name": "DM User",
        "thread_id": thread_id,
        "user_id": CHAT_ID,
    }


def _gateway_config():
    config = MagicMock()
    config.platforms = {Platform.TELEGRAM: PlatformConfig(enabled=True)}
    config.get_home_channel = lambda _p: None
    return config


def _deliver_once(job: dict, send_result, *, on_send=None, for_failure: bool = False):
    """Run ``_deliver_result`` over the live lane with a stubbed router."""
    loop = MagicMock()
    loop.is_running.return_value = True

    def fake_run_coro(coro, _loop):
        future = Future()
        try:
            future.set_result(asyncio.run(coro))
        except BaseException as exc:
            future.set_exception(exc)
        return future

    router_calls = []
    router = MagicMock()

    async def _deliver_to_platform(target, text, metadata, transport=None):
        router_calls.append({"target": target, "text": text, "metadata": dict(metadata)})
        if on_send is not None:
            on_send()
        return send_result

    router._deliver_to_platform = _deliver_to_platform

    with patch("gateway.config.load_gateway_config", return_value=_gateway_config()), \
         patch("cron.scheduler.load_config", return_value={"cron": {"wrap_response": False}}), \
         patch("gateway.delivery.DeliveryRouter", return_value=router), \
         patch("asyncio.run_coroutine_threadsafe", side_effect=fake_run_coro):
        error = _deliver_result(
            job,
            "Morning brief.",
            adapters={Platform.TELEGRAM: SimpleNamespace(name="telegram")},
            loop=loop,
            for_failure=for_failure,
        )
    return error, router_calls


@pytest.mark.parametrize("deliver", [f"telegram:{CHAT_ID}", "origin"])
def test_thread_fallback_on_adopted_origin_topic_clears_origin_and_heals_next_fire(
    tmp_path, monkeypatch, deliver,
):
    """After Telegram reports ``thread_fallback`` for an origin-adopted thread, cron clears
    ``origin.thread_id`` on disk and the next fire routes straight to the chat root."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    job = cron_jobs.create_job(
        prompt="Morning check",
        schedule="every 1h",
        deliver=deliver,
        origin=_origin(DEAD_THREAD),
    )

    fallback_result = SimpleNamespace(
        success=True,
        message_id="101",
        raw_response={
            "message_ids": ["101"],
            "requested_thread_id": int(DEAD_THREAD),
            "thread_fallback": True,
        },
    )
    first_error, first_calls = _deliver_once(job, fallback_result)

    assert len(first_calls) == 1
    assert first_calls[0]["target"].thread_id == DEAD_THREAD
    assert first_error is None

    reloaded = cron_jobs.get_job(job["id"])
    assert reloaded is not None
    assert reloaded["origin"]["thread_id"] is None
    assert reloaded["origin"]["chat_id"] == CHAT_ID
    assert reloaded["origin"]["user_id"] == CHAT_ID

    clean_result = SimpleNamespace(
        success=True,
        message_id="102",
        raw_response={"message_ids": ["102"], "requested_thread_id": None, "thread_fallback": False},
    )
    second_error, second_calls = _deliver_once(reloaded, clean_result)

    assert len(second_calls) == 1
    assert second_calls[0]["target"].thread_id is None
    assert "thread_id" not in second_calls[0]["metadata"]
    assert second_error is None


def test_thread_fallback_preserves_explicit_target_error_and_concurrent_origin_edits(
    tmp_path, monkeypatch,
):
    """Explicit ``platform:chat:thread`` targets still surface a delivery error without clearing
    ``origin``, and a concurrent edit to ``origin.thread_id`` is never clobbered."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    fallback_result = SimpleNamespace(
        success=True,
        message_id="201",
        raw_response={
            "message_ids": ["201"],
            "requested_thread_id": int(DEAD_THREAD),
            "thread_fallback": True,
        },
    )

    # 1. Explicit target thread (even matching origin.thread_id) is operator config, not adoption.
    explicit_job = cron_jobs.create_job(
        prompt="Explicit topic",
        schedule="every 1h",
        deliver=f"telegram:{CHAT_ID}:{DEAD_THREAD}",
        origin=_origin(DEAD_THREAD),
    )
    explicit_error, _ = _deliver_once(explicit_job, fallback_result)

    assert explicit_error is not None
    assert DEAD_THREAD in explicit_error
    assert cron_jobs.get_job(explicit_job["id"])["origin"]["thread_id"] == DEAD_THREAD

    # 2. Concurrent origin update to a fresh topic while the send is in flight must survive.
    adopted_job = cron_jobs.create_job(
        prompt="Concurrent edit",
        schedule="every 1h",
        deliver=f"telegram:{CHAT_ID}",
        origin=_origin(DEAD_THREAD),
    )
    new_topic = "999888"

    def _concurrent_origin_update():
        cron_jobs.update_job(adopted_job["id"], {"origin": _origin(new_topic)})

    _deliver_once(adopted_job, fallback_result, on_send=_concurrent_origin_update)

    assert cron_jobs.get_job(adopted_job["id"])["origin"]["thread_id"] == new_topic
