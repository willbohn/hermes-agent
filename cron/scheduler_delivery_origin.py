"""Origin-lane helpers for cron delivery: relay egress discriminators and dead-thread pruning."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any, Optional

logger = logging.getLogger("cron.scheduler")


def stamp_origin_discriminators(t: Any, route_metadata: dict, media_metadata: dict) -> None:
    """Stamp the origin's ``scope_id`` / ``user_id`` onto a live send's metadata.

    Relay egress is fail-closed on a discriminator and the RelayAdapter's caches are cold after every
    boot, so the persisted origin supplies them. Origin targets only (a fan-out target's recipient is not
    the origin's author); ``setdefault`` never overrides router or home stamping; ``user_id`` is read by
    relay transports only.
    """
    discriminators = (
        ("scope_id", t.origin.get("scope_id") if t.origin_target else None),
        ("user_id", t.origin_user_id if t.is_relay else None),
    )
    for key, value in discriminators:
        if value:
            route_metadata.setdefault(key, str(value))
            media_metadata.setdefault(key, str(value))


def _resolve_explicit_part(platform_key: str, rest: str) -> tuple[Optional[str], Optional[str], Optional[str]]:
    """Parse ``platform:rest`` with the same resolver ``_resolve_single_delivery_target`` used."""
    from gateway.outbound.send import prepare_send_message_platforms, resolve_send_target

    prepare_send_message_platforms()
    chat_id, thread_id, err = resolve_send_target(platform_key, rest, pass_unresolved_references=True)
    if err and _delivery._unloaded.moved_platform_hint(platform_key):
        return _delivery._unloaded._moved_platform_ref(platform_key, rest)
    return chat_id, thread_id, err


def _classify_deliver_part(
    part: str, origin: dict, target_platform: str, target_chat: str, target_thread: str,
) -> Optional[bool]:
    """Classify one expanded deliver token for ``(target_platform, target_chat, target_thread)``.

    Returns ``False`` when the token explicitly configures this thread (explicit
    ``platform:chat:thread`` or configured home-channel thread), ``True`` when it adopts the
    thread from ``origin``, or ``None`` when it addresses a different target.
    """
    if part == "origin":
        return True
    if ":" in part:
        platform_name, rest = part.split(":", 1)
        if platform_name.lower() != target_platform:
            return None
        chat_id, explicit_thread_id, err = _resolve_explicit_part(target_platform, rest)
        if err or str(chat_id) != target_chat:
            return None
        if explicit_thread_id is not None and str(explicit_thread_id) == target_thread:
            return False
        return True if (explicit_thread_id is None and target_platform in ("telegram", "slack")) else None
    if part.lower() != target_platform:
        return None
    home_chat = _delivery._get_home_target_chat_id(part)
    if home_chat:
        home_thread = _delivery._get_home_target_thread_id(part)
        if str(home_chat) == target_chat and str(home_thread or "") == target_thread:
            return False
        return None
    return True if origin.get("platform") == part else None


def _target_thread_from_origin(t: Any) -> bool:
    """True when ``t.thread_id`` was adopted from ``job['origin']['thread_id']`` rather than an
    explicit ``platform:chat:thread`` target, a configured home-channel thread, or a fresh thread."""
    if not t.thread_id or t.opened_thread_id:
        return False
    origin = _delivery._resolve_origin(t.job)
    if not origin or not origin.get("thread_id") or _delivery._origin_thread_is_stale(origin):
        return False
    target_platform = str(t.platform_name).lower()
    target_chat = str(t.chat_id)
    target_thread = str(t.thread_id)
    if (
        str(origin["platform"]).lower() != target_platform
        or str(origin["chat_id"]) != target_chat
        or str(origin["thread_id"]) != target_thread
    ):
        return False

    deliver = _delivery._normalize_deliver_value(
        _delivery._delivery_lane_value(t.job, for_failure=t.for_failure))
    if deliver == "local":
        return False

    adopted = False
    for raw in deliver.split(","):
        raw = raw.strip()
        if not raw:
            continue
        for part in _delivery._expand_routing_tokens(raw):
            verdict = _classify_deliver_part(part, origin, target_platform, target_chat, target_thread)
            if verdict is False:
                return False
            if verdict is True:
                adopted = True
    return adopted


def _clear_stale_origin_thread(job: dict, expected_thread_id: str) -> None:
    """Clear ``origin.thread_id`` on disk and in memory only while it still names *expected_thread_id*.

    Compare-and-clear runs under ``cron.jobs._jobs_lock()`` so concurrent edits to ``jobs.json``
    (including updating ``origin.thread_id`` to a fresh topic) are never clobbered.
    """
    from cron.jobs import _with_job, save_jobs

    job_id = job.get("id")
    if job_id:
        def apply(jobs: list[dict[str, Any]], _i: int, stored: dict[str, Any]) -> bool:
            stored_origin = stored.get("origin")
            if (
                not isinstance(stored_origin, dict)
                or stored_origin.get("thread_id") is None
                or str(stored_origin.get("thread_id")) != expected_thread_id
            ):
                return False
            stored_origin["thread_id"] = None
            save_jobs(jobs)
            return True

        _with_job(job_id, apply, missing=False)

    in_mem_origin = job.get("origin")
    if (
        isinstance(in_mem_origin, dict)
        and in_mem_origin.get("thread_id") is not None
        and str(in_mem_origin.get("thread_id")) == expected_thread_id
    ):
        in_mem_origin["thread_id"] = None


def handle_thread_fallback(
    t: Any, send_raw_response: Any, delivery_errors: list, media_metadata: Optional[dict] = None,
) -> None:
    """Self-heal or report a live send that fell back to the chat root because its thread was gone.

    When the rejected thread was adopted from ``job['origin']['thread_id']`` (``deliver=origin``,
    chat-only ``platform:chat_id``, or bare-platform origin fallback), clear the stale
    ``origin.thread_id`` so subsequent fires deliver cleanly to the chat root instead of repeating
    the dead-topic fallback and flagging a delivery error forever. Explicit target threads and
    home-channel threads keep reporting a delivery error because operator config still names them.
    """
    if not (isinstance(send_raw_response, Mapping) and t.thread_id and send_raw_response.get("thread_fallback")):
        return
    requested_thread_id = send_raw_response.get("requested_thread_id") or t.thread_id
    where = t.where
    if _target_thread_from_origin(t) and str(requested_thread_id) == str(t.thread_id):
        try:
            _clear_stale_origin_thread(t.job, str(t.thread_id))
        except Exception:
            logger.warning(
                "Job '%s': failed to clear stale origin thread_id %s for %s",
                t.job["id"], requested_thread_id, where, exc_info=True)
        else:
            t.thread_id = None
            if media_metadata is not None:
                media_metadata.pop("thread_id", None)
                media_metadata.pop("direct_messages_topic_id", None)
            logger.warning(
                "Job '%s': origin thread_id %s for %s was not found; delivered without thread_id "
                "and cleared stale origin thread_id",
                t.job["id"], requested_thread_id, where)
            return
    _delivery._note_target_error(
        t.job,
        f"configured thread_id {requested_thread_id} for "
        f"{where} was not found; delivered without thread_id",
        delivery_errors)


# Late-bound (see module docstring): imported LAST, after both modules define their names.
from cron import scheduler_delivery as _delivery
