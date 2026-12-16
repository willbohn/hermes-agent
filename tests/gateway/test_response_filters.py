from gateway.response_filters import (
    is_autonomous_silence_response,
    is_intentional_silence_agent_result,
    is_intentional_silence_response,
    is_partial_silence_marker,
    strip_trailing_silence_marker,
)


def test_exact_silence_tokens_are_intentional_silence():
    for token in ("[SILENT]", " SILENT ", "NO_REPLY", "no reply"):
        assert is_intentional_silence_response(token)


def test_autonomous_silence_accepts_marker_with_own_line_note():
    """The loose rule for cron/webhook lanes: marker + explanation suppresses."""
    assert is_autonomous_silence_response("[SILENT]")
    assert is_autonomous_silence_response("[SILENT]\n\nNothing new this tick.")
    assert is_autonomous_silence_response("2 deals filtered\n\n[SILENT]")
    assert is_autonomous_silence_response("no_reply\nduplicate inbound, already handled")
    assert is_autonomous_silence_response("[SILENT] No changes detected")


def test_translated_sentinel_is_silence_in_every_form_the_english_one_is():
    """#110935: a lane that answers the cron instruction in its own language translates the
    sentinel; ``[静默]`` must suppress delivery exactly like ``[SILENT]`` (exact, own-line note,
    reordered lines, bracketless, edge punctuation)."""
    assert is_intentional_silence_response("[静默]")
    assert is_intentional_silence_response("**沉默**")
    assert is_autonomous_silence_response("[静默]\n\nNothing new this tick.")
    assert is_autonomous_silence_response("2 deals filtered\n\n[沉默]")
    assert is_autonomous_silence_response("静默")


def test_prose_mentioning_the_translated_sentinel_is_delivered():
    assert not is_intentional_silence_response("status: 静默 means the lane is quiet")
    assert not is_autonomous_silence_response("the lane said 静默 mid-sentence and kept talking")


def test_autonomous_lane_agrees_with_interactive_lane_on_cjk_punctuation_variants():
    """A Chinese lane emits fullwidth brackets or a trailing ``。``; cron/webhook must suppress
    exactly what the interactive predicate suppresses, or the two lanes drift on the new tokens."""
    for variant in ("【静默】", "静默。", "【沉默】", "沉默。", "**[静默]**", "NO_REPLY."):
        assert is_intentional_silence_response(variant)
        assert is_autonomous_silence_response(variant) == is_intentional_silence_response(variant), variant


def test_invisible_format_character_in_the_sentinel_does_not_reach_the_chat():
    """Regression (2026-10-09, job 8bf097dcd9d2): a cron lane with nothing to report answered
    ``[\\u200bSILENT]`` — U+200B (category Cf) before the token, hex
    5be2808b53494c454e545d. ``str.split()`` breaks on whitespace only and ``"\\u200b".isspace()``
    is False, so the character survived canonicalization, the marker stopped matching, and the raw
    control token was delivered to Telegram/Desktop as content. Both lanes share the canonicalizer."""
    assert is_autonomous_silence_response("[\u200bSILENT]")
    assert is_intentional_silence_response("[\u200bSILENT]")
    assert is_intentional_silence_response("\ufeff[SILENT]")  # BOM before the sentinel
    assert is_intentional_silence_response("[SIL\u200bENT]")  # zero-width inside the word
    assert is_intentional_silence_response("[\u200b静默\u200b]。")
    assert is_autonomous_silence_response("\u200b[SILENT] nothing new this tick")
    assert is_autonomous_silence_response("[SILENT]\u2060\n\nNothing new this tick.")
    assert is_partial_silence_marker("[\u200bSIL")  # the hold-back path streams through the same form


def test_a_response_of_only_format_characters_is_not_silence():
    """Stripping must not turn the empty-response path into an intentional silence (§ blank is not
    silence), and must not swallow prose that merely mentions a marker."""
    assert not is_intentional_silence_response("\u200b\ufeff")
    assert not is_autonomous_silence_response("\u200b\ufeff")
    assert not is_intentional_silence_response("status: NO\u200b_REPLY means the lane is quiet")
    assert not is_autonomous_silence_response("the lane said \u200bSILENT mid-sentence and kept talking")


def test_drifted_sentinel_label_suppresses_delivery():
    """Regression (2026-10-09, job 8bf097dcd9d2): the cron lane did not translate the sentinel, it
    drifted to the label ``[审核]`` ("reviewed/audited") as its whole response, and the token landed
    in the chat. A lone bracketed label is the sentinel's shape, so it takes the same whole-response
    / own-line rule as the other markers — prose that mentions it is still delivered."""
    assert is_intentional_silence_response("[审核]")
    assert is_autonomous_silence_response("[审核]")
    assert is_autonomous_silence_response("[审核]\n\nNothing new this tick.")
    assert is_autonomous_silence_response("2 deals filtered\n\n[审核]")
    assert not is_intentional_silence_response("audit status: 审核 means the mailbox was reviewed")
    assert not is_autonomous_silence_response("the lane wrote 审核 mid-sentence and kept talking")


def test_padded_sentinel_brackets_suppress_delivery():
    """Regression (2026-10-10, job 8bf097dcd9d2): with nothing to report the lane answered
    ``[ SILENT ]`` (hex 5b2053494c454e54205d) and the token reached Telegram/Desktop as content,
    while the exact ``[SILENT]`` of the 21:02 / 21:33 runs was suppressed. Collapsing whitespace
    runs keeps the single space a model writes between the bracket and the token, so the three
    padded spellings canonicalized to themselves and matched no marker; padding inside the
    brackets is a rendering artifact of the token, not prose, and must be dropped in
    canonicalization (which the prefix rule now shares, so a padded marker plus a note goes too)."""
    for variant in ("[ SILENT ]", "[SILENT ]", "[ SILENT]"):
        assert is_intentional_silence_response(variant), variant
        assert is_autonomous_silence_response(variant), variant
        assert is_autonomous_silence_response(f"{variant}\n\nNothing new this tick."), variant
        assert is_autonomous_silence_response(f"2 deals filtered\n\n{variant}"), variant
    assert is_intentional_silence_response("[ 审核 ]")  # the drifted label takes the same padding
    assert is_intentional_silence_response("[ 沉默 ]")  # and the translated sentinel in a CJK lane
    assert is_autonomous_silence_response("[\tSILENT\t]")
    assert is_partial_silence_marker("[ S")  # the hold-back path canonicalizes through the same form


def test_padding_on_bracketed_prose_is_still_delivered():
    """Only whitespace hugging the inside of a *marker's* brackets is padding; a bracketed word
    that is not a marker, prose built around one, and malformed half-brackets remain content
    (the brackets stay structural, so ``[ SILENT`` can never collapse into the ``SILENT`` marker)."""
    assert not is_intentional_silence_response("the tag [ SILENT ] means quiet")
    assert not is_autonomous_silence_response("the tag [ SILENT ] means quiet")
    assert not is_intentional_silence_response("[ no changes ] is what the watcher printed")
    assert not is_autonomous_silence_response("[ no changes ] is what the watcher printed")
    assert not is_intentional_silence_response("[ SILENT")  # half a marker is not a marker in chat
    assert not is_intentional_silence_response("SILENT ]")
    assert not is_autonomous_silence_response("a status update [ SILENT ] for this tick")


def test_code_formatted_sentinel_is_autonomous_silence():
    """Models wrap the literal marker in code formatting; the wrapped form must not leak."""
    for response in (
        "`[SILENT]`",
        "``[SILENT]``",
        "```\n[SILENT]\n```",
        "```text\n[SILENT]\n```",
        "```text block\n[SILENT]\n```",
        "`[SILENT]`\n\nNothing new this tick.",
        "2 deals filtered\n\n`[SILENT]`",
        "`[SILENT]` No changes detected",
        "``[SILENT]`` No changes detected",
        "`NO_REPLY`",
    ):
        assert is_autonomous_silence_response(response), response


def test_code_spanned_sentinel_mentioned_mid_body_is_delivered():
    assert not is_autonomous_silence_response("Reply with `[SILENT]` when there is nothing new.")
    assert not is_autonomous_silence_response("Report\n\nThe job emits `[SILENT]` on quiet ticks.\n\nDone.")
    assert not is_autonomous_silence_response("```python\nprint('[SILENT] handling')\n```")


def test_interactive_exact_rule_is_unchanged_for_code_spans():
    """Only the loose autonomous lane peels code formatting."""
    assert not is_intentional_silence_response("`[SILENT]`")


# Whole replies that are a damaged ``[SILENT]``: the six real leaks from a 265-reply cron replay
# (PR #158289 thread) plus the shapes the salvaged PRs reported. Each one reached the user's chat.
_DAMAGED_SILENT_REPLIES = (
    "[", "[\n", "[S", "[SIL", "[SILEN",  # provider cut the reply off mid-marker
    "[SILENT", "[silent", "[SILENT\n",  # dropped closing bracket (#85214, #51445)
    "[SLENT]", "[SLIENT]", "[SILNET]", "[SILENTT]", "[SIILENT]", "[SILEMT]", "[SLENT", "[ SLIENT ]",
    "[ SILENT ]", "[SILENT ]", "[ SILENT]", "[  SILENT\t]", "[\n\nSILENT]", "[\nSILENT\n]",
    "  [SILENT]  \n",
    "[\u200bSILENT]", "\ufeff[SLENT]", "[SIL\u200bENT]",
    "[ＳＩＬＥＮＴ]", "［SILENT］",  # fullwidth, folded by NFKC
    "[S\u0130LENT]",  # dotted capital I
    "`[SLIENT]`", "```\n[SLENT]\n```", "**[ SILENT ]**", "[SILENT].",
)

# Real content that merely looks bracketed or mentions the marker: always delivered.
_MUST_DELIVER_REPLIES = (
    "[URGENT]", "[ALERT]", "[SILVER] price moved", "[SLENT] extra words", "[SILVER]", "[SILENCE]",
    "[SILENTLY]", "[LENT]", "[SIGNAL]", "[TALENT]", "[CLIENT]", "[SILENT-mode] rollout finished",
    "[SILENT No changes detected", "[SLIENT] 2 deals moved", "[ SILVER", "[ok]", "[]", "[ ]",
    "S", "SLENT", "Silent retry succeeded", "Nothing new [SLENT] but here is the digest",
    "Reply with `[SILENT]` when there is nothing new.", "Price up 3%\n\n[SILVER]",
    "Built a helper where --silent-empty emits [SILENT] when empty.",
    "[\n\nSILVER moved 3%]", "\u200b\ufeff", "\u200b\n\u200b", "",
    "```\n[SILENT] handling is enabled\n```", "```\n[SLENT] handling is enabled\n```",
)


def test_damaged_silent_marker_corpus_never_reaches_the_chat_while_real_text_does():
    """A whole autonomous reply within one letter edit of ``[SILENT]`` (or cut off mid-marker) is
    silence; any reply with a second word, or a bracketed word two edits away, is delivered."""
    leaked = [r for r in _DAMAGED_SILENT_REPLIES if not is_autonomous_silence_response(r)]
    swallowed = [r for r in _MUST_DELIVER_REPLIES if is_autonomous_silence_response(r)]
    assert (leaked, swallowed) == ([], [])


def test_literal_command_output_stays_text(tmp_path):
    import asyncio
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, Mock
    from cron.scheduler import _final_response_from_result, _is_cron_silence_response
    from gateway.platforms.api_server import _resolve_media_to_data_urls
    from gateway.platforms.base import BasePlatformAdapter as Adapter
    from gateway.run import Platform, _sanitize_gateway_final_response
    from gateway.run_background import GatewayBackgroundMixin
    from gateway.run_turn_runner import TurnRunner
    from gateway.session import SessionSource

    path = tmp_path / "report.csv"
    path.touch()
    png = tmp_path / "shot.png"
    png.write_bytes(b"\x89PNG\r\n\x1a\n")
    turn = object.__new__(TurnRunner)
    turn._ctx = Mock(result_holder=[None], source=SimpleNamespace(platform=Platform.TELEGRAM))
    payload = (
        f"```\n{path}\nMEDIA:{png}\n![a](https://a/b.png)\n<img src=x>\n"
        f"[[tag]]\n[[[audio_as_voice]]\n[[[as_document]]\nNO_REPLY\nSILENT"
    )
    markers = ("NO_REPLY", "[SILENT]", "SILENT", "[SLENT]", "[", "审核")
    for output in (*markers, "HTTP 429 Too Many Requests", payload):
        result = {"literal_output": True, "final_response": output}
        turn._finish_stream_consumer(result, [], None)
        text = result["final_response"]
        assert not is_intentional_silence_response(text)
        assert not is_autonomous_silence_response(text)
        assert strip_trailing_silence_marker(text) == _sanitize_gateway_final_response(Platform.TELEGRAM, text) == text
        assert Adapter.extract_media(text) == Adapter.extract_images(text) == Adapter.extract_local_files(text) == ([], text)
        assert _resolve_media_to_data_urls(text) == text
        assert output.splitlines()[-1] in text

    # Local CLI/TUI/Desktop and authority-routed API_SERVER keep literal output unfenced while
    # suppressing silence-marker interpretation.
    for raw_platform in (Platform.LOCAL, Platform.API_SERVER):
        raw_turn = object.__new__(TurnRunner)
        raw_turn._ctx = Mock(result_holder=[None], source=SimpleNamespace(platform=raw_platform))
        raw_result = {"literal_output": True, "final_response": "NO_REPLY\n`ok`"}
        raw_turn._finish_stream_consumer(raw_result, [], None)
        assert raw_result["final_response"] == "NO_REPLY\n`ok`"
    assert not is_intentional_silence_agent_result({"literal_output": True}, "NO_REPLY")

    assert _resolve_media_to_data_urls(f"MEDIA:{png}", literal=True) == f"MEDIA:{png}"
    for marker in (*markers, payload):
        cron_text = _final_response_from_result({"literal_output": True, "final_response": marker}, "jid", "job", None)
        assert not _is_cron_silence_response(cron_text)
        assert Adapter.extract_media(cron_text) == ([], cron_text)

    adapter = SimpleNamespace(
        extract_media=Adapter.extract_media, extract_images=Adapter.extract_images,
        send=AsyncMock(), send_image=AsyncMock(), send_document=AsyncMock(),
        send_video=AsyncMock(), send_voice=AsyncMock(),
    )
    runner = object.__new__(GatewayBackgroundMixin)
    runner._delivery_adapter_for = lambda _s: adapter
    runner._thread_metadata_for_source = lambda _s, _m: {}
    runner._resolve_session_agent_runtime = lambda **_kw: ("m", {"api_key": "k"})
    runner._resolve_turn_toolsets = lambda *_a: ([], [])
    runner._provider_routing = {}
    runner._resolve_session_reasoning_config = lambda **_kw: None
    runner._resolve_session_service_tier = lambda **_kw: None
    runner._resolve_turn_agent_config = lambda *_a, **_kw: {"model": "m", "runtime": {}}
    runner._run_in_executor_with_context = AsyncMock(return_value={"literal_output": True, "final_response": payload})
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="1", user_id="u",
                           user_name="u", chat_name="c", chat_type="dm")
    asyncio.run(runner._run_background_task_inner("check", source, "t1"))
    assert adapter.send.await_count == 1
    assert adapter.send_image.await_count == 0 and adapter.send_document.await_count == 0


def test_local_settlement_preserves_multiline_literal_command_output_on_replay():
    """LOCAL settlement/replay must keep trailing silence markers inside literal command output."""
    import asyncio
    from types import SimpleNamespace
    from unittest.mock import AsyncMock
    import pytest

    from gateway.reply_delivery import settle_managed_reply, settle_queued_local_reply
    from gateway.run import Platform
    from gateway.run_turn_persistence import GatewayTurnPersistenceMixin
    from gateway.session import SessionSource
    from gateway.session_results import execution_result

    multiline = "DEPLOY_CHECK_OK\nNO_REPLY"
    local_source = SessionSource(platform=Platform.LOCAL, chat_id="local", user_id="u",
                                 user_name="u", chat_name="c", chat_type="dm")
    class _Persister(GatewayTurnPersistenceMixin):
        _is_intentional_silence = staticmethod(is_intentional_silence_agent_result)

        def _silence_allowed_for_source(self, *_a, **_kw):
            return True

        _clear_restart_failure_count = AsyncMock()
        async_session_store = SimpleNamespace(clear_resume_pending=AsyncMock())

    persister = _Persister()
    captured = {"result": {"final_response": multiline, "literal_output": True}}
    token = execution_result.set(captured)
    try:
        shaped, silenced, _ = asyncio.run(persister._hmwa_shape_agent_response(
            {"final_response": multiline, "literal_output": True, "messages": []},
            local_source, [], SimpleNamespace(session_id="s1"), "sk", "qk", 1, "s1", "local", 0.0,
            persist_user_display_kind="cron", reply_expected=False,
        ))
    finally:
        execution_result.reset(token)
    assert not silenced
    assert shaped == multiline
    assert captured["result"]["final_response"] == multiline
    assert captured["result"]["silenced"] is False

    ctx = SimpleNamespace(source=local_source, persist_user_display_kind="cron",
                          reply_expected=False, queued_held_reply=None)
    queued_receipt = {"final_response": multiline, "literal_output": True}
    q_silent, q_text = asyncio.run(settle_queued_local_reply(
        persister, ctx, {"final_response": multiline, "literal_output": True, "silence_turn_id": "t1"},
        multiline, queued_receipt, True,
    ))
    assert not q_silent and q_text == multiline
    assert ctx.queued_held_reply == multiline
    assert queued_receipt["final_response"] == multiline

    from agent.managed_worker import accept_result, result_frame

    frame = {"policy": {"request_json": '{"turn_v1": {"automation_kind": "internal_notification"}}'}}
    for payload in (multiline, "NO_REPLY"):
        accepted, _ = accept_result(result_frame({
            "final_response": payload, "literal_output": True, "completed": True,
        }))
        assert accepted.get("literal_output") is True
        assert settle_managed_reply(SimpleNamespace(), accepted, frame, session_id="s1") == payload
        assert accepted["final_response"] == payload
        assert accepted["silenced"] is False
    with pytest.raises(ValueError, match="invalid_worker_result"):
        accept_result({"final_response": "ok", "literal_output": "yes"})
