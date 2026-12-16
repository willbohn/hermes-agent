"""Regression tests for Codex pool credential pinning, strict rotation, and fallback restore (#171024).

Split from test_codex_pool_catalog_discovery.py to stay within the per-file line target.
"""

from __future__ import annotations

import json
import sys
import time
from types import SimpleNamespace

import pytest

import agent.model_metadata as mm
from hermes_cli.model_switch import switch_model
from tests.hermes_cli.test_codex_pool_catalog_discovery import (
    ASTRA_MODELS,
    CHATGPT,
    LUNA_MODELS,
    OTHER_GATEWAY,
    _codex_jwt,
    _pool_entry,
    _setup_pool_home,
)


def test_gateway_model_mutation_persists_non_secret_sibling_credential_ref_and_resolves_account_b(
    tmp_path, monkeypatch,
):
    """Gateway prepare_model must bind the compatible sibling via a non-secret credential_id
    (without persisting OAuth tokens or changing pool priority) so restoring the committed policy
    resolves Account B and its endpoint on subsequent turns."""
    import asyncio
    from dataclasses import asdict

    from gateway import session_mutation_model as smm
    from gateway.run_turn_prepare import _resolve_policy_agent_runtime
    from gateway.session_policy import bind_launch_key, build_policy, restore_policy, route_launch_key
    from gateway.session_worker_construct import route_runtime, worker_route
    from persistence_assembly import open_persistence, profile_scope

    token_a, token_b = _codex_jwt("acct-gw-luna"), _codex_jwt("acct-gw-astra")
    auth_path, _seen = _setup_pool_home(
        tmp_path,
        monkeypatch,
        [_pool_entry("a", token_a, priority=0), _pool_entry("b", token_b, priority=1)],
        {(token_a, CHATGPT): LUNA_MODELS, (token_b, CHATGPT): ASTRA_MODELS},
    )
    home = auth_path.parent
    workspace = tmp_path / "ws"
    workspace.mkdir()
    store = open_persistence(profile_scope(home))
    try:
        active_policy = [None]
        runner = SimpleNamespace()
        authority = SimpleNamespace(
            profile_id=str(home),
            instance_id="inst-codex",
            epoch=1,
            persistence=store,
            runner=runner,
            sessions={},
        )
        runner._session_authority = authority
        runner._resolve_session_agent_runtime = lambda *, source, session_key, fallback=True: (
            _resolve_policy_agent_runtime(runner, active_policy[0], fallback=fallback)
        )
        live = SimpleNamespace(source="cli", route="sess-codex")
        base_cfg = {"model": {"provider": "openai-codex", "default": "gpt-6-luna", "base_url": CHATGPT}}
        initial = build_policy(
            {"source": "cli", "cwd": str(workspace), "toolsets": [], "api_key": token_a},
            base_cfg,
            profile_terminal=False,
        )
        initial = bind_launch_key(authority, "sess-codex", initial, token_a)

        async def _no_guard(*_a):
            return None

        monkeypatch.setattr(smm, "_selection_guard_refusal", _no_guard)

        def _mutate(current_policy, target_model: str):
            active_policy[0] = current_policy
            prepared = {
                "snapshot": {
                    "target": "sess-codex",
                    "target_revision": 1,
                    "receipt": {"session_id": "sess-codex", "policy": asdict(current_policy)},
                }
            }
            return asyncio.run(smm.prepare_model(authority, live, {"model": target_model}, prepared))

        # 1. Switch from Account A (Luna-only, with launch key bound to A) to Account B's Astra -900k.
        committed_b = _mutate(initial, "gpt-6.4-astra-900k")
        assert token_a not in committed_b["policy"]["config_json"]
        assert token_b not in committed_b["policy"]["config_json"]
        assert committed_b["policy"]["credential_ref"] is None
        restored_b = restore_policy(committed_b["policy"])
        frozen_b, model_b = restored_b.effective(authority)
        assert frozen_b["model"]["credential_id"] == "b"
        assert model_b == "gpt-6.4-astra-900k"
        rt_b, fb_b = route_runtime(restored_b, frozen_b, model_b, route_launch_key(authority, restored_b, frozen_b))
        assert fb_b is None
        assert rt_b["api_key"] == token_b
        assert rt_b["base_url"] == CHATGPT
        worker_b = worker_route(restored_b, {"api_key": None})
        assert worker_b["api_key"] == token_b
        assert worker_b["base_url"] == CHATGPT

        # 2. Switching to another B-only model keeps the B binding without reverting to primary A.
        committed_b2 = _mutate(restored_b, "gpt-6.4-astra")
        restored_b2 = restore_policy(committed_b2["policy"])
        frozen_b2, model_b2 = restored_b2.effective(authority)
        assert frozen_b2["model"]["credential_id"] == "b"
        rt_b2, _ = route_runtime(restored_b2, frozen_b2, model_b2, route_launch_key(authority, restored_b2, frozen_b2))
        assert rt_b2["api_key"] == token_b

        # 3. Switching back to an A-only model replaces the stale B binding with A (so non-priority
        #    pool strategies or priority reorders cannot route Luna to Astra-only B) and resolves Account A.
        committed_a = _mutate(restored_b2, "gpt-6-luna-900k")
        restored_a = restore_policy(committed_a["policy"])
        frozen_a, model_a = restored_a.effective(authority)
        assert frozen_a["model"]["credential_id"] == "a"
        rt_a, _ = route_runtime(restored_a, frozen_a, model_a, route_launch_key(authority, restored_a, frozen_a))
        assert rt_a["api_key"] == token_a
        assert rt_a["base_url"] == CHATGPT

        # Global pool priority remains untouched.
        persisted_pool = json.loads(auth_path.read_text(encoding="utf-8"))["credential_pool"]["openai-codex"]
        assert [(row["id"], row["priority"]) for row in persisted_pool] == [("a", 0), ("b", 1)]
    finally:
        store.close()


@pytest.mark.parametrize("failure_mode", ["removed", "exhausted"])
def test_unavailable_pinned_codex_credential_refuses_incompatible_fallback_across_runtime_paths(
    tmp_path, monkeypatch, failure_mode,
):
    """When a committed gateway session's pinned sibling Account B is removed or exhausted,
    pool selection and both gateway/explicit runtime paths must refuse incompatible Account A
    (even when live probes fail) unless a proven-compatible sibling C exists, while still allowing
    the user to switch away to Account A's model."""
    import asyncio
    from dataclasses import asdict

    from agent.credential_pool import STATUS_EXHAUSTED, load_pool
    from gateway import session_mutation_model as smm
    from gateway.run_turn_prepare import _resolve_policy_agent_runtime
    from gateway.session_policy import bind_launch_key, build_policy, restore_policy, route_launch_key
    from gateway.session_worker_construct import route_runtime, worker_route
    from hermes_cli.auth import AuthError
    from hermes_cli.runtime_provider import frozen_runtime_config, resolve_runtime_provider
    from persistence_assembly import open_persistence, profile_scope

    token_a = _codex_jwt("acct-pin-luna")
    token_b = _codex_jwt("acct-pin-astra")
    token_c = _codex_jwt("acct-pin-astra-c")
    catalogs = {
        (token_a, CHATGPT): LUNA_MODELS,
        (token_b, CHATGPT): ASTRA_MODELS,
        (token_c, CHATGPT): ASTRA_MODELS,
    }
    auth_path, _seen = _setup_pool_home(
        tmp_path,
        monkeypatch,
        [_pool_entry("a", token_a, priority=0), _pool_entry("b", token_b, priority=1)],
        catalogs,
    )
    home = auth_path.parent
    workspace = tmp_path / "ws"
    workspace.mkdir()
    store = open_persistence(profile_scope(home))
    try:
        active_policy = [None]
        runner = SimpleNamespace()
        authority = SimpleNamespace(
            profile_id=str(home),
            instance_id="inst-codex-pin",
            epoch=1,
            persistence=store,
            runner=runner,
            sessions={},
        )
        runner._session_authority = authority
        runner._resolve_session_agent_runtime = lambda *, source, session_key, fallback=True: (
            _resolve_policy_agent_runtime(runner, active_policy[0], fallback=fallback)
        )
        live = SimpleNamespace(source="cli", route="sess-codex-pin")
        base_cfg = {"model": {"provider": "openai-codex", "default": "gpt-6-luna", "base_url": CHATGPT}}
        initial = build_policy(
            {"source": "cli", "cwd": str(workspace), "toolsets": [], "api_key": token_a, "base_url": CHATGPT},
            base_cfg,
            profile_terminal=False,
        )
        initial = bind_launch_key(authority, "sess-codex-pin", initial, token_a)

        async def _no_guard(*_a):
            return None

        monkeypatch.setattr(smm, "_selection_guard_refusal", _no_guard)

        def _mutate(current_policy, target_model: str):
            active_policy[0] = current_policy
            prepared = {
                "snapshot": {
                    "target": "sess-codex-pin",
                    "target_revision": 1,
                    "receipt": {"session_id": "sess-codex-pin", "policy": asdict(current_policy)},
                }
            }
            return asyncio.run(smm.prepare_model(authority, live, {"model": target_model}, prepared))

        committed_b = _mutate(initial, "gpt-6.4-astra-900k")
        restored_b = restore_policy(committed_b["policy"])
        frozen_b, model_b = restored_b.effective(authority)
        assert frozen_b["model"]["credential_id"] == "b"

        # Make pinned Account B unavailable while healthy Account A (Luna-only) remains.
        auth_data = json.loads(auth_path.read_text(encoding="utf-8"))
        if failure_mode == "removed":
            auth_data["credential_pool"]["openai-codex"] = [
                row for row in auth_data["credential_pool"]["openai-codex"] if row["id"] != "b"
            ]
        else:
            now = time.time()
            for row in auth_data["credential_pool"]["openai-codex"]:
                if row["id"] == "b":
                    row["last_status"] = STATUS_EXHAUSTED
                    row["last_status_at"] = now
                    row["last_error_code"] = "429"
                    row["last_error_reason"] = "rate_limit_exceeded"
                    row["last_error_reset_at"] = now + 3600
        auth_path.write_text(json.dumps(auth_data), encoding="utf-8")

        # Pool selection primitives treat credential_id as a strict binding, not a soft preference.
        pool = load_pool("openai-codex")
        assert pool is not None
        assert pool.select(model="gpt-6.4-astra-900k", endpoint_url=CHATGPT, credential_id="b") is None
        assert pool.choose(model="gpt-6.4-astra-900k", endpoint_url=CHATGPT, credential_id="b") is None
        assert pool.peek(model="gpt-6.4-astra-900k", endpoint_url=CHATGPT, credential_id="b") is None

        # Both gateway runtime paths and explicit-base-URL resolution refuse incompatible Account A.
        with pytest.raises(AuthError) as rt_exc:
            route_runtime(restored_b, frozen_b, model_b, route_launch_key(authority, restored_b, frozen_b))
        assert rt_exc.value.code == "codex_pinned_credential_unavailable"

        with pytest.raises(AuthError) as worker_exc:
            worker_route(restored_b, {"api_key": None})
        assert worker_exc.value.code == "codex_pinned_credential_unavailable"

        with frozen_runtime_config(frozen_b):
            with pytest.raises(AuthError) as explicit_exc:
                resolve_runtime_provider(
                    requested="openai-codex", explicit_base_url=CHATGPT, target_model=model_b,
                )
        assert explicit_exc.value.code == "codex_pinned_credential_unavailable"

        # Even when live catalog probes fail (503), unproven Account A must still be refused.
        orig_httpx = sys.modules["httpx"]
        monkeypatch.setitem(
            sys.modules,
            "httpx",
            SimpleNamespace(get=lambda *_a, **_kw: SimpleNamespace(status_code=503, json=dict)),
        )
        with pytest.raises(AuthError) as offline_exc:
            route_runtime(restored_b, frozen_b, model_b, route_launch_key(authority, restored_b, frozen_b))
        assert offline_exc.value.code == "codex_pinned_credential_unavailable"
        monkeypatch.setitem(sys.modules, "httpx", orig_httpx)

        # The session can still leave the unresolvable pinned route via /model to an A-supported model.
        # When B was removed (only A remains), the pin clears; when B is still in the pool (exhausted),
        # A stays pinned so B waking up later cannot receive Luna-only traffic.
        recovered_a = _mutate(restored_b, "gpt-6-luna")
        restored_a = restore_policy(recovered_a["policy"])
        frozen_a, model_a = restored_a.effective(authority)
        if failure_mode == "removed":
            assert "credential_id" not in frozen_a["model"]
        else:
            assert frozen_a["model"]["credential_id"] == "a"
        rt_a, _ = route_runtime(restored_a, frozen_a, model_a, route_launch_key(authority, restored_a, frozen_a))
        assert rt_a["api_key"] == token_a

        # Adding a proven-compatible same-endpoint sibling C lets the pinned session resolve C.
        auth_data["credential_pool"]["openai-codex"].append(_pool_entry("c", token_c, priority=2))
        auth_path.write_text(json.dumps(auth_data), encoding="utf-8")
        rt_c, fb_c = route_runtime(restored_b, frozen_b, model_b, route_launch_key(authority, restored_b, frozen_b))
        assert fb_c is None
        assert rt_c["api_key"] == token_c
        assert rt_c["base_url"] == CHATGPT
        worker_c = worker_route(restored_b, {"api_key": None})
        assert worker_c["api_key"] == token_c
        assert worker_c["base_url"] == CHATGPT
    finally:
        store.close()


def test_setup_flow_reconciles_and_persists_sibling_credential_for_reload(tmp_path, monkeypatch):
    """Selecting a sibling-only model in Codex setup must reconcile its compatible credential
    before confirmation, persist the non-secret credential_id and endpoint (with no OAuth token),
    resolve Account B after reloading config.yaml, and clear credential_id when switching back to A."""
    from hermes_cli.config import load_config
    from hermes_cli.model_setup_flows import _model_flow_openai_codex
    from hermes_cli.runtime_provider import resolve_runtime_provider

    token_a = _codex_jwt("acct-setup-luna")
    token_b = _codex_jwt("acct-setup-astra")
    catalogs = {(token_a, OTHER_GATEWAY): list(LUNA_MODELS), (token_b, OTHER_GATEWAY): list(ASTRA_MODELS)}
    auth_path, _seen = _setup_pool_home(
        tmp_path,
        monkeypatch,
        [
            _pool_entry("a", token_a, priority=0, base_url=OTHER_GATEWAY),
            _pool_entry("b", token_b, priority=1, base_url=OTHER_GATEWAY),
        ],
        catalogs,
    )
    config_path = auth_path.parent / "config.yaml"
    config_path.write_text("model:\n  provider: openai-codex\n  default: gpt-6-luna\n", encoding="utf-8")

    guard_calls: list[dict[str, str]] = []

    def fake_confirm_guards(model_id, *, provider="", base_url="", api_key="", include_kinds=None):
        guard_calls.append({"model": model_id, "provider": provider, "base_url": base_url, "api_key": api_key})
        return True

    monkeypatch.setattr("hermes_cli.model_setup_flows._oauth_gate", lambda *_a, **_kw: True)
    monkeypatch.setattr("hermes_cli.auth_model_picker._confirm_selection_guards", fake_confirm_guards)
    monkeypatch.setattr("hermes_cli.auth._prompt_model_selection", lambda models, **_kw: "gpt-6.4-astra-900k")

    _model_flow_openai_codex({}, current_model="gpt-6-luna")

    # Confirmation guards received Account B's reconciled token and endpoint, not Account A's.
    assert guard_calls == [{
        "model": "gpt-6.4-astra-900k",
        "provider": "openai-codex",
        "base_url": OTHER_GATEWAY,
        "api_key": token_b,
    }]
    raw_cfg = config_path.read_text(encoding="utf-8")
    assert token_a not in raw_cfg
    assert token_b not in raw_cfg

    reloaded = load_config()
    assert reloaded["model"]["default"] == "gpt-6.4-astra-900k"
    assert reloaded["model"]["provider"] == "openai-codex"
    assert reloaded["model"]["base_url"] == OTHER_GATEWAY
    assert reloaded["model"]["credential_id"] == "b"

    rt_b = resolve_runtime_provider()
    assert rt_b["api_key"] == token_b
    assert rt_b["base_url"] == OTHER_GATEWAY
    persisted_pool = json.loads(auth_path.read_text(encoding="utf-8"))["credential_pool"]["openai-codex"]
    assert [(row["id"], row["priority"]) for row in persisted_pool] == [("a", 0), ("b", 1)]

    # Re-running setup and choosing A-only gpt-6-luna replaces stale B binding with A (protecting
    # against non-priority strategies or priority reorders), while a model offered by every same-route
    # account clears credential_id so ordinary pool strategies apply.
    monkeypatch.setattr("hermes_cli.auth._prompt_model_selection", lambda models, **_kw: "gpt-6-luna")
    _model_flow_openai_codex({}, current_model="gpt-6.4-astra-900k")
    reloaded_a = load_config()
    assert reloaded_a["model"]["default"] == "gpt-6-luna"
    assert reloaded_a["model"]["base_url"] == OTHER_GATEWAY
    assert reloaded_a["model"]["credential_id"] == "a"
    rt_a = resolve_runtime_provider()
    assert rt_a["api_key"] == token_a
    assert rt_a["base_url"] == OTHER_GATEWAY

    # Switching to a shared model advertised by both A and B clears credential_id.
    shared = [{"slug": "gpt-6-shared", "visibility": "list", "priority": 1}]
    catalogs[(token_a, OTHER_GATEWAY)] = LUNA_MODELS + shared
    catalogs[(token_b, OTHER_GATEWAY)] = ASTRA_MODELS + shared
    monkeypatch.setattr("hermes_cli.auth._prompt_model_selection", lambda models, **_kw: "gpt-6-shared")
    _model_flow_openai_codex({}, current_model="gpt-6-luna")
    reloaded_shared = load_config()
    assert reloaded_shared["model"]["default"] == "gpt-6-shared"
    assert "credential_id" not in reloaded_shared["model"]


@pytest.mark.parametrize(
    ("status_code", "reason", "error_context"),
    [
        (429, "rate_limit", {"reason": "usage_limit_reached", "message": "quota exceeded"}),
        (402, "billing", {"reason": "billing_error", "message": "insufficient quota"}),
    ],
)
def test_pinned_codex_live_rotation_refuses_incompatible_and_rotates_only_to_compatible(
    tmp_path, monkeypatch, status_code, reason, error_context,
):
    """Live inference failure recovery (429/402) on a pinned Codex runtime must never rotate
    onto incompatible Luna-only Account A or an unproven (503) sibling, and must rotate onto
    a live-proven compatible sibling Account C without bumping Account A's request count."""
    from agent.agent_runtime_helpers import recover_with_credential_pool, sync_credential_pool_entry_id
    from agent.client_lifecycle import ClientLifecycleMixin
    from agent.error_classifier import FailoverReason
    from hermes_cli.runtime_provider import frozen_runtime_config, resolve_runtime_provider

    token_a = _codex_jwt("acct-rot-luna")
    token_b = _codex_jwt("acct-rot-astra-b")
    token_c = _codex_jwt("acct-rot-astra-c")
    catalogs = {(token_a, CHATGPT): LUNA_MODELS, (token_b, CHATGPT): ASTRA_MODELS}
    auth_path, _seen = _setup_pool_home(
        tmp_path,
        monkeypatch,
        [_pool_entry("a", token_a, priority=0), _pool_entry("b", token_b, priority=1)],
        catalogs,
    )
    pinned_cfg = {
        "model": {
            "provider": "openai-codex",
            "default": "gpt-6.4-astra-900k",
            "base_url": CHATGPT,
            "credential_id": "b",
        }
    }

    import types

    def _build_agent(rt):
        agent = SimpleNamespace(
            provider=rt["provider"],
            requested_provider=rt["requested_provider"],
            model="gpt-6.4-astra-900k",
            api_mode=rt["api_mode"],
            api_key=rt["api_key"],
            base_url=rt["base_url"],
            _client_kwargs={"api_key": rt["api_key"], "base_url": rt["base_url"]},
            _credential_pool=rt["credential_pool"],
            _credential_pool_entry_id=None,
            _credential_pool_revert_id=None,
            rebuilt_reasons=[],
        )
        agent._reapply_route_client_config = lambda *, route_changed: None
        agent._replace_primary_openai_client = lambda *, reason: agent.rebuilt_reasons.append(reason) or True
        agent._swap_credential = types.MethodType(ClientLifecycleMixin._swap_credential, agent)
        sync_credential_pool_entry_id(agent)
        return agent

    failover_reason = FailoverReason.rate_limit if reason == "rate_limit" else FailoverReason.billing

    # 1. Only incompatible Luna-only Account A is available: live recovery declines rotation.
    with frozen_runtime_config(pinned_cfg):
        rt = resolve_runtime_provider(requested="openai-codex", target_model="gpt-6.4-astra-900k")
    assert rt["api_key"] == token_b
    agent = _build_agent(rt)
    assert agent._credential_pool_entry_id == "b"
    recovered, _retried = recover_with_credential_pool(
        agent,
        status_code=status_code,
        has_retried_429=True,
        classified_reason=failover_reason,
        error_context=dict(error_context),
    )
    assert recovered is False
    assert agent.api_key == token_b
    assert agent._credential_pool_entry_id == "b"
    entry_a = next(e for e in agent._credential_pool.entries() if e.id == "a")
    assert entry_a.request_count == 0
    # Defense-in-depth: direct _swap_credential also refuses incompatible Account A.
    assert agent._swap_credential(entry_a) is False
    assert agent.api_key == token_b

    # 2. Sibling C exists but catalog probe returns HTTP 503: fail closed, decline rotation.
    auth_data = json.loads(auth_path.read_text(encoding="utf-8"))
    auth_data["credential_pool"]["openai-codex"] = [
        _pool_entry("a", token_a, priority=0),
        _pool_entry("b", token_b, priority=1),
        _pool_entry("c", token_c, priority=2),
    ]
    auth_path.write_text(json.dumps(auth_data), encoding="utf-8")
    orig_httpx = sys.modules["httpx"]

    def _get_503_for_c(url, headers=None, timeout=10):
        token = (headers or {}).get("Authorization", "").removeprefix("Bearer ").strip()
        if token == token_c:
            return SimpleNamespace(status_code=503, json=dict)
        return orig_httpx.get(url, headers=headers, timeout=timeout)

    monkeypatch.setitem(sys.modules, "httpx", SimpleNamespace(get=_get_503_for_c))
    with frozen_runtime_config(pinned_cfg):
        rt_unproven = resolve_runtime_provider(requested="openai-codex", target_model="gpt-6.4-astra-900k")
    agent_unproven = _build_agent(rt_unproven)
    recovered_unproven, _ = recover_with_credential_pool(
        agent_unproven,
        status_code=status_code,
        has_retried_429=True,
        classified_reason=failover_reason,
        error_context=dict(error_context),
    )
    assert recovered_unproven is False
    assert agent_unproven.api_key == token_b
    assert next(e for e in agent_unproven._credential_pool.entries() if e.id == "a").request_count == 0

    # 3. Sibling C confirms Astra-900k live: rotation skips incompatible A and installs C.
    catalogs[(token_c, CHATGPT)] = ASTRA_MODELS
    monkeypatch.setitem(sys.modules, "httpx", orig_httpx)
    auth_data["credential_pool"]["openai-codex"] = [
        _pool_entry("a", token_a, priority=0),
        _pool_entry("b", token_b, priority=1),
        _pool_entry("c", token_c, priority=2),
    ]
    auth_path.write_text(json.dumps(auth_data), encoding="utf-8")
    with frozen_runtime_config(pinned_cfg):
        rt_ok = resolve_runtime_provider(requested="openai-codex", target_model="gpt-6.4-astra-900k")
    agent_ok = _build_agent(rt_ok)
    recovered_ok, _ = recover_with_credential_pool(
        agent_ok,
        status_code=status_code,
        has_retried_429=True,
        classified_reason=failover_reason,
        error_context=dict(error_context),
    )
    assert recovered_ok is True
    assert agent_ok.api_key == token_c
    assert agent_ok._credential_pool_entry_id == "c"
    assert next(e for e in agent_ok._credential_pool.entries() if e.id == "a").request_count == 0


def test_primary_compatible_codex_account_keeps_pin_under_non_priority_strategy_and_reorder(
    tmp_path, monkeypatch,
):
    """When discovery primary Account A uniquely supports Luna while sibling Account B only
    supports Astra, selecting Luna (from A or while switching away from stale pin B) must keep
    a durable credential_id='a' binding so reloads under least_used or reordered pool priorities
    never route Luna to incompatible Account B."""
    from hermes_cli.config import load_config
    from hermes_cli.model_switch import apply_model_selection
    from hermes_cli.runtime_provider import frozen_runtime_config, resolve_runtime_provider

    token_a = _codex_jwt("acct-primary-pin-luna")
    token_b = _codex_jwt("acct-primary-pin-astra")
    entry_a = {**_pool_entry("a", token_a, priority=0), "request_count": 10}
    entry_b = {**_pool_entry("b", token_b, priority=1), "request_count": 0}
    auth_path, _seen = _setup_pool_home(
        tmp_path,
        monkeypatch,
        [entry_a, entry_b],
        {(token_a, CHATGPT): LUNA_MODELS, (token_b, CHATGPT): ASTRA_MODELS},
    )
    config_path = auth_path.parent / "config.yaml"
    config_path.write_text(
        "credential_pool_strategies:\n"
        "  openai-codex: least_used\n"
        "model:\n"
        "  provider: openai-codex\n"
        "  default: gpt-6-luna\n"
        f"  base_url: {CHATGPT}\n",
        encoding="utf-8",
    )

    # Sanity check: without credential_id, least_used would pick B (request_count=0 < 10).
    unpinned_rt = resolve_runtime_provider(requested="openai-codex", target_model="gpt-6-luna")
    assert unpinned_rt["api_key"] == token_b

    # 1. Selecting Luna while already on discovery primary A preserves credential_id='a'.
    res_from_a = switch_model(
        "gpt-6-luna",
        current_provider="openai-codex",
        current_model="gpt-6-luna",
        current_base_url=CHATGPT,
        current_api_key=token_a,
    )
    assert res_from_a.success is True
    assert res_from_a.credential_id == "a"
    cfg_from_a = load_config()
    cfg_from_a["model"] = apply_model_selection(cfg_from_a["model"], res_from_a)
    assert cfg_from_a["model"]["credential_id"] == "a"
    with frozen_runtime_config(cfg_from_a):
        rt_least_used = resolve_runtime_provider(requested="openai-codex", target_model="gpt-6-luna")
    assert rt_least_used["api_key"] == token_a

    # 2. Switching away from a stale B binding to Luna replaces 'b' with 'a' (never drops to unpinned).
    res_from_b = switch_model(
        "gpt-6-luna",
        current_provider="openai-codex",
        current_model="gpt-6.4-astra-900k",
        current_base_url=CHATGPT,
        current_api_key=token_b,
    )
    assert res_from_b.success is True
    assert res_from_b.credential_id == "a"
    stale_b_model_cfg = {
        "provider": "openai-codex",
        "default": "gpt-6.4-astra-900k",
        "base_url": CHATGPT,
        "credential_id": "b",
    }
    updated_model_cfg = apply_model_selection(stale_b_model_cfg, res_from_b)
    assert updated_model_cfg["credential_id"] == "a"

    # 3. Reordering B ahead of A under fill_first still resolves Account A via the durable pin.
    auth_data = json.loads(auth_path.read_text(encoding="utf-8"))
    auth_data["credential_pool"]["openai-codex"] = [
        _pool_entry("b", token_b, priority=0),
        _pool_entry("a", token_a, priority=1),
    ]
    auth_path.write_text(json.dumps(auth_data), encoding="utf-8")
    reordered_cfg = {
        "credential_pool_strategies": {"openai-codex": "fill_first"},
        "model": updated_model_cfg,
    }
    with frozen_runtime_config(reordered_cfg):
        rt_reordered = resolve_runtime_provider(requested="openai-codex", target_model="gpt-6-luna")
    assert rt_reordered["api_key"] == token_a


def test_codex_live_rotation_swap_and_fallback_restore_honor_base_and_same_principal_benches(
    tmp_path, monkeypatch,
):
    """Live rotation, direct _swap_credential, fallback primary restoration, and pinned startup
    must honor base-model entitlement benches against extended -900k variants as well as
    same-principal sibling benches, without incrementing request_count on rejected entries."""
    import types

    from agent.agent_runtime_helpers import (
        _rebind_primary_credential_pool,
        recover_with_credential_pool,
        sync_credential_pool_entry_id,
    )
    from agent.client_lifecycle import ClientLifecycleMixin
    from agent.credential_pool import load_pool
    from agent.error_classifier import FailoverReason
    from agent.primary_runtime_snapshot import _snapshot_primary_runtime
    from hermes_cli.auth import AuthError
    from hermes_cli.runtime_provider import frozen_runtime_config, resolve_runtime_provider

    future = time.time() + 365 * 86_400
    exact_bench_fields = {
        "model_cooldowns": {"gpt-6.4-astra-900k": future},
        "model_cooldown_kinds": {"gpt-6.4-astra-900k": "entitlement"},
    }
    base_bench_fields = {
        "model_cooldowns": {"gpt-6.4-astra": future},
        "model_cooldown_kinds": {"gpt-6.4-astra": "entitlement"},
    }
    token_b = _codex_jwt("acct-bench-rot-b")
    token_c_exact = _codex_jwt("acct-bench-rot-c-exact")
    token_c = _codex_jwt("acct-bench-rot-c")
    token_d = _codex_jwt("acct-bench-rot-shared", exp_offset=86_400)
    token_d_peer = _codex_jwt("acct-bench-rot-shared", exp_offset=90_000)
    token_e = _codex_jwt("acct-bench-rot-e")

    catalogs = {
        (token_b, CHATGPT): ASTRA_MODELS,
        (token_c_exact, CHATGPT): ASTRA_MODELS,
        (token_c, CHATGPT): ASTRA_MODELS,
        (token_d, CHATGPT): ASTRA_MODELS,
        (token_d_peer, CHATGPT): ASTRA_MODELS,
        (token_e, CHATGPT): ASTRA_MODELS,
    }
    entries_benched_only = [
        _pool_entry("b", token_b, priority=0),
        {**_pool_entry("c_exact", token_c_exact, priority=1), **exact_bench_fields},
        {**_pool_entry("c", token_c, priority=2), **base_bench_fields},
        _pool_entry("d", token_d, priority=3),
        {**_pool_entry("d_peer", token_d_peer, priority=4), **base_bench_fields},
    ]
    auth_path, _seen = _setup_pool_home(tmp_path, monkeypatch, entries_benched_only, catalogs)
    pinned_cfg = {
        "model": {
            "provider": "openai-codex",
            "default": "gpt-6.4-astra-900k",
            "base_url": CHATGPT,
            "credential_id": "b",
        }
    }

    def _build_agent(rt):
        cc = SimpleNamespace(
            model="gpt-6.4-astra-900k", base_url=rt["base_url"], api_key=rt["api_key"],
            provider=rt["provider"], context_length=900_000, threshold_tokens=700_000,
        )
        cc.update_model = lambda **kw: [setattr(cc, k, v) for k, v in kw.items()]
        agent = SimpleNamespace(
            provider=rt["provider"],
            requested_provider=rt["requested_provider"],
            model="gpt-6.4-astra-900k",
            api_mode=rt["api_mode"],
            api_key=rt["api_key"],
            base_url=rt["base_url"],
            request_overrides={},
            _client_kwargs={"api_key": rt["api_key"], "base_url": rt["base_url"]},
            _use_prompt_caching=False,
            _use_native_cache_layout=False,
            _reasoning_echo_flag=False,
            context_compressor=cc,
            _credential_pool=rt["credential_pool"],
            _credential_pool_entry_id=None,
            _credential_pool_revert_id=None,
            rebuilt_reasons=[],
        )
        agent._reapply_route_client_config = lambda *, route_changed: None
        agent._replace_primary_openai_client = lambda *, reason: agent.rebuilt_reasons.append(reason) or True
        agent._create_openai_client = lambda kwargs, *, reason, shared=True: SimpleNamespace(kwargs=dict(kwargs), reason=reason)
        agent._swap_credential = types.MethodType(ClientLifecycleMixin._swap_credential, agent)
        sync_credential_pool_entry_id(agent)
        _snapshot_primary_runtime(agent)
        return agent

    # 1. Live rotation + direct swap refuse exact-benched c_exact, base-benched C, and same-principal-benched D.
    with frozen_runtime_config(pinned_cfg):
        rt = resolve_runtime_provider(requested="openai-codex", target_model="gpt-6.4-astra-900k")
    agent = _build_agent(rt)
    recovered, _ = recover_with_credential_pool(
        agent,
        status_code=429,
        has_retried_429=True,
        classified_reason=FailoverReason.rate_limit,
        error_context={"retry_after": 600},
    )
    assert recovered is False
    assert agent.api_key == token_b
    assert agent._credential_pool_entry_id == "b"
    by_id = {e.id: e for e in agent._credential_pool.entries()}
    for eid in ("c_exact", "c", "d", "d_peer"):
        assert by_id[eid].request_count == 0
    assert agent._swap_credential(by_id["c_exact"]) is False
    assert agent._swap_credential(by_id["c"]) is False
    assert agent._swap_credential(by_id["d"]) is False
    assert agent.api_key == token_b
    assert agent._credential_pool_entry_id == "b"

    # 2. Fallback restoration refuses exact-benched pinned B, exact-benched c_exact, base-benched C, and peer-benched D.
    auth_data = json.loads(auth_path.read_text(encoding="utf-8"))
    auth_data["credential_pool"]["openai-codex"] = [
        {**_pool_entry("b", token_b, priority=0), **exact_bench_fields},
        {**_pool_entry("c_exact", token_c_exact, priority=1), **exact_bench_fields},
        {**_pool_entry("c", token_c, priority=2), **base_bench_fields},
        _pool_entry("d", token_d, priority=3),
        {**_pool_entry("d_peer", token_d_peer, priority=4), **base_bench_fields},
    ]
    auth_path.write_text(json.dumps(auth_data), encoding="utf-8")
    reloaded_pool_none = load_pool("openai-codex")
    assert reloaded_pool_none is not None
    agent._credential_pool = SimpleNamespace(provider="openrouter")
    assert _rebind_primary_credential_pool(
        agent, "openai-codex", "gpt-6.4-astra-900k",
        matches_primary=lambda obj: getattr(obj, "provider", None) == "openai-codex",
        load_primary_pool=lambda: reloaded_pool_none,
        prefetched_pool=None, prefetched=False,
    ) is False
    assert agent._credential_pool_entry_id is None
    for eid in ("b", "c_exact", "c", "d", "d_peer"):
        assert next(e for e in reloaded_pool_none.entries() if e.id == eid).request_count == 0

    # Full restore_primary_runtime() stays on fallback when no compatible replacement exists.
    from agent.agent_runtime_helpers import restore_primary_runtime
    agent._fallback_activated = True
    agent._fallback_index = 1
    agent._rate_limited_until = 0
    agent.provider = "openrouter"
    agent.requested_provider = "openrouter"
    agent.model = "openrouter/fallback-model"
    agent.base_url = "https://openrouter.ai/api/v1"
    agent.api_key = "or-fallback-key"
    agent._client_kwargs = {"api_key": "or-fallback-key", "base_url": "https://openrouter.ai/api/v1"}
    agent._credential_pool = reloaded_pool_none
    assert restore_primary_runtime(agent) is False
    assert agent._fallback_activated is True
    assert agent.provider == "openrouter"
    assert agent.api_key == "or-fallback-key"
    for eid in ("b", "c_exact", "c", "d", "d_peer"):
        assert next(e for e in reloaded_pool_none.entries() if e.id == eid).request_count == 0

    # Startup pinned resolution also refuses exact-benched B and benched siblings with account-specific AuthError.
    with frozen_runtime_config(pinned_cfg):
        with pytest.raises(AuthError) as exc_info:
            resolve_runtime_provider(requested="openai-codex", target_model="gpt-6.4-astra-900k")
    assert exc_info.value.code == "codex_pinned_credential_unavailable"

    # 3. With unbenched live-proven Account E present, rotation and full restore_primary_runtime()
    # skip c_exact, C, and D (keeping their request_count == 0) and install E.
    auth_data["credential_pool"]["openai-codex"] = [
        _pool_entry("b", token_b, priority=0),
        {**_pool_entry("c_exact", token_c_exact, priority=1), **exact_bench_fields},
        {**_pool_entry("c", token_c, priority=2), **base_bench_fields},
        _pool_entry("d", token_d, priority=3),
        {**_pool_entry("d_peer", token_d_peer, priority=4), **base_bench_fields},
        _pool_entry("e", token_e, priority=5),
    ]
    auth_path.write_text(json.dumps(auth_data), encoding="utf-8")
    with frozen_runtime_config(pinned_cfg):
        rt_with_e = resolve_runtime_provider(requested="openai-codex", target_model="gpt-6.4-astra-900k")
    agent_e = _build_agent(rt_with_e)
    recovered_e, _ = recover_with_credential_pool(
        agent_e,
        status_code=429,
        has_retried_429=True,
        classified_reason=FailoverReason.rate_limit,
        error_context={"retry_after": 600},
    )
    assert recovered_e is True
    assert agent_e.api_key == token_e
    assert agent_e._credential_pool_entry_id == "e"
    by_id_e = {e.id: e for e in agent_e._credential_pool.entries()}
    for eid in ("c_exact", "c", "d", "d_peer"):
        assert by_id_e[eid].request_count == 0

    # Full restore_primary_runtime() when pinned B is benched on base model restores cleanly onto unbenched E.
    auth_data["credential_pool"]["openai-codex"][0].update(base_bench_fields)
    auth_path.write_text(json.dumps(auth_data), encoding="utf-8")
    agent_restore = _build_agent(rt_with_e)
    agent_restore._fallback_activated = True
    agent_restore._fallback_index = 1
    agent_restore._rate_limited_until = 0
    agent_restore.provider = "openrouter"
    agent_restore.requested_provider = "openrouter"
    agent_restore.model = "openrouter/fallback-model"
    agent_restore.base_url = "https://openrouter.ai/api/v1"
    agent_restore.api_key = "or-fallback-key"
    agent_restore._client_kwargs = {"api_key": "or-fallback-key", "base_url": "https://openrouter.ai/api/v1"}
    agent_restore._credential_pool = None
    assert restore_primary_runtime(agent_restore) is True
    assert agent_restore._fallback_activated is False
    assert agent_restore._fallback_index == 0
    assert agent_restore.provider == "openai-codex"
    assert agent_restore.model == "gpt-6.4-astra-900k"
    assert agent_restore.api_key == token_e
    assert agent_restore._credential_pool_entry_id == "e"
    for eid in ("b", "c_exact", "c", "d", "d_peer"):
        assert next(e for e in agent_restore._credential_pool.entries() if e.id == eid).request_count == 0


def test_constrained_codex_fallback_restore_fails_closed_on_missing_pool_gate_error_or_swap_refusal(
    tmp_path, monkeypatch,
):
    """Constrained Codex primary restoration must stay on fallback when the primary pool is missing,
    the restore gate raises, rollback snapshot capture fails, or credential adoption / client rebuild fails."""
    import threading
    import types

    from agent.agent_runtime_helpers import restore_primary_runtime, sync_credential_pool_entry_id
    from agent.client_lifecycle import ClientLifecycleMixin
    from agent.credential_pool import load_pool
    from agent.primary_runtime_snapshot import _snapshot_primary_runtime
    from hermes_cli.runtime_provider import frozen_runtime_config, resolve_runtime_provider

    token_b = _codex_jwt("acct-fc-restore-b")
    token_e = _codex_jwt("acct-fc-restore-e")
    catalogs = {(token_b, CHATGPT): ASTRA_MODELS, (token_e, CHATGPT): ASTRA_MODELS}
    auth_path, _ = _setup_pool_home(
        tmp_path,
        monkeypatch,
        [_pool_entry("b", token_b, priority=0), _pool_entry("e", token_e, priority=1)],
        catalogs,
    )
    pinned_cfg = {
        "model": {
            "provider": "openai-codex",
            "default": "gpt-6.4-astra-900k",
            "base_url": CHATGPT,
            "credential_id": "b",
        }
    }
    with frozen_runtime_config(pinned_cfg):
        rt = resolve_runtime_provider(requested="openai-codex", target_model="gpt-6.4-astra-900k")

    def _make_fallback_agent(*, fail_rotation_rebuild: bool = False):
        cc = SimpleNamespace(
            model="gpt-6.4-astra-900k", base_url=rt["base_url"], api_key=rt["api_key"],
            provider=rt["provider"], context_length=900_000, threshold_tokens=700_000,
        )
        cc.update_model = lambda **kw: [setattr(cc, k, v) for k, v in kw.items()]
        fallback_pool = SimpleNamespace(provider="openrouter")
        lock = threading.RLock()
        rebuild_calls = []

        def _create_client(kwargs, *, reason, shared=True):
            rebuild_calls.append((reason, kwargs.get("api_key")))
            if fail_rotation_rebuild and reason == "credential_rotation":
                raise RuntimeError("simulated credential rotation client rebuild failure")
            return SimpleNamespace(kwargs=dict(kwargs), reason=reason)

        agent = SimpleNamespace(
            provider=rt["provider"],
            requested_provider=rt["requested_provider"],
            model="gpt-6.4-astra-900k",
            api_mode=rt["api_mode"],
            api_key=rt["api_key"],
            base_url=rt["base_url"],
            request_overrides={},
            _client_kwargs={"api_key": rt["api_key"], "base_url": rt["base_url"]},
            client=SimpleNamespace(kwargs={"api_key": rt["api_key"], "base_url": rt["base_url"]}, reason="init"),
            _use_prompt_caching=False,
            _use_native_cache_layout=False,
            _reasoning_echo_flag=False,
            context_compressor=cc,
            _credential_pool=rt["credential_pool"],
            _credential_pool_entry_id=None,
            _credential_pool_revert_id=None,
            rebuild_calls=rebuild_calls,
        )
        agent._openai_client_lock = lambda: lock
        agent._client_log_context = lambda: "test-codex-restore"
        agent._retire_shared_openai_client = lambda *_a, **_kw: None
        agent._reapply_route_client_config = lambda *, route_changed: None
        agent._create_openai_client = _create_client
        agent._replace_primary_openai_client = types.MethodType(ClientLifecycleMixin._replace_primary_openai_client, agent)
        agent._swap_credential = types.MethodType(ClientLifecycleMixin._swap_credential, agent)
        sync_credential_pool_entry_id(agent)
        _snapshot_primary_runtime(agent)
        agent._fallback_activated = True
        agent._fallback_index = 1
        agent._rate_limit_backoff_count = 2
        agent._rate_limited_until = 0
        agent.provider = "openrouter"
        agent.requested_provider = "openrouter"
        agent.model = "openrouter/fallback-model"
        agent.base_url = "https://openrouter.ai/api/v1"
        agent.api_key = "or-fallback-key"
        agent._client_kwargs = {"api_key": "or-fallback-key", "base_url": "https://openrouter.ai/api/v1"}
        agent.client = SimpleNamespace(kwargs=dict(agent._client_kwargs), reason="fallback")
        agent._credential_pool = fallback_pool
        agent._credential_pool_entry_id = "fb-1"
        return agent, fallback_pool

    def _assert_still_on_fallback(agent, fallback_pool):
        assert agent._fallback_activated is True
        assert agent._fallback_index == 1
        assert agent._rate_limit_backoff_count == 2
        assert agent.provider == "openrouter"
        assert agent.model == "openrouter/fallback-model"
        assert agent.api_key == "or-fallback-key"
        assert agent.base_url == "https://openrouter.ai/api/v1"
        assert agent.client.kwargs["api_key"] == "or-fallback-key"
        assert agent._credential_pool is fallback_pool
        assert agent._credential_pool_entry_id == "fb-1"

    # 1. Missing primary pool fails closed.
    agent_missing, fb_missing = _make_fallback_agent()
    with monkeypatch.context() as mp:
        mp.setattr("agent.custom_entry_pool.load_runtime_pool", lambda *_a, **_kw: None)
        assert restore_primary_runtime(agent_missing) is False
    _assert_still_on_fallback(agent_missing, fb_missing)

    # 2. Exception raised during restore gate fails closed.
    agent_err, fb_err = _make_fallback_agent()
    def _raise_pool(*_a, **_kw):
        raise RuntimeError("pool store unreadable")
    with monkeypatch.context() as mp:
        mp.setattr("agent.custom_entry_pool.load_runtime_pool", _raise_pool)
        assert restore_primary_runtime(agent_err) is False
    _assert_still_on_fallback(agent_err, fb_err)

    # 3. Real _swap_credential() + _replace_primary_openai_client() failure during credential_rotation
    # rolls back identity, client, pool, and fallback counters cleanly (never keeping Account B's client).
    auth_data = json.loads(auth_path.read_text(encoding="utf-8"))
    auth_data["credential_pool"]["openai-codex"][0].update({
        "model_cooldowns": {"gpt-6.4-astra": time.time() + 3600},
        "model_cooldown_kinds": {"gpt-6.4-astra": "entitlement"},
    })
    auth_path.write_text(json.dumps(auth_data), encoding="utf-8")
    agent_rebuild_fail, fb_rebuild = _make_fallback_agent(fail_rotation_rebuild=True)
    assert restore_primary_runtime(agent_rebuild_fail) is False
    assert ("credential_rotation", token_e) in agent_rebuild_fail.rebuild_calls
    _assert_still_on_fallback(agent_rebuild_fail, fb_rebuild)

    # 4. Inability to capture a pre-swap rollback snapshot refuses restore before touching pool/client.
    agent_no_snap, fb_no_snap = _make_fallback_agent()
    orig_client = agent_no_snap.client
    fresh_pool = load_pool("openai-codex")
    assert fresh_pool is not None
    counts_before = {entry.id: entry.request_count for entry in fresh_pool.entries()}
    with monkeypatch.context() as mp:
        mp.setattr("agent.route_binding._capture_pre_swap_route", lambda _a: None)
        mp.setattr("agent.custom_entry_pool.load_runtime_pool", lambda *_a, **_kw: fresh_pool)
        assert restore_primary_runtime(agent_no_snap) is False
    assert agent_no_snap.client is orig_client
    _assert_still_on_fallback(agent_no_snap, fb_no_snap)
    assert {entry.id: entry.request_count for entry in fresh_pool.entries()} == counts_before


def test_partial_catalog_failure_between_validation_and_reconciliation_preserves_or_declines(
    tmp_path, monkeypatch,
):
    """When B proves Astra-900k during validation but returns HTTP 503 during reconciliation while
    A answers 200 Luna-only, switching from B must preserve durable credential_id='b' across
    least_used and reordered priorities, and switching from incompatible A must decline instead of
    producing unrestricted pool selection."""
    from hermes_cli.model_switch import apply_model_selection
    from hermes_cli.runtime_provider import frozen_runtime_config, resolve_runtime_provider

    import hermes_cli.codex_models as codex_models_mod

    token_a = _codex_jwt("acct-partial-503-luna")
    token_b = _codex_jwt("acct-partial-503-astra")
    auth_path, _seen = _setup_pool_home(
        tmp_path / "case1",
        monkeypatch,
        [
            {**_pool_entry("a", token_a, priority=0), "request_count": 0},
            {**_pool_entry("b", token_b, priority=1), "request_count": 10},
        ],
        {(token_a, CHATGPT): LUNA_MODELS, (token_b, CHATGPT): ASTRA_MODELS},
    )
    orig_httpx = sys.modules["httpx"]
    orig_reconcile = codex_models_mod.reconcile_codex_switch_credential
    reconcile_phase = {"active": False, "b_503s": 0}

    def _reconcile_with_phase(*args, **kwargs):
        reconcile_phase["active"] = True
        try:
            return orig_reconcile(*args, **kwargs)
        finally:
            reconcile_phase["active"] = False

    def _flaky_b_get(url, headers=None, timeout=10):
        token = (headers or {}).get("Authorization", "").removeprefix("Bearer ").strip()
        if token == token_b and reconcile_phase["active"]:
            reconcile_phase["b_503s"] += 1
            return SimpleNamespace(status_code=503, json=dict)
        return orig_httpx.get(url, headers=headers, timeout=timeout)

    monkeypatch.setattr(codex_models_mod, "reconcile_codex_switch_credential", _reconcile_with_phase)
    monkeypatch.setitem(sys.modules, "httpx", SimpleNamespace(get=_flaky_b_get))

    # 1. Switching while currently on B: preserves durable credential_id='b' (never clears it).
    res_from_b = switch_model(
        "gpt-6.4-astra-900k",
        current_provider="openai-codex",
        current_model="gpt-6.4-astra",
        current_base_url=CHATGPT,
        current_api_key=token_b,
    )
    assert reconcile_phase["b_503s"] >= 1
    assert res_from_b.success is True
    assert res_from_b.credential_id == "b"
    persisted_model = apply_model_selection(
        {"provider": "openai-codex", "default": "gpt-6.4-astra", "base_url": CHATGPT, "credential_id": "b"},
        res_from_b,
    )
    assert persisted_model["credential_id"] == "b"

    # Reload under least_used (A has request_count=0 < B's 10) still resolves Account B.
    monkeypatch.setitem(sys.modules, "httpx", orig_httpx)
    least_used_cfg = {
        "credential_pool_strategies": {"openai-codex": "least_used"},
        "model": persisted_model,
    }
    with frozen_runtime_config(least_used_cfg):
        rt_lu = resolve_runtime_provider(requested="openai-codex", target_model="gpt-6.4-astra-900k")
    assert rt_lu["api_key"] == token_b

    # Reordering A ahead of B under fill_first also resolves Account B via the durable pin.
    auth_data = json.loads(auth_path.read_text(encoding="utf-8"))
    auth_data["credential_pool"]["openai-codex"] = [
        _pool_entry("a", token_a, priority=0),
        _pool_entry("b", token_b, priority=1),
    ]
    auth_path.write_text(json.dumps(auth_data), encoding="utf-8")
    with frozen_runtime_config({"credential_pool_strategies": {"openai-codex": "fill_first"}, "model": persisted_model}):
        rt_reordered = resolve_runtime_provider(requested="openai-codex", target_model="gpt-6.4-astra-900k")
    assert rt_reordered["api_key"] == token_b

    # 2. Switching from incompatible Account A when B validates 200 then 503s during reconciliation:
    # declines with an account-specific error instead of returning an unpinned switch.
    token_a2 = _codex_jwt("acct-partial-503-luna-2")
    token_b2 = _codex_jwt("acct-partial-503-astra-2")
    _setup_pool_home(
        tmp_path / "case2",
        monkeypatch,
        [
            {**_pool_entry("a", token_a2, priority=0), "request_count": 0},
            {**_pool_entry("b", token_b2, priority=1), "request_count": 10},
        ],
        {(token_a2, CHATGPT): LUNA_MODELS, (token_b2, CHATGPT): ASTRA_MODELS},
    )
    orig_httpx2 = sys.modules["httpx"]
    reconcile_phase2 = {"active": False, "b_503s": 0}

    def _reconcile_with_phase2(*args, **kwargs):
        reconcile_phase2["active"] = True
        try:
            return orig_reconcile(*args, **kwargs)
        finally:
            reconcile_phase2["active"] = False

    def _flaky_b2_get(url, headers=None, timeout=10):
        token = (headers or {}).get("Authorization", "").removeprefix("Bearer ").strip()
        if token == token_b2 and reconcile_phase2["active"]:
            reconcile_phase2["b_503s"] += 1
            return SimpleNamespace(status_code=503, json=dict)
        return orig_httpx2.get(url, headers=headers, timeout=timeout)

    monkeypatch.setattr(codex_models_mod, "reconcile_codex_switch_credential", _reconcile_with_phase2)
    monkeypatch.setitem(sys.modules, "httpx", SimpleNamespace(get=_flaky_b2_get))
    res_from_a = switch_model(
        "gpt-6.4-astra-900k",
        current_provider="openai-codex",
        current_model="gpt-6-luna",
        current_base_url=CHATGPT,
        current_api_key=token_a2,
    )
    assert reconcile_phase2["b_503s"] >= 1
    assert res_from_a.success is False
    assert "no eligible account catalog confirmed support" in res_from_a.error_message


def test_cli_in_place_codex_switch_propagates_constraint_and_blocks_incompatible_rotation(
    tmp_path, monkeypatch,
):
    """In-place CLI model switch onto a sibling-pinned Codex model must install the model
    constraint on the live pool and _primary_runtime snapshot so subsequent 429 recovery refuses
    incompatible siblings."""
    import types

    from agent.agent_runtime_helpers import recover_with_credential_pool, sync_credential_pool_entry_id
    from agent.client_lifecycle import ClientLifecycleMixin
    from agent.credential_pool import load_pool
    from agent.error_classifier import FailoverReason
    from hermes_cli.cli_model_switch_mixin import CLIModelSwitchMixin

    token_a = _codex_jwt("acct-cli-switch-luna")
    token_b = _codex_jwt("acct-cli-switch-astra")
    _setup_pool_home(
        tmp_path,
        monkeypatch,
        [_pool_entry("a", token_a, priority=0), _pool_entry("b", token_b, priority=1)],
        {(token_a, CHATGPT): LUNA_MODELS, (token_b, CHATGPT): ASTRA_MODELS},
    )
    res = switch_model(
        "gpt-6.4-astra-900k",
        current_provider="openai-codex",
        current_model="gpt-6-luna",
        current_base_url=CHATGPT,
        current_api_key=token_a,
    )
    assert res.success is True and res.credential_id == "b" and res.api_key == token_b

    pool = load_pool("openai-codex")
    assert pool is not None
    agent = SimpleNamespace(
        provider="openai-codex",
        requested_provider="openai-codex",
        model="gpt-6-luna",
        api_mode="codex_responses",
        api_key=token_a,
        base_url=CHATGPT,
        _client_kwargs={"api_key": token_a, "base_url": CHATGPT},
        _credential_pool=pool,
        _credential_pool_entry_id="a",
        _credential_pool_revert_id=None,
        _primary_runtime={},
    )
    agent._reapply_route_client_config = lambda *, route_changed: None
    agent._replace_primary_openai_client = lambda *, reason: True
    agent._swap_credential = types.MethodType(ClientLifecycleMixin._swap_credential, agent)

    def _fake_agent_switch_model(**fields):
        agent.model = fields["new_model"]
        agent.provider = fields["new_provider"]
        agent.api_key = fields["api_key"]
        agent.base_url = fields["base_url"]
        agent.api_mode = fields["api_mode"]
        pool.set_codex_model_constraint(None)
        sync_credential_pool_entry_id(agent)
        agent._primary_runtime = {
            "model": agent.model,
            "provider": agent.provider,
            "base_url": agent.base_url,
            "api_key": agent.api_key,
        }
        return True

    agent.switch_model = _fake_agent_switch_model
    cli_stub = SimpleNamespace(
        agent=agent,
        model="gpt-6-luna",
        provider="openai-codex",
        requested_provider="openai-codex",
        api_key=token_a,
        base_url=CHATGPT,
        api_mode="codex_responses",
        _explicit_api_key="",
        _explicit_base_url="",
        _model_is_default=True,
        _confirmed_switch_warning=None,
        reasoning_effort=None,
    )
    monkeypatch.setattr("hermes_cli.cli_model_switch_mixin._resolve_cli_reasoning", lambda _cli: None)
    monkeypatch.setattr("cli._cprint", lambda *_a, **_kw: None)
    cli_stub._stage_and_swap_model = types.MethodType(CLIModelSwitchMixin._stage_and_swap_model, cli_stub)
    committed = cli_stub._stage_and_swap_model(res, "gpt-6-luna")
    assert committed is True
    assert pool._codex_model_constraint == ("gpt-6.4-astra-900k", CHATGPT)
    assert agent._primary_runtime["codex_model_constraint"] == ("gpt-6.4-astra-900k", CHATGPT)
    assert agent._primary_runtime["codex_pinned_credential_id"] == "b"
    assert agent._credential_pool_entry_id == "b"

    a_count_before = next(e for e in pool.entries() if e.id == "a").request_count
    recovered, _ = recover_with_credential_pool(
        agent,
        status_code=429,
        has_retried_429=True,
        classified_reason=FailoverReason.rate_limit,
        error_context={"retry_after": 600},
    )
    assert recovered is False
    assert agent.api_key == token_b
    assert next(e for e in pool.entries() if e.id == "a").request_count == a_count_before


def test_failed_constrained_codex_restore_preserves_same_provider_fallback_pool_rotation(
    tmp_path, monkeypatch,
):
    """Failed constrained Astra restoration must not contaminate an active same-provider Codex
    fallback's shared pool constraint (both when blocked at the gate and when client rebuild rolls
    back), leaving subsequent Luna 429 rotation to Luna-only siblings functional."""
    import threading
    import types

    from agent.agent_runtime_helpers import (
        recover_with_credential_pool,
        restore_primary_runtime,
        sync_credential_pool_entry_id,
    )
    from agent.client_lifecycle import ClientLifecycleMixin
    from agent.error_classifier import FailoverReason
    from agent.primary_runtime_snapshot import _snapshot_primary_runtime
    from hermes_cli.runtime_provider import frozen_runtime_config, resolve_runtime_provider

    token_a = _codex_jwt("acct-same-prov-fb-luna-a")
    token_b = _codex_jwt("acct-same-prov-fb-astra-b")
    token_c = _codex_jwt("acct-same-prov-fb-luna-c")
    token_e = _codex_jwt("acct-same-prov-fb-astra-e")

    def _make_same_provider_fallback_agent(
        case_dir,
        entries,
        catalogs,
        *,
        fail_first_rotation_rebuild: bool = False,
    ):
        _setup_pool_home(case_dir, monkeypatch, entries, catalogs)
        cfg = {"model": {"provider": "openai-codex", "default": "gpt-6.4-astra-900k", "base_url": CHATGPT, "credential_id": "b"}}
        with frozen_runtime_config(cfg):
            rt = resolve_runtime_provider(requested="openai-codex", target_model="gpt-6.4-astra-900k")
        assert rt["api_key"] == token_b
        pool = rt["credential_pool"]
        assert pool is not None
        assert pool._codex_model_constraint == ("gpt-6.4-astra-900k", CHATGPT)

        cc = SimpleNamespace(
            model="gpt-6.4-astra-900k",
            base_url=CHATGPT,
            api_key=token_b,
            provider="openai-codex",
            api_mode="codex_responses",
            context_length=900_000,
            threshold_tokens=450_000,
            update_model=lambda **_kw: None,
        )
        lock = threading.RLock()
        fail_next = [fail_first_rotation_rebuild]
        rebuild_calls: list[tuple[object, object]] = []

        def _create_client(kwargs, *, reason, shared=True):
            rebuild_calls.append((reason, kwargs.get("api_key")))
            if fail_next[0] and reason == "credential_rotation":
                fail_next[0] = False
                raise RuntimeError("simulated constrained restore client rebuild failure")
            return SimpleNamespace(kwargs=dict(kwargs), reason=reason)

        agent = SimpleNamespace(
            provider="openai-codex",
            requested_provider="openai-codex",
            model="gpt-6.4-astra-900k",
            api_mode="codex_responses",
            api_key=token_b,
            base_url=CHATGPT,
            request_overrides={},
            _client_kwargs={"api_key": token_b, "base_url": CHATGPT},
            client=SimpleNamespace(kwargs={"api_key": token_b, "base_url": CHATGPT}, reason="init"),
            _use_prompt_caching=False,
            _use_native_cache_layout=False,
            _reasoning_echo_flag=False,
            context_compressor=cc,
            _credential_pool=pool,
            _credential_pool_entry_id=None,
            _credential_pool_revert_id=None,
        )
        agent._openai_client_lock = lambda: lock
        agent._client_log_context = lambda: "test-same-provider-fb"
        agent._retire_shared_openai_client = lambda *_a, **_kw: None
        agent._reapply_route_client_config = lambda *, route_changed: None
        agent._create_openai_client = _create_client
        agent._replace_primary_openai_client = types.MethodType(ClientLifecycleMixin._replace_primary_openai_client, agent)
        agent._swap_credential = types.MethodType(ClientLifecycleMixin._swap_credential, agent)
        sync_credential_pool_entry_id(agent)
        _snapshot_primary_runtime(agent)

        # Bench B on Astra so B cannot serve the constrained primary during restore.
        pool.mark_exhausted_and_rotate(
            credential_id="b",
            status_code=400,
            model="gpt-6.4-astra",
            failure_reason="model_entitlement",
        )

        # Switch agent onto same-provider Codex Luna fallback on the shared pool (Account A active).
        pool.set_codex_model_constraint(None)
        selected_a = pool.select(model="gpt-6-luna", endpoint_url=CHATGPT, credential_id="a")
        assert selected_a is not None and selected_a.id == "a"
        agent._fallback_activated = True
        agent._fallback_index = 1
        agent._rate_limit_backoff_count = 1
        agent._rate_limited_until = 0
        agent.provider = "openai-codex"
        agent.requested_provider = "openai-codex"
        agent.model = "gpt-6-luna"
        agent.base_url = CHATGPT
        agent.api_key = token_a
        agent._client_kwargs = {"api_key": token_a, "base_url": CHATGPT}
        agent.client = SimpleNamespace(kwargs=dict(agent._client_kwargs), reason="fallback")
        agent._credential_pool = pool
        agent._credential_pool_entry_id = "a"
        return agent, pool, rebuild_calls

    # 1. Gate-blocked restore: B is benched on Astra, A and C only support Luna.
    # restore_primary_runtime() must stay on Luna without installing Astra constraint on shared pool.
    agent1, pool1, _rebuilds1 = _make_same_provider_fallback_agent(
        tmp_path / "gate_blocked",
        [
            _pool_entry("a", token_a, priority=0),
            _pool_entry("c", token_c, priority=1),
            _pool_entry("b", token_b, priority=2),
        ],
        {
            (token_a, CHATGPT): LUNA_MODELS,
            (token_b, CHATGPT): ASTRA_MODELS,
            (token_c, CHATGPT): LUNA_MODELS,
        },
    )
    assert restore_primary_runtime(agent1) is False
    assert agent1._fallback_activated is True
    assert agent1.model == "gpt-6-luna"
    assert agent1.api_key == token_a
    assert agent1._credential_pool is pool1
    assert agent1._credential_pool_entry_id == "a"
    assert pool1._codex_model_constraint is None
    assert pool1._current_id == "a"

    # Subsequent 429 on Luna fallback must still rotate from A to Luna-only sibling C.
    recovered1, _ = recover_with_credential_pool(
        agent1,
        status_code=429,
        has_retried_429=True,
        classified_reason=FailoverReason.rate_limit,
        error_context={"retry_after": 600},
    )
    assert recovered1 is True
    assert agent1.api_key == token_c
    assert agent1._credential_pool_entry_id == "c"

    # 2. Post-gate rollback: E supports Astra so gate passes, then client rebuild fails during
    # _swap_credential(); rollback must clear the Astra constraint and restore _current_id='a'
    # so Luna 429 recovery still rotates to Luna-only sibling C.
    agent2, pool2, rebuilds2 = _make_same_provider_fallback_agent(
        tmp_path / "post_gate_rollback",
        [
            _pool_entry("a", token_a, priority=0),
            _pool_entry("c", token_c, priority=1),
            _pool_entry("b", token_b, priority=2),
            _pool_entry("e", token_e, priority=3),
        ],
        {
            (token_a, CHATGPT): LUNA_MODELS,
            (token_b, CHATGPT): ASTRA_MODELS,
            (token_c, CHATGPT): LUNA_MODELS,
            (token_e, CHATGPT): ASTRA_MODELS,
        },
        fail_first_rotation_rebuild=True,
    )
    assert restore_primary_runtime(agent2) is False
    assert ("credential_rotation", token_e) in rebuilds2
    assert agent2._fallback_activated is True
    assert agent2.model == "gpt-6-luna"
    assert agent2.api_key == token_a
    assert agent2._credential_pool is pool2
    assert agent2._credential_pool_entry_id == "a"
    assert pool2._codex_model_constraint is None
    assert pool2._current_id == "a"

    recovered2, _ = recover_with_credential_pool(
        agent2,
        status_code=429,
        has_retried_429=True,
        classified_reason=FailoverReason.rate_limit,
        error_context={"retry_after": 600},
    )
    assert recovered2 is True
    assert agent2.api_key == token_c
    assert agent2._credential_pool_entry_id == "c"


def test_constrained_codex_restore_rollback_preserves_live_fallback_under_persistent_builder_failure(
    tmp_path, monkeypatch,
):
    """Constrained Codex primary restore rollback must preserve the original live fallback client,
    runtime fields, and credential-pool binding without attempting client reconstruction, even when
    client construction fails persistently across both adoption and any rollback attempt."""
    import threading
    import types

    from agent.agent_runtime_helpers import (
        recover_with_credential_pool,
        restore_primary_runtime,
        sync_credential_pool_entry_id,
    )
    from agent.client_lifecycle import ClientLifecycleMixin
    from agent.error_classifier import FailoverReason
    from agent.primary_runtime_snapshot import _snapshot_primary_runtime
    from hermes_cli.runtime_provider import frozen_runtime_config, resolve_runtime_provider

    token_a = _codex_jwt("acct-persist-fb-luna-a")
    token_b = _codex_jwt("acct-persist-fb-astra-b")
    token_c = _codex_jwt("acct-persist-fb-luna-c")
    token_e = _codex_jwt("acct-persist-fb-astra-e")

    def _setup_case(
        case_dir,
        *,
        same_provider_fallback: bool,
        fail_mode: str,
    ):
        entries = [
            _pool_entry("a", token_a, priority=0),
            _pool_entry("c", token_c, priority=1),
            _pool_entry("b", token_b, priority=2),
            _pool_entry("e", token_e, priority=3),
        ]
        catalogs = {
            (token_a, CHATGPT): LUNA_MODELS,
            (token_b, CHATGPT): ASTRA_MODELS,
            (token_c, CHATGPT): LUNA_MODELS,
            (token_e, CHATGPT): ASTRA_MODELS,
        }
        _setup_pool_home(case_dir, monkeypatch, entries, catalogs)
        cfg = {"model": {"provider": "openai-codex", "default": "gpt-6.4-astra-900k", "base_url": CHATGPT, "credential_id": "b"}}
        with frozen_runtime_config(cfg):
            rt = resolve_runtime_provider(requested="openai-codex", target_model="gpt-6.4-astra-900k")
        pool = rt["credential_pool"]
        assert pool is not None

        cc = SimpleNamespace(
            model="gpt-6.4-astra-900k",
            base_url=CHATGPT,
            api_key=token_b,
            provider="openai-codex",
            api_mode="codex_responses",
            context_length=900_000,
            threshold_tokens=450_000,
        )
        cc.update_model = lambda **kw: [setattr(cc, k, v) for k, v in kw.items()]
        lock = threading.RLock()
        rebuild_calls: list[tuple[object, object]] = []
        retired_clients: list[tuple[object, object]] = []
        created_clients: list[object] = []
        outage_active = [True]

        def _create_client(kwargs, *, reason, shared=True):
            rebuild_calls.append((reason, kwargs.get("api_key")))
            if outage_active[0]:
                if fail_mode == "always":
                    raise RuntimeError("persistent client construction outage")
                if fail_mode == "after_first" and len(rebuild_calls) >= 2:
                    raise RuntimeError("persistent client construction outage after first build")
            cli = SimpleNamespace(kwargs=dict(kwargs), reason=reason)
            created_clients.append(cli)
            return cli

        agent = SimpleNamespace(
            provider="openai-codex",
            requested_provider="openai-codex",
            model="gpt-6.4-astra-900k",
            api_mode="codex_responses",
            api_key=token_b,
            base_url=CHATGPT,
            request_overrides={},
            _client_kwargs={"api_key": token_b, "base_url": CHATGPT},
            client=SimpleNamespace(kwargs={"api_key": token_b, "base_url": CHATGPT}, reason="init"),
            _use_prompt_caching=False,
            _use_native_cache_layout=False,
            _reasoning_echo_flag=False,
            context_compressor=cc,
            _credential_pool=pool,
            _credential_pool_entry_id=None,
            _credential_pool_revert_id=None,
        )
        agent._openai_client_lock = lambda: lock
        agent._client_log_context = lambda: "test-persistent-rollback"
        agent._retire_shared_openai_client = lambda client, *, reason="": retired_clients.append((client, reason))
        agent._reapply_route_client_config = lambda *, route_changed: None
        agent._create_openai_client = _create_client
        agent._replace_primary_openai_client = types.MethodType(ClientLifecycleMixin._replace_primary_openai_client, agent)
        agent._swap_credential = types.MethodType(ClientLifecycleMixin._swap_credential, agent)
        sync_credential_pool_entry_id(agent)
        _snapshot_primary_runtime(agent)

        # Bench B on Astra so restore selects compatible sibling E.
        pool.mark_exhausted_and_rotate(
            credential_id="b",
            status_code=400,
            model="gpt-6.4-astra",
            failure_reason="model_entitlement",
        )
        if same_provider_fallback:
            pool.set_codex_model_constraint(None)
            selected_a = pool.select(model="gpt-6-luna", endpoint_url=CHATGPT, credential_id="a")
            assert selected_a is not None and selected_a.id == "a"
            fb_pool = pool
            fb_entry_id = "a"
            fb_provider = "openai-codex"
            fb_model = "gpt-6-luna"
            fb_base = CHATGPT
            fb_key = token_a
        else:
            fb_pool = SimpleNamespace(provider="openrouter")
            fb_entry_id = "fb-1"
            fb_provider = "openrouter"
            fb_model = "openrouter/fallback-model"
            fb_base = "https://openrouter.ai/api/v1"
            fb_key = "or-fallback-key"

        fb_client = SimpleNamespace(kwargs={"api_key": fb_key, "base_url": fb_base}, reason="live-fallback")
        agent._fallback_activated = True
        agent._fallback_index = 1
        agent._rate_limit_backoff_count = 2
        agent._rate_limited_until = 0
        agent.provider = fb_provider
        agent.requested_provider = fb_provider
        agent.model = fb_model
        agent.base_url = fb_base
        agent.api_key = fb_key
        agent._client_kwargs = {"api_key": fb_key, "base_url": fb_base}
        agent.client = fb_client
        agent._credential_pool = fb_pool
        agent._credential_pool_entry_id = fb_entry_id
        cc.update_model(model=fb_model, base_url=fb_base, api_key=fb_key, provider=fb_provider)
        return agent, pool, fb_pool, fb_client, rebuild_calls, retired_clients, created_clients, outage_active

    # 1. Cross-provider fallback: restore_primary builds an attempted primary client, then persistent
    # client construction outage fails credential_rotation (and would fail any rollback rebuild).
    agent_x, _pool_x, fb_pool_x, fb_client_x, rebuilds_x, retired_x, created_x, _outage_x = _setup_case(
        tmp_path / "cross_provider_persistent",
        same_provider_fallback=False,
        fail_mode="after_first",
    )
    assert restore_primary_runtime(agent_x) is False
    assert rebuilds_x == [("restore_primary", token_b), ("credential_rotation", token_e)]
    assert agent_x.client is fb_client_x
    assert len(created_x) == 1
    assert retired_x == [(created_x[0], "rollback_constrained_restore")]
    assert agent_x._fallback_activated is True
    assert agent_x._fallback_index == 1
    assert agent_x._rate_limit_backoff_count == 2
    assert agent_x.provider == "openrouter"
    assert agent_x.model == "openrouter/fallback-model"
    assert agent_x.api_key == "or-fallback-key"
    assert agent_x.base_url == "https://openrouter.ai/api/v1"
    assert agent_x._credential_pool is fb_pool_x
    assert agent_x._credential_pool_entry_id == "fb-1"
    assert agent_x.context_compressor.model == "openrouter/fallback-model"
    assert agent_x.context_compressor.api_key == "or-fallback-key"

    # 2. Same-provider Codex fallback: persistent outage after restore_primary preserves the live
    # fallback client, retires only the abandoned primary client, restores shared pool state, and
    # once the outage clears allows Luna 429 recovery from A to Luna-only sibling C.
    agent_s, pool_s, _fb_pool_s, fb_client_s, rebuilds_s, retired_s, created_s, outage_s = _setup_case(
        tmp_path / "same_provider_persistent_after_first",
        same_provider_fallback=True,
        fail_mode="after_first",
    )
    assert restore_primary_runtime(agent_s) is False
    assert rebuilds_s == [("restore_primary", token_b), ("credential_rotation", token_e)]
    assert agent_s.client is fb_client_s
    assert len(created_s) == 1
    assert retired_s == [(created_s[0], "rollback_constrained_restore")]
    assert agent_s._fallback_activated is True
    assert agent_s.model == "gpt-6-luna"
    assert agent_s.api_key == token_a
    assert agent_s._credential_pool is pool_s
    assert agent_s._credential_pool_entry_id == "a"
    assert pool_s._codex_model_constraint is None
    assert pool_s._current_id == "a"
    outage_s[0] = False
    recovered_s, _ = recover_with_credential_pool(
        agent_s,
        status_code=429,
        has_retried_429=True,
        classified_reason=FailoverReason.rate_limit,
        error_context={"retry_after": 600},
    )
    assert recovered_s is True
    assert agent_s.api_key == token_c
    assert agent_s._credential_pool_entry_id == "c"

    # 3. Same-provider Codex fallback: persistent outage from the very first restore_primary build
    # keeps the untouched live fallback client (no retirement, no rollback rebuild) and pool state.
    agent_0, pool_0, _fb_pool_0, fb_client_0, rebuilds_0, retired_0, created_0, _outage_0 = _setup_case(
        tmp_path / "same_provider_persistent_always",
        same_provider_fallback=True,
        fail_mode="always",
    )
    assert restore_primary_runtime(agent_0) is False
    assert rebuilds_0 == [("restore_primary", token_b)]
    assert created_0 == []
    assert retired_0 == []
    assert agent_0.client is fb_client_0
    assert agent_0._fallback_activated is True
    assert agent_0.model == "gpt-6-luna"
    assert agent_0.api_key == token_a
    assert agent_0._credential_pool is pool_0
    assert agent_0._credential_pool_entry_id == "a"
    assert pool_0._codex_model_constraint is None
    assert pool_0._current_id == "a"


def test_forward_compat_synthetic_models_do_not_satisfy_strict_codex_compatibility(
    tmp_path, monkeypatch,
):
    """Synthetic forward-compat picker entries (gpt-6-luna from gpt-5.6-luna, gpt-6-sol from
    gpt-5.6-sol) must not count as live-proven account compatibility during switch reconciliation,
    durable pin persistence, direct credential swap, or constrained 429 pool recovery."""
    import types

    from agent.agent_runtime_helpers import recover_with_credential_pool, sync_credential_pool_entry_id
    from agent.client_lifecycle import ClientLifecycleMixin
    from agent.error_classifier import FailoverReason
    from hermes_cli.codex_models import (
        codex_credential_supports_model,
        get_codex_model_ids,
        get_codex_pool_model_ids,
        reconcile_codex_switch_credential,
    )
    from hermes_cli.model_switch import apply_model_selection, switch_model
    from hermes_cli.models import provider_model_ids
    from hermes_cli.models_validate import validate_requested_model
    from hermes_cli.runtime_provider import frozen_runtime_config, resolve_runtime_provider

    token_a = _codex_jwt("acct-fwd-compat-a")
    token_b = _codex_jwt("acct-fwd-compat-b")
    token_c = _codex_jwt("acct-fwd-compat-c")

    legacy_only_catalog = [
        {"slug": "gpt-5.6-luna", "priority": 0, "visibility": "list", "context_window": 272_000, "max_context_window": 272_000},
        {"slug": "gpt-5.6-sol", "priority": 1, "visibility": "list", "context_window": 272_000, "max_context_window": 272_000},
    ]
    explicit_gpt6_catalog = [
        {"slug": "gpt-6-luna", "priority": 0, "visibility": "list", "context_window": 272_000, "max_context_window": 272_000},
        {"slug": "gpt-6-sol", "priority": 1, "visibility": "list", "context_window": 272_000, "max_context_window": 272_000},
        {"slug": "gpt-5.6-luna", "priority": 2, "visibility": "list", "context_window": 272_000, "max_context_window": 272_000},
    ]
    entries = [
        _pool_entry("a", token_a, priority=0),
        _pool_entry("b", token_b, priority=1),
        _pool_entry("c", token_c, priority=2),
    ]
    catalogs = {
        (token_a, CHATGPT): legacy_only_catalog,
        (token_b, CHATGPT): explicit_gpt6_catalog,
        (token_c, CHATGPT): explicit_gpt6_catalog,
    }
    _setup_pool_home(tmp_path, monkeypatch, entries, catalogs)

    # Picker discovery on Account A alone still synthesizes forward-compat hints, proving provenance separation.
    picker_a = get_codex_model_ids(access_token=token_a, base_url=CHATGPT)
    assert "gpt-6-luna" in picker_a
    assert "gpt-6-sol" in picker_a
    assert "gpt-6-luna-900k" in picker_a

    # Pooled discovery suppresses Account A's synthetic -900k hints because explicitly advertising
    # Accounts B/C establish gpt-6-luna and gpt-6-sol as 272K-capped with no extended-context support,
    # and validation reports the verified 272K diagnostic rather than accepting the synthetic variant.
    pooled = get_codex_pool_model_ids()
    assert "gpt-6-luna" in pooled
    assert "gpt-6-sol" in pooled
    assert "gpt-6-luna-900k" not in pooled
    assert "gpt-6-sol-900k" not in pooled
    assert {"gpt-6-luna", "gpt-6-sol"} <= pooled.verified_272k_models
    discovered = provider_model_ids("openai-codex", force_refresh=True)
    assert "gpt-6-luna" in discovered
    assert "gpt-6-luna-900k" not in discovered
    assert "gpt-6-sol-900k" not in discovered
    for variant, base in (("gpt-6-luna-900k", "gpt-6-luna"), ("gpt-6-sol-900k", "gpt-6-sol")):
        verdict = validate_requested_model(variant, "openai-codex")
        assert verdict["accepted"] is False
        assert "standard 272K window on Codex" in verdict["message"]
        assert base in verdict["message"]

    # A live sibling that actually extends Sol takes precedence over both the synthetic hint
    # and the narrower sibling. Luna remains capped.
    catalogs[(token_c, CHATGPT)] = [
        {**row, "max_context_window": 872_000} if row["slug"] == "gpt-6-sol" else row
        for row in explicit_gpt6_catalog
    ]
    discovered = provider_model_ids("openai-codex", force_refresh=True)
    assert "gpt-6-sol-900k" in discovered
    assert "gpt-6-luna-900k" not in discovered
    assert validate_requested_model("gpt-6-sol-900k", "openai-codex")["accepted"] is True

    # Strict credential support rejects synthetic-only Account A and accepts explicitly advertised B.
    assert codex_credential_supports_model("gpt-6-luna", token_a, CHATGPT) is False
    assert codex_credential_supports_model("gpt-6-sol", token_a, CHATGPT) is False
    assert codex_credential_supports_model("gpt-6-luna-900k", token_a, CHATGPT) is False
    assert codex_credential_supports_model("gpt-5.6-luna", token_a, CHATGPT) is True
    assert codex_credential_supports_model("gpt-6-luna", token_b, CHATGPT) is True
    assert codex_credential_supports_model("gpt-6-sol", token_b, CHATGPT) is True

    # Switch reconciliation must adopt Account B and persist credential_id='b' (never retain A or clear pin).
    api_key, base_url, cred_id, err = reconcile_codex_switch_credential(
        "gpt-6-luna",
        current_token=token_a,
        current_base_url=CHATGPT,
        recognized=True,
    )
    assert err == ""
    assert api_key == token_b
    assert base_url == CHATGPT
    assert cred_id == "b"

    res = switch_model(
        "gpt-6-luna",
        current_provider="openai-codex",
        current_model="gpt-5.6-luna",
        current_base_url=CHATGPT,
        current_api_key=token_a,
    )
    assert res.success is True
    assert res.api_key == token_b
    assert res.credential_id == "b"
    persisted = apply_model_selection(
        {"provider": "openai-codex", "default": "gpt-5.6-luna", "base_url": CHATGPT},
        res,
    )
    assert persisted["credential_id"] == "b"

    # Constrained runtime recovery from pinned B must skip synthetic-only Account A (zero request_count bump)
    # and rotate only onto explicitly advertising sibling C.
    pinned_cfg = {
        "model": {
            "provider": "openai-codex",
            "default": "gpt-6-luna",
            "base_url": CHATGPT,
            "credential_id": "b",
        }
    }
    with frozen_runtime_config(pinned_cfg):
        rt = resolve_runtime_provider(requested="openai-codex", target_model="gpt-6-luna")
    assert rt["api_key"] == token_b
    pool = rt["credential_pool"]
    assert pool is not None
    assert pool._codex_model_constraint == ("gpt-6-luna", CHATGPT)

    agent = SimpleNamespace(
        provider="openai-codex",
        requested_provider="openai-codex",
        model="gpt-6-luna",
        api_mode=rt["api_mode"],
        api_key=token_b,
        base_url=CHATGPT,
        request_overrides={},
        _client_kwargs={"api_key": token_b, "base_url": CHATGPT},
        _credential_pool=pool,
        _credential_pool_entry_id=None,
        _credential_pool_revert_id=None,
    )
    agent._reapply_route_client_config = lambda *, route_changed: None
    agent._replace_primary_openai_client = lambda *, reason: True
    agent._swap_credential = types.MethodType(ClientLifecycleMixin._swap_credential, agent)
    sync_credential_pool_entry_id(agent)
    assert agent._credential_pool_entry_id == "b"

    entry_a = next(e for e in pool.entries() if e.id == "a")
    a_count_before = entry_a.request_count
    assert agent._swap_credential(entry_a) is False
    assert agent.api_key == token_b
    assert entry_a.request_count == a_count_before

    recovered, _ = recover_with_credential_pool(
        agent,
        status_code=429,
        has_retried_429=True,
        classified_reason=FailoverReason.rate_limit,
        error_context={"retry_after": 600},
    )
    assert recovered is True
    assert agent.api_key == token_c
    assert agent._credential_pool_entry_id == "c"
    assert next(e for e in pool.entries() if e.id == "a").request_count == a_count_before

    # Single-account forward-compat picker switching remains preserved when no sibling disambiguation exists,
    # while strict codex_credential_supports_model() still reports False.
    single_dir = tmp_path / "single_account_fwd_compat"
    single_dir.mkdir()
    _setup_pool_home(single_dir, monkeypatch, [_pool_entry("a", token_a, priority=0)], {(token_a, CHATGPT): legacy_only_catalog})
    single_picker = get_codex_pool_model_ids()
    assert {"gpt-6-luna", "gpt-6-luna-900k", "gpt-6-sol", "gpt-6-sol-900k"} <= set(single_picker)
    assert codex_credential_supports_model("gpt-6-luna", token_a, CHATGPT) is False
    s_key, s_url, s_cred_id, s_err = reconcile_codex_switch_credential(
        "gpt-6-luna",
        current_token=token_a,
        current_base_url=CHATGPT,
        recognized=True,
    )
    assert s_err == ""
    assert s_key == token_a
    assert s_url == CHATGPT
    assert s_cred_id == ""
