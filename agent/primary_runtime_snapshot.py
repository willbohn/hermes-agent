"""The ``_primary_runtime`` snapshot: the route a fallback turn restores on the next turn.

Both builders (agent construction, and a deliberate model switch) record the custom entry that owns
the route's credential, resolved against the config the route runs on. Restoring scopes the
credential pool by that record, never by a live ``config.yaml`` lookup, so an entry edited or
removed mid-session can't hand the session another account's key.
"""

from __future__ import annotations

from typing import Any, Optional

from agent.custom_entry_pool import SNAPSHOT_OWNER_KEY, runtime_entry_owner


def _snapshot_primary_runtime(agent):
    # Per-turn restoration snapshot: after a fallback, the next turn restores these so the
    # preferred model gets a fresh attempt.
    _cc = agent.context_compressor
    agent._primary_runtime = {
        "model": agent.model,
        "provider": agent.provider,
        "requested_provider": agent.requested_provider,
        SNAPSHOT_OWNER_KEY: runtime_entry_owner(agent.provider, agent.requested_provider, agent.base_url),
        "base_url": agent.base_url,
        "api_mode": agent.api_mode,
        "api_key": getattr(agent, "api_key", ""),
        "request_overrides": dict(getattr(agent, "request_overrides", {}) or {}),
        "client_kwargs": dict(agent._client_kwargs),
        "use_prompt_caching": agent._use_prompt_caching,
        "use_native_cache_layout": agent._use_native_cache_layout,
        "reasoning_echo_flag": getattr(agent, "_reasoning_echo_flag", False),
        # Engine state _try_activate_fallback() overwrites (getattr: plugin engines may lack them).
        "compressor_model": getattr(_cc, "model", agent.model),
        "compressor_base_url": getattr(_cc, "base_url", agent.base_url),
        "compressor_api_key": getattr(_cc, "api_key", ""),
        "compressor_provider": getattr(_cc, "provider", agent.provider),
        "compressor_context_length": _cc.context_length,
        "compressor_threshold_tokens": _cc.threshold_tokens,
        "codex_model_constraint": getattr(getattr(agent, "_credential_pool", None), "_codex_model_constraint", None),
        "codex_pinned_credential_id": (
            getattr(agent, "_credential_pool_entry_id", None)
            if getattr(getattr(agent, "_credential_pool", None), "_codex_model_constraint", None)
            else None
        ),
    }
    if agent.api_mode == "anthropic_messages":
        agent._primary_runtime.update({
            "anthropic_api_key": agent._anthropic_api_key,
            "anthropic_base_url": agent._anthropic_base_url,
            "is_anthropic_oauth": agent._is_anthropic_oauth,
        })


def live_pool_entry(agent, rt: dict[str, Any]) -> Any:
    """The pool entry the primary holds now when a rotation replaced ``rt``'s key since the snapshot
    was taken; None when nothing rotated or the bound pool is not the primary's. A custom route's
    pool is matched against the owner the snapshot saved, never the live config, so an entry edited
    or removed after the rotation doesn't resend the rotated-out key."""
    pool, entry_id = getattr(agent, "_credential_pool", None), getattr(agent, "_credential_pool_entry_id", None)
    if pool is None or not entry_id or getattr(agent, "api_key", None) == rt.get("api_key"):
        return None
    from agent.credential_pool import _pool_keys_for_custom_entry, credential_pool_matches_provider
    if owner := rt.get(SNAPSHOT_OWNER_KEY):
        if str(getattr(pool, "provider", "") or "").strip().lower() not in _pool_keys_for_custom_entry(owner["name"], owner):
            return None
    elif not credential_pool_matches_provider(pool, rt.get("provider"), base_url=rt.get("base_url")):
        return None
    return next((e for e in pool.entries() if getattr(e, "id", None) == entry_id), None)


def restore_codex_model_constraint(pool: Any, constraint: Any) -> None:
    """Apply or clear a Codex model constraint on *pool* when supported (#171024)."""
    if pool is not None and hasattr(pool, "set_codex_model_constraint"):
        if constraint:
            pool.set_codex_model_constraint(*constraint)
        else:
            pool.set_codex_model_constraint(None)


def has_codex_restore_constraint(rt: Any, primary_provider: str) -> bool:
    """True when restoring *rt* requires a live-proven compatible Codex pool credential."""
    return primary_provider == "openai-codex" and bool((rt or {}).get("codex_model_constraint"))


def codex_restore_gate_blocks(
    pool: Any,
    rt: dict[str, Any],
    primary_provider: str,
    primary_model: str,
    primary_runtime_base_url: str,
) -> bool:
    """Observational check: True when a constrained Codex primary has no compatible credential ready.

    Never mutates ``pool._codex_model_constraint`` so a shared same-provider fallback pool is unaffected.
    """
    if not has_codex_restore_constraint(rt, primary_provider):
        return False
    codex_constraint = rt.get("codex_model_constraint")
    if not codex_constraint or pool is None or not hasattr(pool, "_codex_entry_supports_constraint"):
        return True
    pinned_id = rt.get("codex_pinned_credential_id")
    endpoint = primary_runtime_base_url or None
    if pinned_id and hasattr(pool, "peek"):
        pinned_cand = pool.peek(model=primary_model or None, endpoint_url=endpoint, credential_id=pinned_id)
        if pinned_cand is not None and pool._codex_entry_supports_constraint(pinned_cand, constraint=codex_constraint):
            return False
    entries_fn = getattr(pool, "entries", None)
    if not callable(entries_fn):
        return True
    from agent.credential_pool_selection import eligible_pool_entries

    candidates = [
        cand
        for cand in eligible_pool_entries(entries_fn(), model=primary_model or None)
        if cand.id != pinned_id
    ]
    return not any(pool._codex_entry_supports_constraint(cand, constraint=codex_constraint) for cand in candidates)


def select_rebound_primary_entry(
    agent: Any,
    pool: Any,
    primary_provider: str,
    primary_model: str,
    *,
    endpoint_url: Optional[str] = None,
) -> Any:
    """Re-select a primary pool entry after fallback restore while preserving any Codex pin constraint (#171024)."""
    if pool is None:
        return None
    primary_rt = getattr(agent, "_primary_runtime", None) or {}
    codex_constraint = primary_rt.get("codex_model_constraint") if primary_provider == "openai-codex" else None
    if codex_constraint:
        pinned_id = primary_rt.get("codex_pinned_credential_id")
        resolved_endpoint = endpoint_url or primary_rt.get("base_url") or getattr(agent, "base_url", None) or None
        entry = None
        if pinned_id and hasattr(pool, "peek"):
            pinned_cand = pool.peek(model=primary_model or None, endpoint_url=resolved_endpoint, credential_id=pinned_id)
            if pinned_cand is not None and (
                not hasattr(pool, "_codex_entry_supports_constraint")
                or pool._codex_entry_supports_constraint(pinned_cand, constraint=codex_constraint)
            ):
                cand = pool.select(
                    model=primary_model or None, endpoint_url=resolved_endpoint, credential_id=pinned_id,
                )
                if cand is not None and (
                    not hasattr(pool, "_codex_entry_supports_constraint")
                    or pool._codex_entry_supports_constraint(cand, constraint=codex_constraint)
                ):
                    entry = cand
        if entry is None and hasattr(pool, "_rotate_to"):
            exclude = frozenset({pinned_id}) if pinned_id else frozenset()
            entry = pool._rotate_to(exclude, model=primary_model or None, constraint=codex_constraint)
        if entry is not None:
            restore_codex_model_constraint(pool, codex_constraint)
        return entry
    if not pool.has_available(model=primary_model or None):
        return None
    return pool.select(model=primary_model or None, endpoint_url=endpoint_url or getattr(agent, "base_url", None) or None)


def _build_primary_runtime_snapshot(agent, api_mode) -> dict[str, Any]:
    """The ``_primary_runtime`` record that persists a switch across turns."""
    cc = getattr(agent, "context_compressor", None) or None
    rt = {
        "model": agent.model,
        "provider": agent.provider,
        "requested_provider": agent.requested_provider,
        SNAPSHOT_OWNER_KEY: runtime_entry_owner(agent.provider, agent.requested_provider, agent.base_url),
        "base_url": agent.base_url,
        "api_mode": agent.api_mode,
        "api_key": getattr(agent, "api_key", ""),
        "client_kwargs": dict(agent._client_kwargs),
        "use_prompt_caching": agent._use_prompt_caching,
        "use_native_cache_layout": agent._use_native_cache_layout,
        "reasoning_config": dict(agent.reasoning_config) if getattr(agent, "reasoning_config", None) else None,
        "reasoning_echo_flag": getattr(agent, "_reasoning_echo_flag", False),
        # Overrides must travel with the switched-to identity or a later recovery/restore resurrects
        # PRE-switch overrides from the stale init snapshot.
        # See #75091.
        "request_overrides": dict(getattr(agent, "request_overrides", {}) or {}),
        "runtime_capabilities": dict(getattr(agent, "runtime_capabilities", {}) or {}),
        "compressor_model": getattr(cc, "model", agent.model),
        "compressor_base_url": getattr(cc, "base_url", agent.base_url),
        "compressor_api_key": getattr(cc, "api_key", ""),
        "compressor_provider": getattr(cc, "provider", agent.provider),
        "compressor_context_length": cc.context_length if cc else 0,
        "compressor_api_mode": getattr(cc, "api_mode", agent.api_mode),
        "compressor_threshold_tokens": cc.threshold_tokens if cc else 0,
        "codex_model_constraint": getattr(getattr(agent, "_credential_pool", None), "_codex_model_constraint", None),
        "codex_pinned_credential_id": (
            getattr(agent, "_credential_pool_entry_id", None)
            if getattr(getattr(agent, "_credential_pool", None), "_codex_model_constraint", None)
            else None
        ),
    }
    if api_mode == "anthropic_messages":
        rt.update({
            "anthropic_api_key": agent._anthropic_api_key,
            "anthropic_base_url": agent._anthropic_base_url,
            "is_anthropic_oauth": agent._is_anthropic_oauth,
        })
    return rt
