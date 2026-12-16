"""Codex model discovery from API, local cache, and config."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import List, Optional

from hermes_cli.route_identity import normalize_route_base_url

logger = logging.getLogger(__name__)


_CODEX_STANDARD_272K_WINDOW = 272_000


class LiveCodexModels(list[str]):
    """Marker list returned when at least one live Codex /models probe answered."""

    benched_models: frozenset[str] = frozenset()
    verified_272k_models: frozenset[str] = frozenset()
    advertised_models: Optional[frozenset[str]] = None


def _verified_272k_slugs(windows: dict[str, tuple[object, object]]) -> frozenset[str]:
    """Lowercased slugs whose live row explicitly publishes both windows capped at 272K."""
    return frozenset(
        slug.strip().lower()
        for slug, (ctx, max_ctx) in windows.items()
        if type(ctx) is int and type(max_ctx) is int
        and ctx == _CODEX_STANDARD_272K_WINDOW and max_ctx == _CODEX_STANDARD_272K_WINDOW
    )


# Curated offline fallback (first-run, transient API failure). Only slugs the ChatGPT Codex
# OAuth backend actually accepts: the public API's "-pro" variants and the retired slugs in
# hermes_cli/model_retirement.py (gpt-5.5, gpt-5.4, gpt-5.4-mini, gpt-5.3-codex-spark) plus the
# older gpt-5.3-codex / gpt-5.2-codex / gpt-5.1-codex-* return HTTP 400 there ("not supported when
# using Codex with a ChatGPT account"), so listing them leaked dead picker choices (#52492). If
# OpenAI re-enables any, live discovery (_fetch_models_from_api) picks them up automatically.
DEFAULT_CODEX_MODELS: list[str] = [
    "gpt-6-sol",  # Implicit default must also work on plans without GPT-6.2.
    "gpt-6-luna",
    "gpt-5.6-sol",
    "gpt-5.6-terra",
    "gpt-5.6-luna"]

# Synthesize a newer slug when live discovery lists an older compatible one. No row may name a
# retired slug, as target or template: synthesis also runs on live catalogs, so a retired template
# would keep inventing rows and a retired target would resurrect a dead picker entry.
_FORWARD_COMPAT_TEMPLATE_MODELS: list[tuple[str, tuple[str, ...]]] = [
    ("gpt-6-sol", ("gpt-5.6-sol",)),
    ("gpt-6-luna", ("gpt-5.6-luna",))]


def _dedupe(model_ids) -> list[str]:
    """Order-preserving dedupe."""
    return list(dict.fromkeys(model_ids))


def _add_forward_compat_models(model_ids: list[str]) -> list[str]:
    """Surface newer Codex slugs missing from live discovery when an older compatible template is
    present (Clawdbot-style synthetic forward-compat catalog)."""
    ordered = _dedupe(model_ids)
    seen = set(ordered)
    for synthetic_model, template_models in _FORWARD_COMPAT_TEMPLATE_MODELS:
        if synthetic_model not in seen and any(template in seen for template in template_models):
            ordered.append(synthetic_model)
            seen.add(synthetic_model)
    return ordered


def _add_context_variants(model_ids: list[str], windows: Optional[dict] = None) -> list[str]:
    """Insert ``<slug>-900k`` large-context picker variants after eligible base slugs.

    ``windows`` is the live account catalog's ``{slug: (context_window, max_context_window)}``; each
    slug is judged by :func:`agent.model_metadata.codex_extended_window`, so a new catalog model with
    a larger max gets its variant with no code change, and a slug the catalog does not extend gets
    none. Slugs without catalog windows (offline hints, forward-compat rows) use the offline allowlist.
    Base slugs keep the cheaper advertised window; the suffix is stripped before the wire.
    """
    from agent.model_metadata import CODEX_CONTEXT_VARIANT_SUFFIX, codex_extended_window

    out: list[str] = []
    present = set(model_ids)
    for model_id in model_ids:
        out.append(model_id)
        variant = model_id + CODEX_CONTEXT_VARIANT_SUFFIX
        if model_id.endswith(CODEX_CONTEXT_VARIANT_SUFFIX) or variant in present or variant in out:
            continue
        if codex_extended_window(model_id, *(windows or {}).get(model_id, (None, None))) is not None:
            out.append(variant)
    return out


def _finalize_codex_models(model_ids: list[str], windows: Optional[dict] = None) -> list[str]:
    """Forward-compat synthesis + large-context variant synthesis."""
    return _add_context_variants(_add_forward_compat_models(model_ids), windows)


def _catalog_windows(entries: object) -> dict[str, tuple[object, object]]:
    """``{slug: (context_window, max_context_window)}`` for the visible rows :func:`_ranked_slugs` lists."""
    visible = set(_ranked_slugs(entries))
    return {
        item["slug"].strip(): (item.get("context_window"), item.get("max_context_window"))
        for item in entries if isinstance(item, dict) and isinstance(item.get("slug"), str) and item["slug"].strip() in visible
    } if isinstance(entries, list) else {}


def codex_model_requires_account_discovery(model: str) -> bool:
    """Whether a Codex model is only advertised after account discovery."""
    from agent.reasoning_effort import is_astra_model, is_gpt62_model, is_gpt63_astra_model
    from hermes_cli.model_normalize import normalize_model_for_provider

    normalized = normalize_model_for_provider(model, "openai-codex")
    return is_astra_model(model) or is_gpt62_model(normalized) or is_gpt63_astra_model(normalized)


def codex_catalog_credential_identity() -> str:
    """Identity of the eligible credential set live discovery would use right now, for the catalog cache key.

    Access/refresh tokens rotate in place while the account-scoped catalog stays authoritative for
    the same ChatGPT principal and route, so each entry keys on principal and resolved base URL,
    not the rotating token. Including every eligible same-endpoint pool candidate ensures adding,
    removing, or disabling a sibling account invalidates cached catalogs (#171024). An expired
    primary token with no eligible catalog candidate keeps its own ``expired\\n<route>`` state.
    Opaque non-JWT tokens fall back to the token itself (the caller hashes every part before
    anything is persisted).
    """
    from hermes_cli import auth
    from hermes_cli.auth_codex import _codex_base_url, resolve_codex_catalog_candidates

    try:
        candidates = resolve_codex_catalog_candidates()
    except Exception:  # pytest seat belt: no live catalog either way
        logger.debug("Codex catalog candidate resolution failed for cache identity", exc_info=True)
        candidates = []
    if not candidates:
        try:
            token, base_url = auth.resolve_codex_catalog_credentials()
            route = normalize_route_base_url(base_url.strip() or _codex_base_url())
        except Exception:
            logger.debug("Codex catalog fallback credential resolution failed for cache identity", exc_info=True)
            return "missing"
        if not token:
            return "missing"
        if auth._codex_access_token_is_expiring(token, 0):
            return "expired\n" + route
        return "ineligible\n" + route
    from agent.credential_pool import _codex_principal_identity

    parts: list[str] = []
    for candidate in candidates:
        principal = _codex_principal_identity(candidate.access_token)
        route = normalize_route_base_url(candidate.base_url.strip() or _codex_base_url())
        ident = ("/".join(principal) if principal else candidate.access_token) + "\n" + route
        if candidate.benched_models:
            ident += "\n" + ",".join(sorted(candidate.benched_models))
        parts.append(ident)
    return "\0".join(parts)


def _ranked_slugs(entries: object) -> list[str]:
    """Visible slugs from a Codex catalog ``models`` list, sorted by (priority, slug), deduped.

    Does not filter on ``supported_in_api``: that flag describes the public OpenAI API, while the
    OAuth-backed Codex backend still accepts slugs marked false there (Codex-only research previews).
    """
    sortable = []
    for item in entries:
        if not isinstance(item, dict):
            continue
        slug = item.get("slug")
        if not isinstance(slug, str) or not slug.strip():
            continue
        visibility = item.get("visibility")
        if isinstance(visibility, str) and visibility.strip().lower() in {"hide", "hidden"}:
            continue
        priority = item.get("priority")
        rank = int(priority) if isinstance(priority, (int, float)) else 10_000
        sortable.append((rank, slug.strip()))

    sortable.sort()
    return _dedupe(slug for _, slug in sortable)


def _fetch_models_from_api(access_token: str, base_url: Optional[str] = None) -> list[str]:
    """Fetch available models from the Codex API. Returns visible models sorted by priority.

    ``base_url`` is the host the credential is routed to (resolved together with it); the
    catalog is fetched there, never from a host the credential does not belong to (#121486).
    """
    try:
        from agent.model_metadata import _codex_catalog_probe_allowed
        from hermes_cli.auth_codex import _codex_base_url
        catalog_base = (base_url or "").strip().rstrip("/") or _codex_base_url()
        if not _codex_catalog_probe_allowed(access_token, catalog_base):
            return []
        import httpx
        # The per-account catalog needs ChatGPT-Account-ID (else ``{"models":[]}`` with HTTP 200
        # masquerades as "no models") and, for residency-enforced workspaces, the residency header.
        from agent.codex_headers import codex_account_headers
        headers = {"Authorization": f"Bearer {access_token}", **codex_account_headers(access_token)}
        from agent.model_metadata import fetch_codex_catalog_entries
        entries, status = fetch_codex_catalog_entries(
            lambda url: httpx.get(url, headers=headers, timeout=10), base_url=catalog_base)
    except Exception as exc:
        logger.debug("Failed to fetch Codex models from API: %s", exc)
        return []

    if status != 200 or not entries or not any(
        isinstance(item, dict) and isinstance(item.get("slug"), str) and item["slug"].strip()
        for item in entries
    ):
        return []
    ranked = _ranked_slugs(entries)
    windows = _catalog_windows(entries)
    result = LiveCodexModels(_finalize_codex_models(ranked, windows))
    result.verified_272k_models = _verified_272k_slugs(windows)
    result.advertised_models = frozenset(m.strip().lower() for m in _add_context_variants(ranked, windows))
    return result


def _read_default_model(codex_home: Path) -> Optional[str]:
    config_path = codex_home / "config.toml"
    if not config_path.exists():
        return None
    try:
        import tomllib
        import tomllib
        payload = tomllib.loads(config_path.read_text(encoding="utf-8-sig"))
    except Exception:
        return None
    model = payload.get("model") if isinstance(payload, dict) else None
    return model.strip() if isinstance(model, str) and model.strip() else None


def _read_cache_models(codex_home: Path) -> list[str]:
    cache_path = codex_home / "models_cache.json"
    if not cache_path.exists():
        return []
    try:
        raw = json.loads(cache_path.read_text(encoding="utf-8-sig"))
    except Exception:
        return []

    entries = raw.get("models") if isinstance(raw, dict) else None
    return _ranked_slugs(entries if isinstance(entries, list) else [])


def get_codex_model_ids(access_token: Optional[str] = None, base_url: Optional[str] = None) -> list[str]:
    """Available Codex model IDs: live API (if token) > config.toml default > local cache > defaults.

    Pass the ``base_url`` resolved together with ``access_token`` (runtime/pool route) so live
    discovery asks the credential's own host. Without a live answer the result is
    ``CuratedFallbackModels``: a cache placeholder that never replaces a verified catalog, since
    account-gated rows such as Astra are absent from the offline hints."""
    codex_home = Path(os.getenv("CODEX_HOME", "").strip() or str(Path.home() / ".codex")).expanduser()
    if access_token:
        api_models = _fetch_models_from_api(access_token, base_url=base_url)
        if isinstance(api_models, LiveCodexModels) or api_models:
            from hermes_cli.chat_catalog import without_generation_models

            live_result = LiveCodexModels(without_generation_models(_add_forward_compat_models(api_models)))
            live_result.verified_272k_models = getattr(api_models, "verified_272k_models", frozenset())
            explicit = getattr(api_models, "advertised_models", None)
            if explicit is not None:
                live_result.advertised_models = frozenset(
                    m.strip().lower() for m in without_generation_models(list(explicit))
                )
            return live_result
    # Late: models_catalog_static builds its codex table from this module at import time.
    from hermes_cli.models_catalog_static import CuratedFallbackModels

    from hermes_cli.model_retirement import model_retirement

    # A ~/.codex config.toml or models_cache.json written before a retirement still names the
    # dead slug; only these offline hints are filtered, a live catalog stays authoritative.
    default_model = _read_default_model(codex_home)
    hints = [*([default_model] if default_model else []), *_read_cache_models(codex_home), *DEFAULT_CODEX_MODELS]
    return CuratedFallbackModels(_finalize_codex_models([
        m for m in hints
        if not codex_model_requires_account_discovery(m) and model_retirement("openai-codex", m) is None]))


def _slug_is_benched(model_id: str, benched: frozenset[str]) -> bool:
    if not benched:
        return False
    from agent.model_metadata import strip_codex_context_variant_suffix

    slug_lower = model_id.strip().lower()
    return slug_lower in benched or strip_codex_context_variant_suffix(slug_lower) in benched


def _filter_benched_models(model_ids: list[str], benched: frozenset[str]) -> list[str]:
    """Drop models (and their ``-900k`` aliases) permanently entitlement-benched on this credential."""
    if not benched:
        return model_ids
    return [model_id for model_id in model_ids if not _slug_is_benched(model_id, benched)]


def _universal_benched_models(bench_sets: list[frozenset[str]]) -> frozenset[str]:
    """Slugs effectively entitlement-benched across every candidate (including base -> ``-900k``)."""
    if not bench_sets or any(not bs for bs in bench_sets):
        return frozenset()
    all_mentioned = set().union(*bench_sets)
    return frozenset(slug for slug in all_mentioned if all(_slug_is_benched(slug, bs) for bs in bench_sets))


def _drop_superseded_synthetic_variants(model_ids: list[str], advertised: set[str]) -> list[str]:
    """Drop synthetic ``-900k`` picker hints when explicit live catalogs advertise the base without extending it."""
    from agent.model_metadata import CODEX_CONTEXT_VARIANT_SUFFIX, strip_codex_context_variant_suffix

    out: list[str] = []
    for model_id in model_ids:
        slug_lower = model_id.strip().lower()
        if (
            slug_lower.endswith(CODEX_CONTEXT_VARIANT_SUFFIX)
            and slug_lower not in advertised
            and strip_codex_context_variant_suffix(slug_lower) in advertised
        ):
            continue
        out.append(model_id)
    return out


def get_codex_pool_model_ids() -> list[str]:
    """Available Codex model IDs across all eligible same-endpoint pool credentials (#171024).

    Each credential queries its own route and judges ``-900k`` eligibility strictly from its own
    catalog windows; live listings are unioned in pool priority order without mutating credentials
    or global priority. Falls back to offline hints when no live catalog answers.
    """
    try:
        from hermes_cli.auth_codex import resolve_codex_catalog_candidates
        candidates = resolve_codex_catalog_candidates()
    except Exception:
        logger.debug("Codex catalog candidate resolution failed; falling back to offline hints", exc_info=True)
        candidates = []
    if not candidates:
        return get_codex_model_ids(access_token=None, base_url=None)
    if len(candidates) == 1 and not candidates[0].benched_models:
        only = candidates[0]
        return get_codex_model_ids(access_token=only.access_token, base_url=only.base_url or None)
    live_answered = False
    merged: list[str] = []
    seen: set[str] = set()
    verified_272k: set[str] = set()
    non_272k_seen: set[str] = set()
    advertised_union: set[str] = set()
    for candidate in candidates:
        api_models = _fetch_models_from_api(candidate.access_token, base_url=candidate.base_url or None)
        if not (isinstance(api_models, LiveCodexModels) or api_models):
            continue
        live_answered = True
        api_272k = getattr(api_models, "verified_272k_models", frozenset())
        api_advertised = _strict_advertised_codex_models(api_models, candidate.benched_models)
        advertised_union.update(api_advertised)
        for model_id in _filter_benched_models(_add_forward_compat_models(api_models), candidate.benched_models):
            slug_lower = model_id.strip().lower()
            if slug_lower in api_272k:
                verified_272k.add(slug_lower)
            elif slug_lower in api_advertised:
                non_272k_seen.add(slug_lower)
            if model_id not in seen:
                seen.add(model_id)
                merged.append(model_id)
    universal_benched = _universal_benched_models([c.benched_models for c in candidates])
    if live_answered:
        from hermes_cli.chat_catalog import without_generation_models

        live_result = LiveCodexModels(
            without_generation_models(_drop_superseded_synthetic_variants(merged, advertised_union))
        )
        live_result.benched_models = universal_benched
        live_result.verified_272k_models = frozenset(verified_272k - non_272k_seen)
        live_result.advertised_models = frozenset(advertised_union)
        return live_result
    fallback = get_codex_model_ids(access_token=None, base_url=None)
    if universal_benched:
        from hermes_cli.chat_catalog import without_generation_models
        from hermes_cli.models_catalog_static import CuratedFallbackModels

        class _BenchedFallbackModels(CuratedFallbackModels):
            benched_models: frozenset[str] = frozenset()

        filtered = without_generation_models(_filter_benched_models(list(fallback), universal_benched))
        result = _BenchedFallbackModels(filtered)
        result.benched_models = universal_benched
        return result
    return fallback


def _strict_advertised_codex_models(api_models: list[str], benched_models: frozenset[str]) -> set[str]:
    """Models explicitly advertised by a live account catalog (excluding synthetic forward-compat hints)."""
    from hermes_cli.chat_catalog import without_generation_models

    explicit = getattr(api_models, "advertised_models", None)
    raw_models = list(explicit) if explicit is not None else list(api_models)
    filtered = without_generation_models(_filter_benched_models(raw_models, benched_models))
    return {m.strip().lower() for m in filtered}


def codex_credential_supports_model(
    model: str,
    access_token: str,
    base_url: Optional[str] = None,
    *,
    expected_base_url: Optional[str] = None,
    benched_models: frozenset[str] = frozenset(),
) -> bool:
    """True only when *access_token* proves live catalog support for *model* on the expected endpoint (#171024)."""
    from agent.model_metadata import _bare_codex_slug
    from hermes_cli.auth_codex import _codex_base_url

    target_slug = _bare_codex_slug(model)
    token = (access_token or "").strip()
    if not target_slug or not token:
        return False
    default_route = _codex_base_url()
    cand_route = normalize_route_base_url(base_url or default_route)
    if expected_base_url and cand_route != normalize_route_base_url(expected_base_url):
        return False
    if benched_models and not _filter_benched_models([target_slug], benched_models):
        return False
    api_models = _fetch_models_from_api(token, base_url=base_url or None)
    if not (isinstance(api_models, LiveCodexModels) or api_models):
        return False
    return target_slug in _strict_advertised_codex_models(api_models, benched_models)


def _same_route_codex_pool_ids(target_route: str, default_route: str) -> set[str]:
    """All persisted Codex pool row IDs targeting *target_route* (including cooling/unprobed rows)."""
    try:
        from hermes_cli.auth import read_credential_pool

        rows = read_credential_pool("openai-codex")
    except Exception:
        logger.debug("Could not inspect Codex pool rows for %s", target_route, exc_info=True)
        return set()
    ids: set[str] = set()
    for row in rows or ():
        if not isinstance(row, dict):
            continue
        row_id = str(row.get("id") or "").strip()
        if not row_id:
            continue
        if normalize_route_base_url(str(row.get("base_url") or "").strip() or default_route) == target_route:
            ids.add(row_id)
    return ids


def _find_current_codex_candidate(
    same_route_candidates: list,
    target_route: str,
    default_route: str,
    resolved_tok: str,
    session_tok: str,
):
    """Identify the active same-route candidate, preferring *session_tok* when present."""
    from agent.credential_pool import _codex_principal_identity

    def _matches(cand, tok: str, principal: Optional[tuple[str, str]]) -> bool:
        if not tok:
            return False
        if cand.access_token == tok:
            return True
        cand_route = normalize_route_base_url(cand.base_url or default_route)
        return (
            principal is not None
            and cand_route == target_route
            and _codex_principal_identity(cand.access_token) == principal
        )

    if session_tok:
        session_principal = _codex_principal_identity(session_tok)
        session_cand = next((c for c in same_route_candidates if _matches(c, session_tok, session_principal)), None)
        if session_cand is not None:
            return session_tok, session_cand
    resolved_principal = _codex_principal_identity(resolved_tok) if resolved_tok else None
    resolved_cand = next((c for c in same_route_candidates if _matches(c, resolved_tok, resolved_principal)), None)
    return resolved_tok, resolved_cand


def _candidate_model_support(cand, target_slug: str) -> tuple[Optional[bool], bool]:
    """Return ``(explicitly_supported, synthetic_hint)`` for *target_slug* on *cand*."""
    if cand.benched_models and not _filter_benched_models([target_slug], cand.benched_models):
        return False, False
    api_models = _fetch_models_from_api(cand.access_token, base_url=cand.base_url or None)
    if not (isinstance(api_models, LiveCodexModels) or api_models):
        return None, False
    if target_slug in _strict_advertised_codex_models(api_models, cand.benched_models):
        return True, False
    from hermes_cli.chat_catalog import without_generation_models

    synthetic = {
        m.strip().lower()
        for m in without_generation_models(
            _filter_benched_models(_add_forward_compat_models(api_models), cand.benched_models)
        )
    }
    return False, target_slug in synthetic


def _probe_codex_candidates_for_model(
    same_route_candidates: list,
    target_slug: str,
    current_cand,
) -> tuple[Optional[bool], list, set[str], bool, bool]:
    any_live_answered = False
    any_synthetic_hint = False
    current_offers: Optional[bool] = None
    proven_cands = []
    proven_ids: set[str] = set()
    for cand in same_route_candidates:
        offers, synthetic_hint = _candidate_model_support(cand, target_slug)
        if cand is current_cand:
            current_offers = offers
        if offers is True:
            proven_cands.append(cand)
            cand_id = getattr(cand, "credential_id", "")
            if cand_id:
                proven_ids.add(cand_id)
        elif offers is False:
            any_live_answered = True
            if synthetic_hint:
                any_synthetic_hint = True
    return current_offers, proven_cands, proven_ids, any_live_answered, any_synthetic_hint


def resolve_compatible_codex_catalog_credential(
    model: str,
    *,
    current_token: str = "",
    current_base_url: str = "",
    session_token: str = "",
    session_base_url: str = "",
    require_credential_id: bool = False,
) -> tuple[str, Optional[tuple[str, str, str]]]:
    """Check whether *current_token* supports *model* on the active Codex endpoint, or find an
    eligible same-endpoint pool candidate whose live catalog advertises *model* (#171024).

    Returns ``(status, credential)`` where ``credential`` is ``(access_token, base_url, credential_id)``
    and ``status`` is:
    - ``"unchanged"``: *current_token* already offers *model*, or no live catalog proved
      incompatibility (offline / no pool candidates); ``credential`` still carries the non-secret
      ``credential_id`` whenever ordinary pool selection cannot guarantee compatibility across all
      same-endpoint pool accounts (even if the compatible account is currently first).
    - ``"selected"``: another eligible same-endpoint pool candidate offers *model*; caller
      adopts ``(access_token, base_url, credential_id)`` without changing global pool priority.
    - ``"incompatible"``: live catalog(s) answered on this endpoint and none of the eligible
      candidates advertise *model*.
    """
    from agent.model_metadata import _bare_codex_slug
    from hermes_cli.auth_codex import (
        _codex_access_token_is_expiring,
        _codex_base_url,
        resolve_codex_catalog_candidates,
    )

    target_slug = _bare_codex_slug(model)
    if not target_slug:
        return "unchanged", None
    try:
        candidates = resolve_codex_catalog_candidates()
    except Exception:
        logger.debug("Codex catalog candidate resolution failed during switch credential check", exc_info=True)
        return "unchanged", None
    if not candidates:
        return "unchanged", None

    default_route = _codex_base_url()
    resolved_tok = (current_token or "").strip()
    target_route = normalize_route_base_url(current_base_url or default_route)
    session_tok = (
        (session_token or "").strip()
        if (not session_base_url or normalize_route_base_url(session_base_url) == target_route)
        else ""
    )
    same_route_candidates = [
        c for c in candidates if normalize_route_base_url(c.base_url or default_route) == target_route
    ]
    if not same_route_candidates:
        return "unchanged", None

    current_tok, current_cand = _find_current_codex_candidate(
        same_route_candidates, target_route, default_route, resolved_tok, session_tok
    )
    current_offers, proven_cands, proven_ids, any_live_answered, any_synthetic_hint = (
        _probe_codex_candidates_for_model(same_route_candidates, target_slug, current_cand)
    )

    same_route_pool_ids = _same_route_codex_pool_ids(target_route, default_route)
    all_pool_compatible = (
        not require_credential_id
        and (len(same_route_pool_ids) <= 1 or same_route_pool_ids.issubset(proven_ids))
    )

    if current_cand is not None and current_offers is True:
        cand_id = getattr(current_cand, "credential_id", "")
        pin_id = "" if all_pool_compatible else cand_id
        if current_cand.access_token != current_tok and _codex_access_token_is_expiring(current_tok, 0):
            return "selected", (current_cand.access_token, current_cand.base_url or default_route, pin_id)
        if pin_id or current_tok != resolved_tok:
            return "unchanged", (current_tok, current_base_url or current_cand.base_url or default_route, pin_id)
        return "unchanged", None

    if proven_cands:
        chosen = proven_cands[0]
        pin_id = "" if all_pool_compatible else getattr(chosen, "credential_id", "")
        return "selected", (chosen.access_token, chosen.base_url or default_route, pin_id)

    if current_cand is not None and current_offers is None:
        cand_id = getattr(current_cand, "credential_id", "")
        if cand_id and not all_pool_compatible:
            if current_cand.access_token != current_tok and _codex_access_token_is_expiring(current_tok, 0):
                return "selected", (current_cand.access_token, current_cand.base_url or default_route, cand_id)
            return "unchanged", (current_tok, current_base_url or current_cand.base_url or default_route, cand_id)
        if any_live_answered and not all_pool_compatible:
            return "incompatible", None
        if current_tok != resolved_tok:
            return "unchanged", (current_tok, current_base_url or current_cand.base_url or default_route, "")
        return "unchanged", None
    if any_synthetic_hint and not require_credential_id and len(same_route_pool_ids) <= 1 and len(same_route_candidates) == 1:
        if current_cand is not None and current_tok != resolved_tok:
            return "unchanged", (current_tok, current_base_url or current_cand.base_url or default_route, "")
        return "unchanged", None
    return ("incompatible", None) if any_live_answered else ("unchanged", None)


def reconcile_codex_switch_credential(
    model: str,
    *,
    current_token: str = "",
    current_base_url: str = "",
    session_token: str = "",
    session_base_url: str = "",
    recognized: bool = False,
) -> tuple[str, str, str, str]:
    """Return ``(api_key, base_url, credential_id, error_message)`` for an ``openai-codex`` switch (#171024)."""
    from agent.model_metadata import CODEX_CONTEXT_VARIANT_SUFFIX

    status, cred = resolve_compatible_codex_catalog_credential(
        model,
        current_token=current_token,
        current_base_url=current_base_url,
        session_token=session_token,
        session_base_url=session_base_url,
    )
    if status == "selected" and cred is not None:
        return cred[0], cred[1], cred[2], ""
    if status == "unchanged" and cred is not None:
        return cred[0] or current_token, current_base_url or cred[1], cred[2], ""
    if status == "incompatible" and (
        recognized or model.strip().lower().endswith(CODEX_CONTEXT_VARIANT_SUFFIX)
    ):
        return (
            current_token,
            current_base_url,
            "",
            f"Model `{model}` could not be matched to an eligible Codex account credential "
            "on this endpoint — no eligible account catalog confirmed support for it.",
        )
    return current_token, current_base_url, "", ""
