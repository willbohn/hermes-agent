"""Regression tests for multi-account Codex pool catalog discovery and -900k validation (#171024).

With two valid Codex logins on the same endpoint and different account catalogs (Account A
Luna-only, Account B advertising Astra + extended context), pool discovery must surface Account B's
models without reordering global priority, mutating auth.json, or leaking B's context limits onto A.
Ineligible sibling entries (dead, expired, cooling/exhausted, different endpoint, entitlement-benched)
must never expand the catalog, and validation must distinguish absent-from-catalog from 272K-limited.
"""

from __future__ import annotations

import base64
import json
import sys
import time
from types import SimpleNamespace

import pytest

import agent.codex_service_tiers as service_tiers
import agent.model_metadata as mm
from hermes_cli.auth import DEFAULT_CODEX_BASE_URL
from hermes_cli.codex_models import codex_catalog_credential_identity
from hermes_cli.model_switch import switch_model
from hermes_cli.models import provider_model_ids
from hermes_cli.models_validate import validate_requested_model

CHATGPT = DEFAULT_CODEX_BASE_URL
OTHER_GATEWAY = "https://other-codex-gw.example/backend-api/codex"
LUNA_MODELS = [
    {"slug": "gpt-6-luna", "priority": 0, "visibility": "list", "context_window": 272_000, "max_context_window": 872_000},
    {"slug": "gpt-5.6-luna", "priority": 1, "visibility": "list", "context_window": 272_000, "max_context_window": 872_000},
]
ASTRA_MODELS = [
    {"slug": "gpt-6.3-astra", "priority": 0, "visibility": "list", "context_window": 272_000, "max_context_window": 872_000},
    {"slug": "gpt-6.4-astra", "priority": 1, "visibility": "list", "context_window": 272_000, "max_context_window": 872_000},
]


def _codex_jwt(account: str, *, exp_offset: int = 86_400) -> str:
    enc = lambda raw: base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")
    header = enc(b'{"alg":"RS256"}')
    claims = {
        "sub": f"user-{account}",
        "exp": int(time.time()) + exp_offset,
        "https://api.openai.com/auth": {"chatgpt_account_id": account},
    }
    return f"{header}.{enc(json.dumps(claims).encode('utf-8'))}.sig"


def _pool_entry(entry_id: str, token: str, *, priority: int, base_url: str = CHATGPT, **extra) -> dict:
    return {
        "id": entry_id,
        "label": entry_id,
        "auth_type": "oauth",
        "source": "manual:device_code",
        "priority": priority,
        "request_count": 0,
        "access_token": token,
        "refresh_token": f"rt-{entry_id}",
        "base_url": base_url,
        "last_status": "ok",
        **extra,
    }


def _setup_pool_home(tmp_path, monkeypatch, entries: list[dict], catalogs_by_route: dict[tuple[str, str], list[dict]]):
    home = tmp_path / "hermes-home"
    home.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "no-codex-cli"))
    monkeypatch.delenv("HERMES_CODEX_BASE_URL", raising=False)
    monkeypatch.setattr(mm, "_codex_oauth_context_cache", {})
    monkeypatch.setattr(mm, "_codex_oauth_max_context_cache", {})
    monkeypatch.setattr(service_tiers, "_catalogs", {})
    (home / "config.yaml").write_text(
        "model:\n  provider: openai-codex\n  default: gpt-6-luna\nauth:\n  adopt_external_logins: false\n",
        encoding="utf-8",
    )
    auth_path = home / "auth.json"
    auth_path.write_text(
        json.dumps({"version": 1, "providers": {}, "credential_pool": {"openai-codex": entries}}),
        encoding="utf-8",
    )

    seen_requests: list[tuple[str, str]] = []

    def fake_get(url: str, headers: dict | None = None, **_kw):
        token = (headers or {}).get("Authorization", "").removeprefix("Bearer ")
        seen_requests.append((token, url))
        rows = next(
            (models for (tok, base), models in catalogs_by_route.items() if tok == token and url.startswith(base)),
            [],
        )
        return SimpleNamespace(status_code=200, json=lambda: {"models": rows})

    monkeypatch.setitem(sys.modules, "httpx", SimpleNamespace(get=fake_get))
    monkeypatch.setattr(mm.model_metadata_http, "get", fake_get)
    return auth_path, seen_requests


def test_eligible_sibling_codex_account_surfaces_models_and_allows_900k_switch_without_leaking_limits(
    tmp_path, monkeypatch
):
    """Account A (Luna-only) must not hide Account B's Astra/-900k models on the same endpoint,
    and must never inherit Account B's extended-context window or lose its pool priority."""
    token_a, token_b = _codex_jwt("acct-luna"), _codex_jwt("acct-astra")
    auth_path, _seen = _setup_pool_home(
        tmp_path,
        monkeypatch,
        [_pool_entry("a", token_a, priority=0), _pool_entry("b", token_b, priority=1)],
        {(token_a, CHATGPT): LUNA_MODELS, (token_b, CHATGPT): ASTRA_MODELS},
    )
    auth_before = auth_path.read_bytes()

    discovered = provider_model_ids("openai-codex", force_refresh=True)
    assert discovered[:4] == ["gpt-6-luna", "gpt-6-luna-900k", "gpt-5.6-luna", "gpt-5.6-luna-900k"]
    assert {"gpt-6.3-astra", "gpt-6.3-astra-900k", "gpt-6.4-astra", "gpt-6.4-astra-900k"} <= set(discovered)

    # Picker-level toggle finds Account B's real budget, while Account A itself never gets B's window.
    assert service_tiers.extended_context_window("gpt-6.4-astra-900k", provider="openai-codex", base_url=CHATGPT) == 872_000
    assert service_tiers.extended_context_window(
        "gpt-6.4-astra-900k", provider="openai-codex", base_url=CHATGPT, access_token=token_a
    ) is None
    assert mm._resolve_codex_oauth_context_length_with_source("gpt-6.4-astra-900k", token_a, CHATGPT) == (None, "")
    assert mm._resolve_codex_oauth_context_length_with_source("gpt-6.4-astra-900k", token_b, CHATGPT)[0] == 872_000

    # Read-only discovery and capability queries must leave auth.json byte-identical.
    two_acct_identity = codex_catalog_credential_identity()
    assert auth_path.read_bytes() == auth_before

    # Explicit switch to a catalog-only -900k variant (not in the offline allowlist) succeeds
    # without silently reordering global pool priority.
    result = switch_model(
        "gpt-6.4-astra-900k",
        current_provider="openai-codex",
        current_model="gpt-6-luna",
        current_base_url=CHATGPT,
        current_api_key=token_a,
        explicit_provider="openai-codex",
    )
    assert result.success is True
    assert result.new_model == "gpt-6.4-astra-900k"
    assert result.api_key == token_b
    assert result.base_url == CHATGPT
    # Switching to a model Account A already supports retains Account A.
    luna_result = switch_model(
        "gpt-6-luna-900k",
        current_provider="openai-codex",
        current_model="gpt-6-luna",
        current_base_url=CHATGPT,
        current_api_key=token_a,
        explicit_provider="openai-codex",
    )
    assert luna_result.success is True
    assert luna_result.api_key == token_a
    persisted_pool = json.loads(auth_path.read_text(encoding="utf-8"))["credential_pool"]["openai-codex"]
    assert [(row["id"], row["priority"]) for row in persisted_pool] == [("a", 0), ("b", 1)]

    # Removing Account B invalidates the catalog credential identity so stale cached rows drop.
    auth_path.write_text(
        json.dumps({"version": 1, "providers": {}, "credential_pool": {"openai-codex": [_pool_entry("a", token_a, priority=0)]}}),
        encoding="utf-8",
    )
    assert codex_catalog_credential_identity() != two_acct_identity


@pytest.mark.parametrize(
    "ineligible_kind,extra",
    [
        ("dead", {"last_status": "dead"}),
        ("expired", {"_expired": True}),
        ("cooling", {"last_status": "exhausted", "last_error_code": 429, "last_error_reason": "usage_limit_reached", "last_error_reset_at": time.time() + 3600}),
        ("auth_exhausted", {"last_status": "exhausted", "last_error_code": 401, "failure_reason": "auth", "last_status_at": time.time()}),
        ("other_endpoint", {"base_url": OTHER_GATEWAY}),
        ("entitlement_benched", {"model_cooldowns": {"gpt-6.4-astra": time.time() + 365 * 86_400}, "model_cooldown_kinds": {"gpt-6.4-astra": "entitlement"}}),
    ],
)
def test_ineligible_second_account_cannot_unlock_variant_and_reports_absent_catalog(
    tmp_path, monkeypatch, ineligible_kind, extra
):
    """Negative control: an ineligible sibling account must not unlock Astra-900k, and validation
    must report that the model is absent from eligible catalogs rather than claiming it enforces 272K."""
    token_a = _codex_jwt("acct-luna")
    entry_extra = dict(extra)
    expired = entry_extra.pop("_expired", False)
    token_b = _codex_jwt("acct-astra", exp_offset=-60 if expired else 86_400)
    b_base = entry_extra.get("base_url", CHATGPT)
    _auth_path, seen = _setup_pool_home(
        tmp_path,
        monkeypatch,
        [_pool_entry("a", token_a, priority=0), _pool_entry("b", token_b, priority=1, **entry_extra)],
        {(token_a, CHATGPT): LUNA_MODELS, (token_b, b_base): ASTRA_MODELS},
    )

    discovered = provider_model_ids("openai-codex", force_refresh=True)
    assert "gpt-6.4-astra" not in discovered
    assert "gpt-6.4-astra-900k" not in discovered
    if ineligible_kind != "entitlement_benched":
        assert all(tok != token_b for tok, _url in seen), f"ineligible {ineligible_kind} credential must not be probed"

    verdict = validate_requested_model("gpt-6.4-astra-900k", "openai-codex")
    assert verdict["accepted"] is False
    assert "not listed" in verdict["message"]
    assert "enforces the standard 272K window" not in verdict["message"]


def test_negative_controls_distinguish_absent_model_from_present_272k_model(tmp_path, monkeypatch):
    """When neither eligible account supports -900k: an absent model reports catalog absence,
    while a model present without max_context_window > context_window reports the 272K limit."""
    token_a, token_b = _codex_jwt("acct-a"), _codex_jwt("acct-b")
    limited_models = [
        {"slug": "gpt-6.4-limited", "priority": 0, "visibility": "list", "context_window": 272_000, "max_context_window": 272_000},
    ]
    _setup_pool_home(
        tmp_path,
        monkeypatch,
        [_pool_entry("a", token_a, priority=0), _pool_entry("b", token_b, priority=1)],
        {(token_a, CHATGPT): LUNA_MODELS, (token_b, CHATGPT): limited_models},
    )

    discovered = provider_model_ids("openai-codex", force_refresh=True)
    assert "gpt-6.4-limited" in discovered
    assert "gpt-6.4-limited-900k" not in discovered

    present_verdict = validate_requested_model("gpt-6.4-limited-900k", "openai-codex")
    assert present_verdict["accepted"] is False
    assert "enforces the standard 272K window" in present_verdict["message"]

    absent_verdict = validate_requested_model("gpt-6.4-astra-900k", "openai-codex")
    assert absent_verdict["accepted"] is False
    assert "not listed" in absent_verdict["message"]
    assert "enforces the standard 272K window" not in absent_verdict["message"]


def test_extended_context_window_does_not_fallback_past_bench_endpoint_or_expiry(tmp_path, monkeypatch):
    """When every candidate is filtered out (entitlement-benched incl. vendor prefix, bound to
    another endpoint, or expired), picker-level extended_context_window must return None instead
    of falling back to the unfiltered primary credential."""
    # 1. Sole account with gpt-6.4-astra entitlement-benched (bare and vendor-prefixed).
    token_benched = _codex_jwt("acct-benched")
    _setup_pool_home(
        tmp_path / "benched",
        monkeypatch,
        [_pool_entry(
            "b",
            token_benched,
            priority=0,
            model_cooldowns={"gpt-6.4-astra": time.time() + 365 * 86_400},
            model_cooldown_kinds={"gpt-6.4-astra": "entitlement"},
        )],
        {(token_benched, CHATGPT): ASTRA_MODELS},
    )
    assert service_tiers.extended_context_window("gpt-6.4-astra-900k", provider="openai-codex", base_url=CHATGPT) is None
    assert service_tiers.extended_context_window("openai/gpt-6.4-astra-900k", provider="openai-codex", base_url=CHATGPT) is None

    # 2. Sole account bound to OTHER_GATEWAY must never be sent to CHATGPT.
    token_other = _codex_jwt("acct-other")
    _auth_other, seen_other = _setup_pool_home(
        tmp_path / "other-gw",
        monkeypatch,
        [_pool_entry("o", token_other, priority=0, base_url=OTHER_GATEWAY)],
        {(token_other, CHATGPT): ASTRA_MODELS, (token_other, OTHER_GATEWAY): ASTRA_MODELS},
    )
    assert service_tiers.extended_context_window("gpt-6.4-astra-900k", provider="openai-codex", base_url=CHATGPT) is None
    assert seen_other == []

    # 3. Sole account with an expired token must not trigger a fallback probe.
    token_expired = _codex_jwt("acct-expired", exp_offset=-60)
    _auth_exp, seen_exp = _setup_pool_home(
        tmp_path / "expired",
        monkeypatch,
        [_pool_entry("e", token_expired, priority=0)],
        {(token_expired, CHATGPT): ASTRA_MODELS},
    )
    assert service_tiers.extended_context_window("gpt-6.4-astra-900k", provider="openai-codex", base_url=CHATGPT) is None
    assert seen_exp == []


def test_healthy_singleton_does_not_probe_cooling_pool_sibling(tmp_path, monkeypatch):
    """When providers.openai-codex holds a healthy singleton and credential_pool only holds an
    actively cooling sibling, discovery must not append or probe the cooling sibling."""
    token_a = _codex_jwt("acct-singleton")
    token_b = _codex_jwt("acct-cooling")
    auth_path, seen = _setup_pool_home(
        tmp_path,
        monkeypatch,
        [_pool_entry(
            "b",
            token_b,
            priority=0,
            last_status="exhausted",
            last_error_code=429,
            last_error_reason="usage_limit_reached",
            last_error_reset_at=time.time() + 3600,
        )],
        {(token_a, CHATGPT): LUNA_MODELS, (token_b, CHATGPT): ASTRA_MODELS},
    )
    auth_doc = json.loads(auth_path.read_text(encoding="utf-8"))
    auth_doc["providers"]["openai-codex"] = {
        "tokens": {"access_token": token_a, "refresh_token": "rt-singleton"},
        "base_url": CHATGPT,
    }
    auth_path.write_text(json.dumps(auth_doc), encoding="utf-8")

    discovered = provider_model_ids("openai-codex", force_refresh=True)
    assert "gpt-6-luna" in discovered
    assert "gpt-6.4-astra" not in discovered
    assert "gpt-6.4-astra-900k" not in discovered
    assert all(tok != token_b for tok, _url in seen)
    assert service_tiers.extended_context_window("gpt-6.4-astra-900k", provider="openai-codex", base_url=CHATGPT) is None


def test_expired_primary_pool_row_does_not_hide_healthy_same_endpoint_sibling(tmp_path, monkeypatch):
    """An expired primary pool row must not abort candidate resolution and hide a healthy sibling."""
    token_expired = _codex_jwt("acct-expired", exp_offset=-3600)
    token_healthy = _codex_jwt("acct-astra", exp_offset=86_400)
    _auth_path, seen = _setup_pool_home(
        tmp_path,
        monkeypatch,
        [_pool_entry("a", token_expired, priority=0), _pool_entry("b", token_healthy, priority=1)],
        {(token_expired, CHATGPT): LUNA_MODELS, (token_healthy, CHATGPT): ASTRA_MODELS},
    )

    discovered = provider_model_ids("openai-codex", force_refresh=True)
    assert {"gpt-6.3-astra", "gpt-6.3-astra-900k", "gpt-6.4-astra", "gpt-6.4-astra-900k"} <= set(discovered)
    assert all(tok != token_expired for tok, _url in seen)
    assert any(tok == token_healthy for tok, _url in seen)


def test_entitlement_benches_are_endpoint_scoped_and_merged_across_same_principal_siblings(tmp_path, monkeypatch):
    """A bench on a different endpoint must not suppress models on the active endpoint, while a
    same-endpoint bench for a sibling's principal must suppress that model on the sibling too."""
    token_a = _codex_jwt("acct-luna")
    token_a_other = _codex_jwt("acct-luna", exp_offset=86_500)
    token_b_1 = _codex_jwt("acct-astra", exp_offset=86_400)
    token_b_2 = _codex_jwt("acct-astra", exp_offset=86_600)
    bench_until = time.time() + 1800
    _auth_path, _seen = _setup_pool_home(
        tmp_path,
        monkeypatch,
        [
            _pool_entry("a", token_a, priority=0, base_url=CHATGPT),
            _pool_entry(
                "a-other",
                token_a_other,
                priority=1,
                base_url=OTHER_GATEWAY,
                model_cooldowns={"gpt-6-luna": bench_until},
                model_cooldown_kinds={"gpt-6-luna": "entitlement"},
            ),
            _pool_entry("b1", token_b_1, priority=2, base_url=CHATGPT),
            _pool_entry(
                "b2",
                token_b_2,
                priority=3,
                base_url=CHATGPT,
                model_cooldowns={"gpt-6.4-astra": bench_until},
                model_cooldown_kinds={"gpt-6.4-astra": "entitlement"},
            ),
        ],
        {(token_a, CHATGPT): LUNA_MODELS, (token_b_1, CHATGPT): ASTRA_MODELS},
    )

    discovered = provider_model_ids("openai-codex", force_refresh=True)
    # Different-endpoint bench on acct-luna must not hide gpt-6-luna on CHATGPT.
    assert "gpt-6-luna" in discovered
    assert "gpt-6-luna-900k" in discovered
    # Same-endpoint principal bench on b2 must suppress gpt-6.4-astra on sibling b1.
    assert "gpt-6.3-astra" in discovered
    assert "gpt-6.4-astra" not in discovered
    assert "gpt-6.4-astra-900k" not in discovered


def test_single_account_setup_flow_filters_entitlement_benched_models(tmp_path, monkeypatch):
    """A sole entitlement-benched Codex account in setup must still filter benched models."""
    from hermes_cli.model_setup_flows import _model_flow_openai_codex

    token_only = _codex_jwt("acct-single")
    bench_until = time.time() + 1800
    _auth_path, _seen = _setup_pool_home(
        tmp_path,
        monkeypatch,
        [
            _pool_entry(
                "only",
                token_only,
                priority=0,
                model_cooldowns={"gpt-6.4-astra": bench_until},
                model_cooldown_kinds={"gpt-6.4-astra": "entitlement"},
            ),
        ],
        {(token_only, CHATGPT): ASTRA_MODELS},
    )
    monkeypatch.setattr("builtins.input", lambda _prompt="": "1")
    captured: dict[str, list[str]] = {}

    def fake_prompt(models, **_kw):
        captured["models"] = list(models)
        return models[0]

    monkeypatch.setattr("hermes_cli.auth._prompt_model_selection", fake_prompt)
    monkeypatch.setattr("hermes_cli.model_setup_flows._activate_provider_model", lambda *_a, **_kw: None)

    _model_flow_openai_codex({}, current_model="gpt-6.3-astra")

    assert "gpt-6.3-astra" in captured["models"]
    assert "gpt-6.4-astra" not in captured["models"]
    assert "gpt-6.4-astra-900k" not in captured["models"]


def test_setup_flow_unions_pool_and_filters_bench_when_singleton_differs_from_priority_zero(tmp_path, monkeypatch):
    """When providers.openai-codex holds a different account than priority-0 in the pool, setup
    must still union both catalogs and enforce entitlement benches on the priority-0 pool row."""
    from hermes_cli.model_setup_flows import _model_flow_openai_codex

    token_a = _codex_jwt("acct-luna")
    token_b = _codex_jwt("acct-astra", exp_offset=86_400)
    bench_until = time.time() + 1800
    auth_path, _seen = _setup_pool_home(
        tmp_path,
        monkeypatch,
        [
            _pool_entry(
                "b",
                token_b,
                priority=0,
                model_cooldowns={"gpt-6.4-astra": bench_until},
                model_cooldown_kinds={"gpt-6.4-astra": "entitlement"},
            ),
            _pool_entry("a", token_a, priority=1),
        ],
        {(token_a, CHATGPT): LUNA_MODELS, (token_b, CHATGPT): ASTRA_MODELS},
    )
    # Put Account A (priority=1) in providers.openai-codex so singleton-first candidate order
    # [A, B] differs from pool-first auth status [B].
    store = json.loads(auth_path.read_text(encoding="utf-8"))
    store["providers"]["openai-codex"] = {
        "tokens": {"access_token": token_a, "refresh_token": "ref-a"},
        "base_url": CHATGPT,
    }
    auth_path.write_text(json.dumps(store), encoding="utf-8")

    monkeypatch.setattr("builtins.input", lambda _prompt="": "1")
    captured: dict[str, list[str]] = {}

    def fake_prompt(models, **_kw):
        captured["models"] = list(models)
        return models[0]

    monkeypatch.setattr("hermes_cli.auth._prompt_model_selection", fake_prompt)
    monkeypatch.setattr("hermes_cli.model_setup_flows._activate_provider_model", lambda *_a, **_kw: None)

    _model_flow_openai_codex({}, current_model="gpt-6.3-astra")

    assert "gpt-6-luna" in captured["models"]
    assert "gpt-6.3-astra" in captured["models"]
    assert "gpt-6.4-astra" not in captured["models"]
    assert "gpt-6.4-astra-900k" not in captured["models"]


def test_benched_only_live_catalog_stays_empty_and_rejects_validation(tmp_path, monkeypatch):
    """When live discovery succeeds but every returned model is entitlement-benched, discovery
    must stay empty (no offline hint fallback) and validation must reject Codex models."""
    token_a = _codex_jwt("acct-benched-all")
    bench_until = time.time() + 365 * 86_400
    _setup_pool_home(
        tmp_path,
        monkeypatch,
        [
            _pool_entry(
                "a",
                token_a,
                priority=0,
                model_cooldowns={"gpt-6-luna": bench_until, "gpt-5.6-luna": bench_until},
                model_cooldown_kinds={"gpt-6-luna": "entitlement", "gpt-5.6-luna": "entitlement"},
            ),
        ],
        {(token_a, CHATGPT): LUNA_MODELS},
    )

    discovered = provider_model_ids("openai-codex", force_refresh=True)
    assert discovered == []

    assert validate_requested_model("gpt-6-luna", "openai-codex")["accepted"] is False
    assert validate_requested_model("gpt-5.6-sol-900k", "openai-codex")["accepted"] is False

    from hermes_cli.codex_models import LiveCodexModels, get_codex_pool_model_ids
    from hermes_cli.models_catalog_static import CuratedFallbackModels

    models = get_codex_pool_model_ids()
    assert models == []
    assert isinstance(models, LiveCodexModels)
    assert not isinstance(models, CuratedFallbackModels)


def test_offline_fallback_filters_universally_benched_models_with_curated_marker(tmp_path, monkeypatch):
    """When all live probes fail and every eligible candidate has a model entitlement-benched,
    the curated offline fallback must filter out that universally benched model while retaining
    its CuratedFallbackModels marker and non-benched defaults."""
    from hermes_cli.codex_models import DEFAULT_CODEX_MODELS
    from hermes_cli.models_catalog_static import CuratedFallbackModels

    token_a, token_b = _codex_jwt("acct-off-a"), _codex_jwt("acct-off-b")
    bench_until = time.time() + 365 * 86_400
    _setup_pool_home(
        tmp_path,
        monkeypatch,
        [
            _pool_entry(
                "a",
                token_a,
                priority=0,
                model_cooldowns={"gpt-6-luna": bench_until},
                model_cooldown_kinds={"gpt-6-luna": "entitlement"},
            ),
            _pool_entry(
                "b",
                token_b,
                priority=1,
                model_cooldowns={"gpt-6-luna": bench_until},
                model_cooldown_kinds={"gpt-6-luna": "entitlement"},
            ),
        ],
        {},  # live catalog probes return empty -> offline fallback
    )

    discovered = provider_model_ids("openai-codex", force_refresh=True)
    assert isinstance(discovered, CuratedFallbackModels)
    assert "gpt-6-luna" not in discovered
    assert "gpt-6-luna-900k" not in discovered
    non_benched_defaults = [m for m in DEFAULT_CODEX_MODELS if m != "gpt-6-luna"]
    assert non_benched_defaults and all(m in discovered for m in non_benched_defaults)
    # Validation must also reject the universally benched slug and its -900k variant while
    # preserving the ordinary offline allowlist exception for non-benched -900k variants.
    assert validate_requested_model("gpt-6-luna", "openai-codex")["accepted"] is False
    assert validate_requested_model("gpt-6-luna-900k", "openai-codex")["accepted"] is False
    assert validate_requested_model("gpt-5.6-sol-900k", "openai-codex")["accepted"] is True


@pytest.mark.parametrize("ineligible_kwargs", [
    {"last_status": "dead"},
    {"last_status": "exhausted", "last_error_code": 401},
    {
        "last_status": "exhausted",
        "last_error_code": 429,
        "last_error_reason": "usage_limit_reached",
        "last_error_reset_at": time.time() + 600,
    },
])
def test_ineligible_mirrored_primary_excluded_when_healthy_sibling_exists(
    tmp_path, monkeypatch, ineligible_kwargs,
):
    """A singleton providers.openai-codex token that mirrors an ineligible pool row (dead,
    auth-exhausted, or cooling) must be excluded when a healthy same-endpoint sibling exists."""
    token_a, token_b = _codex_jwt("acct-mirror-ineligible"), _codex_jwt("acct-healthy-sibling")
    auth_path, seen = _setup_pool_home(
        tmp_path,
        monkeypatch,
        [
            _pool_entry("a", token_a, priority=0, **ineligible_kwargs),
            _pool_entry("b", token_b, priority=1),
        ],
        {(token_a, CHATGPT): LUNA_MODELS, (token_b, CHATGPT): ASTRA_MODELS},
    )
    auth_doc = json.loads(auth_path.read_text(encoding="utf-8"))
    auth_doc["providers"]["openai-codex"] = {
        "tokens": {"access_token": token_a, "refresh_token": "rt-a"},
        "base_url": CHATGPT,
    }
    auth_path.write_text(json.dumps(auth_doc), encoding="utf-8")

    discovered = provider_model_ids("openai-codex", force_refresh=True)
    assert "gpt-6-luna" not in discovered
    assert "gpt-6.3-astra" in discovered
    assert "gpt-6.4-astra-900k" in discovered
    assert all(tok != token_a for tok, _url in seen)
    assert any(tok == token_b for tok, _url in seen)


def test_extended_context_window_ignores_empty_base_url_on_mismatched_default_route(tmp_path, monkeypatch):
    """A candidate with empty base_url inherits HERMES_CODEX_BASE_URL / _codex_base_url(); if that
    default route differs from the requested base_url, extended_context_window must not use it."""
    token_a = _codex_jwt("acct-default-route")
    _setup_pool_home(
        tmp_path,
        monkeypatch,
        [_pool_entry("a", token_a, priority=0, base_url="")],
        {(token_a, CHATGPT): ASTRA_MODELS, (token_a, OTHER_GATEWAY): ASTRA_MODELS},
    )
    monkeypatch.setenv("HERMES_CODEX_BASE_URL", OTHER_GATEWAY)
    assert service_tiers.extended_context_window("gpt-6.4-astra-900k", provider="openai-codex", base_url=CHATGPT) is None


def test_live_272k_only_allowlisted_base_rejects_900k_variant(tmp_path, monkeypatch):
    """An offline-allowlisted -900k base (gpt-6.3-astra) whose live catalog reports only
    272K context must be rejected as 272K-limited, never accepted via the offline allowlist."""
    token_a = _codex_jwt("acct-live-272k-only")
    live_272k_only = [
        {"slug": "gpt-6.3-astra", "priority": 0, "visibility": "list", "context_window": 272_000, "max_context_window": 272_000},
    ]
    _setup_pool_home(
        tmp_path,
        monkeypatch,
        [_pool_entry("a", token_a, priority=0)],
        {(token_a, CHATGPT): live_272k_only},
    )

    verdict = validate_requested_model("gpt-6.3-astra-900k", "openai-codex")
    assert verdict["accepted"] is False
    assert "272k" in verdict["message"].lower()


def test_authoritative_empty_live_catalog_overwrites_same_fingerprint_cache_sync_and_swr(tmp_path, monkeypatch):
    """An authoritative empty LiveCodexModels result must overwrite a previously populated
    same-fingerprint disk cache entry in both synchronous and SWR background refresh paths."""
    import hermes_cli.models as models_mod
    from tests.waiting import wait_until

    token_a = _codex_jwt("acct-auth-empty-cache")
    bench_until = time.time() + 365 * 86_400
    _setup_pool_home(
        tmp_path,
        monkeypatch,
        [
            _pool_entry(
                "a",
                token_a,
                priority=0,
                model_cooldowns={"gpt-6-luna": bench_until, "gpt-5.6-luna": bench_until},
                model_cooldown_kinds={"gpt-6-luna": "entitlement", "gpt-5.6-luna": "entitlement"},
            ),
        ],
        {(token_a, CHATGPT): LUNA_MODELS},
    )

    fp = models_mod._credential_fingerprint("openai-codex")
    now = time.time()
    models_mod._store_cache_entry("openai-codex", models_mod._cache_entry(fp, ["gpt-6-luna"], now))

    # Synchronous refresh overwrites the populated entry with an authoritative empty row.
    assert models_mod.cached_provider_model_ids("openai-codex", force_refresh=True) == []
    assert models_mod.cached_provider_model_ids("openai-codex") == []

    # Stale same-fingerprint entry triggers SWR refresh that also overwrites it to empty.
    models_mod._store_cache_entry("openai-codex", models_mod._cache_entry(fp, ["gpt-6-luna"], now - 7200))
    stale_read = models_mod.cached_provider_model_ids("openai-codex")
    assert "gpt-6-luna" in stale_read
    wait_until(
        lambda: (
            models_mod._load_provider_models_cache().get("openai-codex", {}).get("models") == []
            and models_mod._load_provider_models_cache().get("openai-codex", {}).get("authoritative_empty") is True
        ),
        timeout=5.0,
        what="SWR refresh to overwrite populated cache with authoritative empty row",
    )
    assert models_mod.cached_provider_model_ids("openai-codex") == []


def test_extended_context_window_does_not_borrow_pool_for_explicit_non_jwt_token(tmp_path, monkeypatch):
    """Passing an explicit non-JWT access_token must return None rather than consulting
    unrelated pool accounts for extended_context_window."""
    token_b = _codex_jwt("acct-pool-astra")
    _setup_pool_home(
        tmp_path,
        monkeypatch,
        [_pool_entry("b", token_b, priority=0)],
        {(token_b, CHATGPT): ASTRA_MODELS},
    )

    assert service_tiers.extended_context_window("gpt-6.4-astra-900k", provider="openai-codex", base_url=CHATGPT) == 872_000
    assert (
        service_tiers.extended_context_window(
            "gpt-6.4-astra-900k",
            provider="openai-codex",
            base_url=CHATGPT,
            access_token="opaque-non-jwt-key",
        )
        is None
    )


@pytest.mark.parametrize("mirrored_cooling_singleton", [False, True])
def test_expired_sibling_does_not_suppress_cooling_account_catalog_fallback(
    tmp_path, monkeypatch, mirrored_cooling_singleton,
):
    """An expired sibling row must not make healthy alternatives appear nonempty and suppress
    catalog discovery on an unexpired quota-cooling account."""
    token_cooling = _codex_jwt("acct-cooling-primary")
    token_expired = _codex_jwt("acct-expired-sibling", exp_offset=-3600)
    auth_path, seen = _setup_pool_home(
        tmp_path,
        monkeypatch,
        [
            _pool_entry(
                "cooling",
                token_cooling,
                priority=0,
                last_status="exhausted",
                last_error_code=429,
                last_error_reason="usage_limit_reached",
                last_error_reset_at=time.time() + 600,
            ),
            _pool_entry("expired", token_expired, priority=1),
        ],
        {(token_cooling, CHATGPT): ASTRA_MODELS, (token_expired, CHATGPT): LUNA_MODELS},
    )
    if mirrored_cooling_singleton:
        auth_doc = json.loads(auth_path.read_text(encoding="utf-8"))
        auth_doc["providers"]["openai-codex"] = {
            "tokens": {"access_token": token_cooling, "refresh_token": "rt-cooling"},
            "base_url": CHATGPT,
        }
        auth_path.write_text(json.dumps(auth_doc), encoding="utf-8")

    discovered = provider_model_ids("openai-codex", force_refresh=True)
    assert "gpt-6.3-astra" in discovered
    assert "gpt-6.4-astra-900k" in discovered
    assert "gpt-6-luna" not in discovered
    assert any(tok == token_cooling for tok, _url in seen)
    assert all(tok != token_expired for tok, _url in seen)


def test_mirrored_auth_exhausted_primary_with_timestamp_falls_back_to_cooling_sibling(
    tmp_path, monkeypatch,
):
    """An unexpired singleton mirrored by a 401-exhausted pool row with a recent
    last_status_at must still be excluded when no healthy sibling exists, so discovery
    queries only the unexpired quota-cooling sibling."""
    token_401 = _codex_jwt("acct-auth-401-primary")
    token_cooling = _codex_jwt("acct-cooling-sibling")
    now = time.time()
    auth_path, seen = _setup_pool_home(
        tmp_path,
        monkeypatch,
        [
            _pool_entry(
                "auth_401",
                token_401,
                priority=0,
                last_status="exhausted",
                last_status_at=now - 30,
                last_error_code=401,
                last_error_reason="unauthorized",
            ),
            _pool_entry(
                "cooling",
                token_cooling,
                priority=1,
                last_status="exhausted",
                last_error_code=429,
                last_error_reason="usage_limit_reached",
                last_error_reset_at=now + 600,
            ),
        ],
        {(token_401, CHATGPT): LUNA_MODELS, (token_cooling, CHATGPT): ASTRA_MODELS},
    )
    auth_doc = json.loads(auth_path.read_text(encoding="utf-8"))
    auth_doc["providers"]["openai-codex"] = {
        "tokens": {"access_token": token_401, "refresh_token": "rt-401"},
        "base_url": CHATGPT,
    }
    auth_path.write_text(json.dumps(auth_doc), encoding="utf-8")

    discovered = provider_model_ids("openai-codex", force_refresh=True)
    assert "gpt-6.3-astra" in discovered
    assert "gpt-6.4-astra-900k" in discovered
    assert "gpt-6-luna" not in discovered
    assert any(tok == token_cooling for tok, _url in seen)
    assert all(tok != token_401 for tok, _url in seen)


def test_nonempty_live_catalog_rejects_universally_benched_base_and_alias(
    tmp_path, monkeypatch,
):
    """When every eligible account benches gpt-6-luna while another model remains live,
    validation must reject both gpt-6-luna and gpt-6-luna-900k instead of soft-accepting
    the benched base, while still accepting the available live model."""
    token_a = _codex_jwt("acct-live-benched-a")
    token_b = _codex_jwt("acct-live-benched-b")
    bench_until = time.time() + 30 * 86400
    _setup_pool_home(
        tmp_path,
        monkeypatch,
        [
            _pool_entry(
                "a",
                token_a,
                priority=0,
                model_cooldowns={"gpt-6-luna": bench_until},
                model_cooldown_kinds={"gpt-6-luna": "entitlement"},
            ),
            _pool_entry(
                "b",
                token_b,
                priority=1,
                model_cooldowns={"gpt-6-luna": bench_until},
                model_cooldown_kinds={"gpt-6-luna": "entitlement"},
            ),
        ],
        {
            (token_a, CHATGPT): LUNA_MODELS,
            (token_b, CHATGPT): ASTRA_MODELS,
        },
    )

    discovered = provider_model_ids("openai-codex", force_refresh=True)
    assert "gpt-6-luna" not in discovered
    assert "gpt-6-luna-900k" not in discovered
    assert "gpt-6.3-astra" in discovered

    benched_base = validate_requested_model("gpt-6-luna", "openai-codex")
    assert benched_base["accepted"] is False
    benched_alias = validate_requested_model("gpt-6-luna-900k", "openai-codex")
    assert benched_alias["accepted"] is False
    available = validate_requested_model("gpt-6.3-astra", "openai-codex")
    assert available["accepted"] is True


def test_mirrored_untimed_quota_exhausted_primary_falls_back_to_timed_cooling_sibling(
    tmp_path, monkeypatch,
):
    """An unexpired singleton mirrored by an untimed 429-exhausted pool row (neither
    last_error_reset_at nor last_status_at) must stay excluded when falling back to
    timed quota-cooling siblings so only the timed cooling sibling is queried."""
    token_untimed = _codex_jwt("acct-untimed-429-primary")
    token_cooling = _codex_jwt("acct-timed-cooling-sibling")
    now = time.time()
    auth_path, seen = _setup_pool_home(
        tmp_path,
        monkeypatch,
        [
            _pool_entry(
                "untimed_429",
                token_untimed,
                priority=0,
                last_status="exhausted",
                last_error_code=429,
                last_error_reason="usage_limit_reached",
            ),
            _pool_entry(
                "cooling",
                token_cooling,
                priority=1,
                last_status="exhausted",
                last_error_code=429,
                last_error_reason="usage_limit_reached",
                last_error_reset_at=now + 600,
            ),
        ],
        {(token_untimed, CHATGPT): LUNA_MODELS, (token_cooling, CHATGPT): ASTRA_MODELS},
    )
    auth_doc = json.loads(auth_path.read_text(encoding="utf-8"))
    auth_doc["providers"]["openai-codex"] = {
        "tokens": {"access_token": token_untimed, "refresh_token": "rt-untimed"},
        "base_url": CHATGPT,
    }
    auth_path.write_text(json.dumps(auth_doc), encoding="utf-8")

    discovered = provider_model_ids("openai-codex", force_refresh=True)
    assert "gpt-6.3-astra" in discovered
    assert "gpt-6.4-astra-900k" in discovered
    assert "gpt-6-luna" not in discovered
    assert any(tok == token_cooling for tok, _url in seen)
    assert all(tok != token_untimed for tok, _url in seen)


def test_setup_flow_unions_and_filters_when_rotated_token_shares_singleton_principal(
    tmp_path, monkeypatch,
):
    """When pool-first auth status returns a different unexpired token for the same principal
    as the singleton (so candidate deduplication retains the singleton token), setup must match
    by route+principal and still use the filtered pool union."""
    from hermes_cli.model_setup_flows import _model_flow_openai_codex

    token_a_singleton = _codex_jwt("acct-rotated-a", exp_offset=7200)
    token_a_pool_rotated = _codex_jwt("acct-rotated-a", exp_offset=86_400)
    assert token_a_singleton != token_a_pool_rotated
    token_b = _codex_jwt("acct-sibling-b", exp_offset=86_400)
    bench_until = time.time() + 1800
    auth_path, _seen = _setup_pool_home(
        tmp_path,
        monkeypatch,
        [
            _pool_entry(
                "a_rotated",
                token_a_pool_rotated,
                priority=0,
                model_cooldowns={"gpt-6-luna": bench_until},
                model_cooldown_kinds={"gpt-6-luna": "entitlement"},
            ),
            _pool_entry("b", token_b, priority=1),
        ],
        {
            (token_a_singleton, CHATGPT): LUNA_MODELS,
            (token_a_pool_rotated, CHATGPT): LUNA_MODELS,
            (token_b, CHATGPT): ASTRA_MODELS,
        },
    )
    store = json.loads(auth_path.read_text(encoding="utf-8"))
    store["providers"]["openai-codex"] = {
        "tokens": {"access_token": token_a_singleton, "refresh_token": "ref-a"},
        "base_url": CHATGPT,
    }
    auth_path.write_text(json.dumps(store), encoding="utf-8")

    monkeypatch.setattr("builtins.input", lambda _prompt="": "1")
    captured: dict[str, list[str]] = {}

    def fake_prompt(models, **_kw):
        captured["models"] = list(models)
        return models[0]

    monkeypatch.setattr("hermes_cli.auth._prompt_model_selection", fake_prompt)
    monkeypatch.setattr("hermes_cli.model_setup_flows._activate_provider_model", lambda *_a, **_kw: None)

    _model_flow_openai_codex({}, current_model="gpt-6.3-astra")

    assert "gpt-6.3-astra" in captured["models"]
    assert "gpt-6.4-astra-900k" in captured["models"]
    assert "gpt-6-luna" not in captured["models"]
    assert "gpt-6-luna-900k" not in captured["models"]


def test_validation_reserves_272k_claim_for_verified_272k_live_metadata(
    tmp_path, monkeypatch,
):
    """Equal-500K and incomplete-metadata live catalog rows without -900k must report that
    eligible catalogs do not advertise extended context, without falsely claiming 272K."""
    token_a, token_b = _codex_jwt("acct-meta-a"), _codex_jwt("acct-meta-b")
    models_a = [
        {"slug": "gpt-6.4-fixed500k", "priority": 0, "visibility": "list", "context_window": 500_000, "max_context_window": 500_000},
        {"slug": "gpt-6.4-incomplete", "priority": 1, "visibility": "list", "context_window": None, "max_context_window": None},
    ]
    models_b = [
        {"slug": "gpt-6.4-272k", "priority": 0, "visibility": "list", "context_window": 272_000, "max_context_window": 272_000},
    ]
    _setup_pool_home(
        tmp_path,
        monkeypatch,
        [_pool_entry("a", token_a, priority=0), _pool_entry("b", token_b, priority=1)],
        {(token_a, CHATGPT): models_a, (token_b, CHATGPT): models_b},
    )

    discovered = provider_model_ids("openai-codex", force_refresh=True)
    assert {"gpt-6.4-fixed500k", "gpt-6.4-incomplete", "gpt-6.4-272k"} <= set(discovered)

    fixed_500k = validate_requested_model("gpt-6.4-fixed500k-900k", "openai-codex")
    assert fixed_500k["accepted"] is False
    assert "do not advertise extended context" in fixed_500k["message"]
    assert "272K" not in fixed_500k["message"]

    incomplete = validate_requested_model("gpt-6.4-incomplete-900k", "openai-codex")
    assert incomplete["accepted"] is False
    assert "do not advertise extended context" in incomplete["message"]
    assert "272K" not in incomplete["message"]

    verified_272k = validate_requested_model("gpt-6.4-272k-900k", "openai-codex")
    assert verified_272k["accepted"] is False
    assert "enforces the standard 272K window" in verified_272k["message"]


def test_switch_model_reports_account_limitation_when_compatible_credential_disappears(
    tmp_path, monkeypatch,
):
    """If validation accepted a recognized Codex variant (e.g. via another account) but no
    eligible live credential on the endpoint confirms support during switch selection, switch_model
    must fail with an account-specific limitation instead of silently retaining an incompatible token."""
    token_a = _codex_jwt("acct-luna-only-switch")
    _setup_pool_home(
        tmp_path,
        monkeypatch,
        [_pool_entry("a", token_a, priority=0)],
        {(token_a, CHATGPT): LUNA_MODELS},
    )
    monkeypatch.setattr(
        "hermes_cli.models_validate.validate_requested_model",
        lambda *_a, **_kw: {"accepted": True, "persist": True, "recognized": True, "message": ""},
    )

    result = switch_model(
        "gpt-6.4-astra-900k",
        current_provider="openai-codex",
        current_model="gpt-6-luna",
        current_base_url=CHATGPT,
        current_api_key=token_a,
        explicit_provider="openai-codex",
    )
    assert result.success is False
    assert "eligible Codex account credential" in result.error_message


def test_offline_forced_refresh_does_not_overwrite_authoritative_empty_cache(
    tmp_path, monkeypatch,
):
    """After an authoritative empty live catalog (all models entitlement-benched) is cached,
    a subsequent forced refresh whose live probes fail and degrade to CuratedFallbackModels
    must keep the authoritative empty cache entry rather than resurrecting offline hints."""
    import hermes_cli.models as models_mod

    token_a = _codex_jwt("acct-auth-empty-offline")
    bench_until = time.time() + 365 * 86_400
    live_catalog = [
        {"slug": "gpt-6-luna", "priority": 0, "visibility": "list", "context_window": 272_000, "max_context_window": 872_000},
    ]
    _setup_pool_home(
        tmp_path,
        monkeypatch,
        [
            _pool_entry(
                "a",
                token_a,
                priority=0,
                model_cooldowns={"gpt-6-luna": bench_until},
                model_cooldown_kinds={"gpt-6-luna": "entitlement"},
            )
        ],
        {(token_a, CHATGPT): live_catalog},
    )

    assert models_mod.cached_provider_model_ids("openai-codex", force_refresh=True) == []
    cache_after_live = models_mod._load_provider_models_cache()
    assert cache_after_live["openai-codex"]["authoritative_empty"] is True
    assert cache_after_live["openai-codex"]["models"] == []

    # Simulate all live probes failing so provider_model_ids degrades to CuratedFallbackModels.
    monkeypatch.setattr("hermes_cli.codex_models._fetch_models_from_api", lambda *_a, **_kw: [])
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "empty-codex-home"))

    # Synchronous forced refresh must keep authoritative empty instead of writing offline hints.
    assert models_mod.cached_provider_model_ids("openai-codex", force_refresh=True) == []
    cache_after_offline = models_mod._load_provider_models_cache()
    assert cache_after_offline["openai-codex"]["authoritative_empty"] is True
    assert cache_after_offline["openai-codex"]["models"] == []
    assert not cache_after_offline["openai-codex"].get("fallback")

    # _live_result_entry (used by both sync and SWR paths) preserves fresh authoritative empty
    # inside TTL, and permits fallback replacement once the authoritative-empty TTL expires.
    fp = models_mod._credential_fingerprint("openai-codex")
    degraded = models_mod.provider_model_ids("openai-codex", force_refresh=True)
    assert degraded  # offline hints still exist for non-benched slugs
    existing = cache_after_offline["openai-codex"]
    assert models_mod._live_result_entry(fp, degraded, existing, at=existing["at"] + 1) is None
    expired_replacement = models_mod._live_result_entry(
        fp, degraded, existing, at=existing["at"] + models_mod._PROVIDER_MODELS_CACHE_TTL + 1
    )
    assert expired_replacement is not None and expired_replacement.get("fallback") is True


def test_http_503_catalog_probe_is_not_treated_as_authoritative_incompatibility(
    tmp_path, monkeypatch,
):
    """A transient HTTP 503 catalog failure must degrade discovery to CuratedFallbackModels
    (never authoritative empty) and must not make switch reconciliation reject an offline-allowlisted variant."""
    from hermes_cli.models_catalog_static import CuratedFallbackModels

    token_a, token_b = _codex_jwt("acct-503-a"), _codex_jwt("acct-503-b")
    _setup_pool_home(
        tmp_path,
        monkeypatch,
        [_pool_entry("a", token_a, priority=0), _pool_entry("b", token_b, priority=1)],
        {},
    )
    monkeypatch.setitem(
        sys.modules,
        "httpx",
        SimpleNamespace(get=lambda *_a, **_kw: SimpleNamespace(status_code=503, json=lambda: {"error": "down"})),
    )

    pool_models = provider_model_ids("openai-codex", force_refresh=True)
    assert isinstance(pool_models, CuratedFallbackModels) and pool_models

    result = switch_model(
        "gpt-6-luna-900k",
        current_provider="openai-codex",
        current_model="gpt-6-luna",
        current_base_url=CHATGPT,
        current_api_key=token_a,
        explicit_provider="openai-codex",
    )
    assert result.success is True
    assert result.new_model == "gpt-6-luna-900k"


@pytest.mark.parametrize(
    "payload",
    [
        {"models": [{"bad": 1}]},
        {"unexpected": []},
        {"models": []},
    ],
)
def test_malformed_200_catalog_responses_are_not_treated_as_authoritative_incompatibility(
    tmp_path, monkeypatch, payload,
):
    """HTTP 200 responses with malformed or unusable catalog payloads must degrade to
    CuratedFallbackModels rather than authoritative empty, preserving offline-allowlisted switching."""
    from hermes_cli.models_catalog_static import CuratedFallbackModels

    token_a = _codex_jwt("acct-malformed")
    _setup_pool_home(tmp_path, monkeypatch, [_pool_entry("a", token_a, priority=0)], {})
    monkeypatch.setitem(
        sys.modules,
        "httpx",
        SimpleNamespace(get=lambda *_a, **_kw: SimpleNamespace(status_code=200, json=lambda: payload)),
    )

    pool_models = provider_model_ids("openai-codex", force_refresh=True)
    assert isinstance(pool_models, CuratedFallbackModels) and pool_models

    result = switch_model(
        "gpt-6-luna-900k",
        current_provider="openai-codex",
        current_model="gpt-6-luna",
        current_base_url=CHATGPT,
        current_api_key=token_a,
        explicit_provider="openai-codex",
    )
    assert result.success is True
    assert result.new_model == "gpt-6-luna-900k"


@pytest.mark.parametrize(
    "catalog_rows",
    [
        [{"slug": "gpt-6-hidden", "priority": 0, "visibility": "hide"}],
        [{"slug": "gpt-image-1", "priority": 0, "visibility": "list"}],
    ],
)
def test_successfully_fetched_catalog_emptied_by_filtering_is_authoritative_empty(
    tmp_path, monkeypatch, catalog_rows,
):
    """A real HTTP 200 catalog with valid slugs that becomes empty after visibility or generation
    filtering must remain authoritative empty across discovery and switch reconciliation."""
    from hermes_cli.codex_models import get_codex_model_ids
    from hermes_cli.models_catalog_static import CuratedFallbackModels

    token_a = _codex_jwt("acct-filtered-empty")
    _setup_pool_home(
        tmp_path,
        monkeypatch,
        [_pool_entry("a", token_a, priority=0)],
        {(token_a, CHATGPT): catalog_rows},
    )

    single = get_codex_model_ids(access_token=token_a, base_url=CHATGPT)
    assert single == [] and not isinstance(single, CuratedFallbackModels)
    pooled = provider_model_ids("openai-codex", force_refresh=True)
    assert pooled == [] and not isinstance(pooled, CuratedFallbackModels)

    # Even if validation were bypassed, reconciliation must treat the filtered-empty live catalog
    # as affirmative proof that the credential does not support the target model.
    monkeypatch.setattr(
        "hermes_cli.models_validate.validate_requested_model",
        lambda *_a, **_kw: {"accepted": True, "persist": True, "recognized": True, "message": ""},
    )
    result = switch_model(
        "gpt-6-luna-900k",
        current_provider="openai-codex",
        current_model="gpt-6-luna",
        current_base_url=CHATGPT,
        current_api_key=token_a,
        explicit_provider="openai-codex",
    )
    assert result.success is False
    assert "eligible Codex account credential" in result.error_message


def test_mixed_base_and_exact_variant_entitlement_benches_reject_variant_offline_while_keeping_base(
    tmp_path, monkeypatch,
):
    """When account A benches a base model (gpt-5.6-sol) and account B benches its extended variant
    (gpt-5.6-sol-900k), neither account can serve the extended variant while B still serves the base.
    Offline fallback and validation must reject the variant and allow the base."""
    from hermes_cli.models_catalog_static import CuratedFallbackModels
    from hermes_cli.models_validate import validate_requested_model

    token_a = _codex_jwt("acct-mixed-bench-a")
    token_b = _codex_jwt("acct-mixed-bench-b")
    _setup_pool_home(
        tmp_path,
        monkeypatch,
        [
            {
                **_pool_entry("a", token_a, priority=0),
                "model_cooldowns": {"gpt-5.6-sol": time.time() + 3600},
                "model_cooldown_kinds": {"gpt-5.6-sol": "entitlement"},
            },
            {
                **_pool_entry("b", token_b, priority=1),
                "model_cooldowns": {"gpt-5.6-sol-900k": time.time() + 3600},
                "model_cooldown_kinds": {"gpt-5.6-sol-900k": "entitlement"},
            },
        ],
        {},
    )
    fake_503 = lambda *_a, **_kw: SimpleNamespace(status_code=503, json=dict)
    monkeypatch.setitem(sys.modules, "httpx", SimpleNamespace(get=fake_503))
    monkeypatch.setattr("agent.model_metadata.model_metadata_http", SimpleNamespace(get=fake_503))

    fallback = provider_model_ids("openai-codex", force_refresh=True)
    assert isinstance(fallback, CuratedFallbackModels)
    assert "gpt-5.6-sol" in fallback
    assert "gpt-5.6-sol-900k" not in fallback
    assert getattr(fallback, "benched_models", frozenset()) == frozenset({"gpt-5.6-sol-900k"})

    variant_verdict = validate_requested_model("gpt-5.6-sol-900k", provider="openai-codex")
    assert variant_verdict["accepted"] is False
    assert "entitlement-benched" in variant_verdict["message"]

    base_verdict = validate_requested_model("gpt-5.6-sol", provider="openai-codex")
    assert base_verdict["accepted"] is True


@pytest.mark.parametrize("mid_probe_result", ["populated", "authoritative_empty"])
def test_swr_refresh_discards_stale_catalog_when_fingerprint_changes_mid_probe(
    tmp_path, monkeypatch, mid_probe_result,
):
    """If Codex pool membership changes while a background SWR refresh is probing, the stale
    populated or authoritative-empty result must be discarded instead of stored under the new fingerprint."""
    import hermes_cli.models as models_mod

    token_a = _codex_jwt("acct-swr-race-a")
    token_b = _codex_jwt("acct-swr-race-b")
    old_rows = (
        LUNA_MODELS
        if mid_probe_result == "populated"
        else [{"slug": "gpt-6-hidden", "priority": 0, "visibility": "hide"}]
    )
    auth_path, _ = _setup_pool_home(
        tmp_path,
        monkeypatch,
        [_pool_entry("a", token_a, priority=0)],
        {(token_a, CHATGPT): old_rows, (token_b, CHATGPT): ASTRA_MODELS},
    )
    fp_before = models_mod._credential_fingerprint("openai-codex")
    mutated = {"done": False}

    def _racing_get(url, headers=None, **_kw):
        bearer = (headers or {}).get("Authorization", "").removeprefix("Bearer ").strip()
        if bearer == token_a and not mutated["done"]:
            mutated["done"] = True
            auth_data = json.loads(auth_path.read_text(encoding="utf-8"))
            auth_data["credential_pool"]["openai-codex"].append(_pool_entry("b", token_b, priority=1))
            auth_path.write_text(json.dumps(auth_data), encoding="utf-8")
        rows = old_rows if bearer == token_a else ASTRA_MODELS
        return SimpleNamespace(status_code=200, json=lambda r=rows: {"models": r})

    monkeypatch.setitem(sys.modules, "httpx", SimpleNamespace(get=_racing_get))
    monkeypatch.setattr("agent.model_metadata.model_metadata_http", SimpleNamespace(get=_racing_get))

    class _InlineThread:
        def __init__(self, target=None, **_kw):
            self._target = target

        def start(self):
            assert callable(self._target)
            self._target()

    with models_mod._swr_refresh_lock:
        models_mod._swr_refresh_inflight.clear()
    monkeypatch.setattr(models_mod.threading, "Thread", _InlineThread)

    models_mod._spawn_swr_refresh("openai-codex")
    fp_after = models_mod._credential_fingerprint("openai-codex")
    assert fp_after != fp_before

    disk = models_mod._load_provider_models_cache()
    assert disk.get("openai-codex") is None

    # Subsequent read under the new fingerprint fetches the updated pool catalog cleanly.
    fresh = models_mod.cached_provider_model_ids("openai-codex")
    assert "gpt-6.4-astra" in fresh
    assert "gpt-6.4-astra-900k" in fresh
    disk_after = models_mod._load_provider_models_cache()
    assert disk_after["openai-codex"]["fp"] == fp_after
    assert disk_after["openai-codex"].get("authoritative_empty") is not True
