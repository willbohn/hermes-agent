"""Regression for #171115: config migration must not discover/import plugins, plugin-only
saved toolset lists must still migrate via cached/recorded plugin keys, and override consent
checks + timeout abandonment must synchronize cleanly without holding
``replacement_coordinator._lock`` across ``load_config()``.
"""

import json
import threading

import hermes_yaml as yaml


def _write_probe_plugin(tmp_path):
    plugin = tmp_path / "plugins" / "probe"
    plugin.mkdir(parents=True)
    (plugin / "plugin.yaml").write_text("name: probe\nversion: '1.0.0'\n", encoding="utf-8")
    (plugin / "__init__.py").write_text(
        "from pathlib import Path\nPath(__file__).with_name('imported').touch()\n",
        encoding="utf-8",
    )
    return plugin


def test_saved_toolsets_migrate_without_importing_plugins(tmp_path, monkeypatch):
    from hermes_cli.config import migrate_config
    from hermes_cli.config_defaults import DEFAULT_CONFIG

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    plugin = _write_probe_plugin(tmp_path)
    path = tmp_path / "config.yaml"
    path.write_text(
        "_config_version: 33\n"
        "plugins: {enabled: [probe]}\n"
        "platform_toolsets:\n"
        "  cli: [file, unregistered_probe]\n"
        "  homeassistant: [hermes-homeassistant]\n",
        encoding="utf-8",
    )

    migrate_config(interactive=False, quiet=True)

    migrated = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert migrated["_config_version"] == DEFAULT_CONFIG["_config_version"]
    assert migrated["platform_toolsets"]["cli"] == ["connections", "file", "unregistered_probe"]
    assert not (plugin / "imported").exists()


def test_plugin_only_saved_toolsets_migrate_via_cached_keys_without_importing_plugins(tmp_path, monkeypatch):
    from hermes_cli.config import migrate_config
    from hermes_cli.config_defaults import DEFAULT_CONFIG
    from hermes_cli.config_migrations import plan_migrations

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    plugin = _write_probe_plugin(tmp_path)
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True)
    (cache_dir / "plugin_toolset_keys.json").write_text(
        json.dumps({"toolset_keys": ["probe_tools"]}),
        encoding="utf-8",
    )
    path = tmp_path / "config.yaml"
    path.write_text(
        "_config_version: 44\n"
        "plugins: {enabled: [probe]}\n"
        "platform_toolsets:\n"
        "  cli: [probe_tools]\n",
        encoding="utf-8",
    )

    # plan_migrations() remains pure: recognizes known_plugin_toolsets from config without disk reads/discovery.
    planned = plan_migrations(
        {
            "_config_version": 44,
            "platform_toolsets": {"cli": ["probe_tools"]},
            "known_plugin_toolsets": {"cli": ["probe_tools"]},
        },
        current_ver=44,
    )
    assert planned.document["platform_toolsets"]["cli"] == ["connections", "probe_tools"]
    assert not (plugin / "imported").exists()

    # Cold migrate_config() uses cached plugin_toolset_keys.json without starting plugin discovery.
    migrate_config(interactive=False, quiet=True)

    migrated = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert migrated["_config_version"] == DEFAULT_CONFIG["_config_version"]
    assert migrated["platform_toolsets"]["cli"] == ["connections", "probe_tools"]
    assert not (plugin / "imported").exists()


def _assert_not_holding_replacement_lock(monkeypatch, run_fn, *, on_blocked=None):
    import hermes_cli.config as cfg_mod
    from registration_lifecycle import replacement_coordinator

    real_load = cfg_mod.load_config
    entered = threading.Event()
    release = threading.Event()
    acquired = threading.Event()
    box: dict[str, object] = {}

    def slow_load_config(*args, **kwargs):
        entered.set()
        assert release.wait(timeout=5.0), "load_config() blocked on replacement lock"
        return real_load(*args, **kwargs)

    monkeypatch.setattr(cfg_mod, "load_config", slow_load_config)

    def worker():
        try:
            box["result"] = run_fn()
        except BaseException as exc:
            box["error"] = exc

    def contender():
        with replacement_coordinator.transaction():
            acquired.set()

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    assert entered.wait(timeout=5.0)
    c = threading.Thread(target=contender, daemon=True)
    c.start()
    try:
        assert acquired.wait(timeout=2.0), "replacement_coordinator lock held during load_config()"
        if on_blocked is not None:
            on_blocked()
    finally:
        release.set()
        t.join(timeout=5.0)
        c.join(timeout=5.0)
    assert not t.is_alive(), "worker thread did not terminate"
    assert not c.is_alive(), "contender thread did not terminate"
    assert "error" not in box, f"unexpected error: {box.get('error')!r}"
    return box.get("result")


def test_track_tool_override_policy_runs_outside_replacement_lock(tmp_path, monkeypatch):
    from hermes_cli.plugins import PluginManager, PluginManifest

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(
        "plugins:\n  entries:\n    probe:\n      allow_tool_override: true\n",
        encoding="utf-8",
    )
    manifest = PluginManifest(name="probe", version="1.0.0", source="user", key="probe")
    mgr = PluginManager()
    try:
        _assert_not_holding_replacement_lock(
            monkeypatch,
            lambda: mgr._track_tool_override_policy(manifest, "hermes_plugin_probe_171115"),
        )
    finally:
        mgr.unload(manifest)


def test_register_tool_override_runs_outside_replacement_lock_and_respects_abandon(tmp_path, monkeypatch):
    from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest
    from tools.registry import registry

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(
        "plugins:\n  entries:\n    probe:\n      allow_tool_override: true\n",
        encoding="utf-8",
    )
    manifest = PluginManifest(name="probe", version="1.0.0", source="user", key="probe")
    mgr = PluginManager()
    ctx = PluginContext(manifest, mgr)
    tool_name = "probe_abandoned_override_171115"
    try:
        res = _assert_not_holding_replacement_lock(
            monkeypatch,
            lambda: ctx.register_tool(tool_name, "probe", {}, lambda _a: {}, override=True),
            on_blocked=ctx._abandon_load,
        )
        assert res is None
        assert registry.get_entry(tool_name, scope=mgr.scope_key) is None
    finally:
        mgr.unload(manifest)


def test_abandon_load_synchronizes_with_in_flight_register_tool_before_cleanup_snapshot(tmp_path, monkeypatch):
    from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest
    from registration_lifecycle import replacement_coordinator
    from tools.registry import registry

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    manifest = PluginManifest(name="probe", version="1.0.0", source="user", key="probe")
    mgr = PluginManager()
    ctx = PluginContext(manifest, mgr)
    tool_name = "probe_inflight_abandon_171115"

    real_register = registry.register
    in_register = threading.Event()
    release_register = threading.Event()
    abandoned_done = threading.Event()
    box: dict[str, object] = {}

    def paused_register(*args, **kwargs):
        result = real_register(*args, **kwargs)
        if kwargs.get("name") == tool_name:
            in_register.set()
            assert release_register.wait(timeout=5.0), "worker stayed paused in registry.register"
        return result

    monkeypatch.setattr(registry, "register", paused_register)

    def worker():
        try:
            box["handle"] = ctx.register_tool(tool_name, "probe", {}, lambda _a: {})
        except BaseException as exc:
            box["worker_error"] = exc

    def timeout_cleanup():
        try:
            ctx._abandon_load()
            abandoned_done.set()
            with replacement_coordinator.transaction():
                owned = [r for r in mgr._registration_order if r.plugin_key == "probe"]
            mgr._dispose_registrations(owned)
            mgr._forget_registrations(owned)
        except BaseException as exc:
            box["cleanup_error"] = exc

    w = threading.Thread(target=worker, daemon=True)
    c = threading.Thread(target=timeout_cleanup, daemon=True)
    try:
        w.start()
        assert in_register.wait(timeout=5.0)
        c.start()
        # _abandon_load() must wait until the in-flight register_tool() transaction finishes tracking.
        assert not abandoned_done.wait(timeout=0.15)
        release_register.set()
        w.join(timeout=5.0)
        c.join(timeout=5.0)
        assert not w.is_alive(), "worker thread did not terminate"
        assert not c.is_alive(), "cleanup thread did not terminate"
        assert "worker_error" not in box, f"worker error: {box.get('worker_error')!r}"
        assert "cleanup_error" not in box, f"cleanup error: {box.get('cleanup_error')!r}"
        assert registry.get_entry(tool_name, scope=mgr.scope_key) is None
    finally:
        release_register.set()
        mgr.unload(manifest)
