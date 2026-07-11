import argparse
import json
from types import SimpleNamespace

import pytest

from hermes_cli import plugins_cmd


def _args(**kwargs):
    defaults = {
        "enabled": False,
        "user": False,
        "no_bundled": False,
        "plain": False,
        "json": False,
        "check": False,
    }
    defaults.update(kwargs)
    return argparse.Namespace(**defaults)


def _runtime(name, error=None, key=None):
    return {
        "name": name,
        "key": key or name,
        "kind": "tool",
        "version": "1.0.0",
        "description": "d",
        "source": "git",
        "enabled": error is None,
        "tools": 0,
        "hooks": 0,
        "middleware": 0,
        "commands": 0,
        "error": error,
    }


def test_filter_plugin_entries_enabled_only():
    entries = [
        ("disk-cleanup", "2.0.0", "Bundled", "bundled", None, "disk-cleanup"),
        ("web-search-plus", "2.2.0", "Search", "git", None, "web-search-plus"),
        ("old-plugin", "1.0.0", "Old", "user", None, "old-plugin"),
    ]

    filtered = plugins_cmd._filter_plugin_entries(
        entries,
        _args(enabled=True),
        enabled={"disk-cleanup", "web-search-plus"},
        disabled={"old-plugin"},
    )

    assert [entry[0] for entry in filtered] == ["disk-cleanup", "web-search-plus"]


def test_filter_plugin_entries_no_bundled():
    entries = [
        ("disk-cleanup", "2.0.0", "Bundled", "bundled", None, "disk-cleanup"),
        ("drawthings-grpc", "0.3.0", "Draw Things", "user", None, "drawthings-grpc"),
        ("web-search-plus", "2.2.0", "Search", "git", None, "web-search-plus"),
    ]

    filtered = plugins_cmd._filter_plugin_entries(
        entries,
        _args(no_bundled=True),
        enabled=set(),
        disabled=set(),
    )

    assert [entry[0] for entry in filtered] == ["drawthings-grpc", "web-search-plus"]


def test_cmd_list_plain_compact_output(monkeypatch, capsys):
    entries = [
        ("disk-cleanup", "2.0.0", "Bundled", "bundled", None, "disk-cleanup"),
        ("web-search-plus", "2.2.0", "Search", "git", None, "web-search-plus"),
    ]
    monkeypatch.setattr(plugins_cmd, "_discover_all_plugins", lambda: entries)
    monkeypatch.setattr(plugins_cmd, "_get_enabled_set", lambda: {"web-search-plus"})
    monkeypatch.setattr(plugins_cmd, "_get_disabled_set", lambda: set())

    plugins_cmd.cmd_list(_args(plain=True, no_bundled=True))

    out = capsys.readouterr().out
    assert "web-search-plus" in out
    assert "enabled" in out
    assert "disk-cleanup" not in out
    assert "Search" not in out  # plain mode stays compact, no descriptions


def test_cmd_list_json_output(monkeypatch, capsys):
    entries = [("web-search-plus", "2.2.0", "Search", "git", None, "web-search-plus")]
    monkeypatch.setattr(plugins_cmd, "_discover_all_plugins", lambda: entries)
    monkeypatch.setattr(plugins_cmd, "_get_enabled_set", lambda: {"web-search-plus"})
    monkeypatch.setattr(plugins_cmd, "_get_disabled_set", lambda: set())
    monkeypatch.setattr(
        plugins_cmd,
        "_runtime_plugin_map",
        lambda: {"web-search-plus": _runtime("web-search-plus")},
    )

    plugins_cmd.cmd_list(_args(json=True, check=True))

    payload = json.loads(capsys.readouterr().out)
    assert len(payload) == 1
    obj = payload[0]
    # original five keys preserved (backward compat)
    assert obj["name"] == "web-search-plus"
    assert obj["status"] == "enabled"
    assert obj["version"] == "2.2.0"
    assert obj["description"] == "Search"
    assert obj["source"] == "git"
    # added runtime fields (present under --check)
    assert obj["error"] is None
    assert obj["enabled"] is True


def test_discover_all_plugins_includes_entrypoint_plugins(monkeypatch, tmp_path):
    bundled_dir = tmp_path / "bundled"
    user_dir = tmp_path / "user"
    bundled_dir.mkdir()
    user_dir.mkdir()

    dist = SimpleNamespace(
        version="0.1.0",
        metadata={"Summary": "Karpathy-style LLM Wikis for Hermes"},
    )
    entry_point = SimpleNamespace(
        name="wiki",
        value="adapters.hermes.cli_plugin",
        group="hermes_agent.plugins",
        dist=dist,
    )

    monkeypatch.setattr(plugins_cmd, "_plugins_dir", lambda: user_dir)
    monkeypatch.setattr(
        "hermes_cli.plugins.get_bundled_plugins_dir",
        lambda: bundled_dir,
    )
    monkeypatch.setattr(
        plugins_cmd.importlib.metadata,
        "entry_points",
        lambda: [entry_point],
    )

    entries = plugins_cmd._discover_all_plugins()

    assert entries == [
        (
            "wiki",
            "0.1.0",
            "Karpathy-style LLM Wikis for Hermes",
            "entrypoint",
            "adapters.hermes.cli_plugin",
            "wiki",
        )
    ]


def test_cmd_list_json_output_includes_entrypoint_source(monkeypatch, capsys):
    entries = [
        (
            "wiki",
            "0.1.0",
            "Karpathy-style LLM Wikis for Hermes",
            "entrypoint",
            "adapters.hermes.cli_plugin",
            "wiki",
        )
    ]
    monkeypatch.setattr(plugins_cmd, "_discover_all_plugins", lambda: entries)
    monkeypatch.setattr(plugins_cmd, "_get_enabled_set", lambda: {"wiki"})
    monkeypatch.setattr(plugins_cmd, "_get_disabled_set", lambda: set())
    monkeypatch.setattr(
        plugins_cmd,
        "_runtime_plugin_map",
        lambda: {"wiki": _runtime("wiki")},
    )

    plugins_cmd.cmd_list(_args(json=True))

    payload = json.loads(capsys.readouterr().out)
    assert len(payload) == 1
    obj = payload[0]
    assert obj["name"] == "wiki"
    assert obj["status"] == "enabled"
    assert obj["version"] == "0.1.0"
    assert obj["description"] == "Karpathy-style LLM Wikis for Hermes"
    assert obj["source"] == "entrypoint"


# --- runtime error field + --check exit-code contract ---


def _wire(monkeypatch, entries, enabled, runtime):
    monkeypatch.setattr(plugins_cmd, "_discover_all_plugins", lambda: entries)
    monkeypatch.setattr(plugins_cmd, "_get_enabled_set", lambda: enabled)
    monkeypatch.setattr(plugins_cmd, "_get_disabled_set", lambda: set())
    monkeypatch.setattr(plugins_cmd, "_runtime_plugin_map", lambda: runtime)


def test_cmd_list_json_output_includes_error_field(monkeypatch, capsys):
    # Runtime fields (error/enabled) appear only under --check, which opts into
    # the in-process plugin load. Bare --json stays a pure FS scan.
    entries = [("web-search-plus", "2.2.0", "Search", "git", None, "web-search-plus")]
    _wire(
        monkeypatch,
        entries,
        {"web-search-plus"},
        {"web-search-plus": _runtime("web-search-plus")},
    )

    plugins_cmd.cmd_list(_args(json=True, check=True))
    obj = json.loads(capsys.readouterr().out)[0]
    assert obj["error"] is None
    assert obj["enabled"] is True
    for k in ("name", "status", "version", "description", "source"):
        assert k in obj


def test_cmd_list_json_bare_is_pure_fs_scan(monkeypatch, capsys):
    # Regression guard for the "glass" contract: bare --json must NOT load
    # plugins (no register() side effects) and must NOT carry runtime keys —
    # byte-compatible with the pre-feature five-key output.
    entries = [("web-search-plus", "2.2.0", "Search", "git", None, "web-search-plus")]
    loaded = {"n": 0}

    def _boom():
        loaded["n"] += 1
        return {"web-search-plus": _runtime("web-search-plus")}

    monkeypatch.setattr(plugins_cmd, "_discover_all_plugins", lambda: entries)
    monkeypatch.setattr(plugins_cmd, "_get_enabled_set", lambda: {"web-search-plus"})
    monkeypatch.setattr(plugins_cmd, "_get_disabled_set", lambda: set())
    monkeypatch.setattr(plugins_cmd, "_runtime_plugin_map", _boom)

    plugins_cmd.cmd_list(_args(json=True))
    obj = json.loads(capsys.readouterr().out)[0]
    assert loaded["n"] == 0  # runtime map never consulted → no register() run
    assert sorted(obj.keys()) == ["description", "name", "source", "status", "version"]


def test_cmd_list_bare_json_ignores_broken_enabled_plugin(monkeypatch, capsys):
    # Bare --json never fails, even if an enabled plugin is broken — the gate
    # is opt-in via --check only. (R1 coverage.)
    entries = [("broken", "1.0.0", "d", "git", None, "broken")]
    _wire(monkeypatch, entries, {"broken"}, {"broken": _runtime("broken", "boom")})
    plugins_cmd.cmd_list(_args(json=True))  # must NOT raise SystemExit
    obj = json.loads(capsys.readouterr().out)[0]
    assert "error" not in obj  # no runtime load without --check


def test_cmd_list_check_exits_nonzero_on_plugin_error(monkeypatch, capsys):
    entries = [("broken", "1.0.0", "d", "git", None, "broken")]
    _wire(monkeypatch, entries, {"broken"}, {"broken": _runtime("broken", "boom")})
    with pytest.raises(SystemExit) as exc:
        plugins_cmd.cmd_list(_args(json=True, check=True))
    assert exc.value.code == 1


def test_cmd_list_check_exits_zero_when_all_healthy(monkeypatch, capsys):
    entries = [("ok", "1.0.0", "d", "git", None, "ok")]
    _wire(monkeypatch, entries, {"ok"}, {"ok": _runtime("ok")})
    assert plugins_cmd.cmd_list(_args(json=True, check=True)) is None


def test_cmd_list_check_ignores_error_on_disabled_plugin(monkeypatch, capsys):
    # a broken plugin that is NOT config-enabled must not trip --check
    entries = [("broken", "1.0.0", "d", "git", None, "broken")]
    _wire(monkeypatch, entries, set(), {"broken": _runtime("broken", "boom")})
    assert plugins_cmd.cmd_list(_args(json=True, check=True)) is None


def test_cmd_list_json_backward_compat_fields(monkeypatch, capsys):
    entries = [("ok", "1.0.0", "desc", "git", None, "ok")]
    _wire(monkeypatch, entries, {"ok"}, {"ok": _runtime("ok")})
    plugins_cmd.cmd_list(_args(json=True))
    obj = json.loads(capsys.readouterr().out)[0]
    assert {"name", "status", "version", "description", "source"}.issubset(obj)
