"""Terminal commands request edits through the model’s normal turn."""
from __future__ import annotations

import io
import json
import threading

import pytest
from rich.console import Console

from fakes import FakeResponses, say
from freehand import session, ui
from freehand.runtime import agent as runtime
from test_compaction import history, prune


def terminal(cwd, **settings):
    for key, value in settings.items():
        session.save_setting(key, value)
    h = session.create(cwd, interactive=True)
    output = io.StringIO()
    return ui.Interactive(h, cwd, console=Console(file=output, width=140)), output


def test_manual_compaction_with_auto_off(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-key")
    srv = FakeResponses([prune, [say("Trimmed older detail.")]])
    try:
        app, output = terminal(tmp_path, api_base=srv.url, context_window=100_000,
                               compaction={"enabled": False, "keep_recent_tokens": 200, "threshold_tokens": 90_000})
        # An edit from /context must be used even though the terminal did not load it yet.
        original = history()
        runtime.write_json(app.dir / "transcript.json", {"items": original})
        assert "/compact" in app.menu_commands() and "/autocompact" in app.menu_commands()
        app.handle("/compact")
        app.worker.join(5)
        assert not app.busy
        assert len(srv.requests) == 2 and srv.requests[0]["tools"]
        assert "The user requested /compact" in str(srv.requests[0]["input"])
        active = json.loads((app.dir / "transcript.json").read_text())["items"]
        assert active[:2] == [original[0], original[2]]
        archive, = app.agent.out_dir.glob("compaction-*.json")
        assert json.loads(archive.read_text())["items"][:len(original)] == original
        assert not session.read_settings()["compaction"]["enabled"]
        assert not app.agent.cfg["compaction"]["enabled"]
        assert "The model edited its own context" in output.getvalue()
        assert "tokens (-" in output.getvalue()
    finally:
        srv.close()


def test_manual_compact_keeps_normal_prompt_and_tool_list(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-key")
    srv = FakeResponses([[say("Ordinary reply")], [say("No edit needed")]])
    try:
        app, _ = terminal(tmp_path, api_base=srv.url, subagents=True)
        assert app.agent.submit("Test existing context", []) == ("replied", "Ordinary reply")
        app.handle("/compact")
        app.worker.join(5)
        assert len(srv.requests) == 2
        normal, compact = srv.requests
        assert any(tool["name"] == "spawn_agent" for tool in normal["tools"])
        for key in ("instructions", "tools", "prompt_cache_key"):
            assert normal.get(key) == compact.get(key)
    finally:
        srv.close()


def test_compact_empty_session_then_cancel_busy_compaction(tmp_path, monkeypatch):
    app, output = terminal(tmp_path)
    app.handle("/compact")
    app.worker.join(5)
    assert "There is no context to compact yet." in output.getvalue()
    assert not app.busy

    started = threading.Event()

    def compact():
        started.set()
        assert app.agent._cancel.wait(5)
        app.agent._check_cancel()

    monkeypatch.setattr(app.agent, "compact_now", compact)
    app.handle("/compact")
    assert started.wait(5)
    try:
        app.handle("/autocompact on")
        assert app.prefill == "/autocompact on"
        assert "compaction" not in session.read_settings()
    finally:
        app.interrupt()
        app.worker.join(5)
    assert not app.busy
    assert "Context compaction cancelled" in output.getvalue()


def test_autocompact_reports_effective_values_and_saves(tmp_path):
    overrides = {"openai-responses/not-current": {"keep_recent_tokens": 10}}
    app, output = terminal(tmp_path, context_window=100_000, compaction={"model_overrides": overrides})
    app.handle("/autocompact")
    assert "Auto-compaction: off" in output.getvalue()
    for arg in ("on", "threshold 75000", "reserve 30000", "keep 1000"):
        app.handle(f"/autocompact {arg}")
    expected = {"enabled": True, "threshold_tokens": 75_000, "reserve_tokens": 30_000,
                "keep_recent_tokens": 1000, "model_overrides": overrides}
    assert "effective threshold: 70,000 tokens" in output.getvalue()
    for arg in ("threshold 0", "keep -1", "reserve NaN", "toggle"):
        app.handle(f"/autocompact {arg}")
    assert app.agent.cfg["compaction"] == expected
    assert json.loads((app.dir / "config.json").read_text())["compaction"] == expected
    assert session.new_config(tmp_path, interactive=True)["compaction"] == expected
    app.handle("/autocompact threshold auto")
    app.handle("/autocompact off")
    assert session.read_settings()["compaction"] == {**expected, "threshold_tokens": None, "enabled": False}


def test_autocompact_numeric_shortcut_enables_and_sets_threshold(tmp_path):
    app, output = terminal(tmp_path, context_window=100_000)
    original = app.agent.cfg["compaction"]
    app.handle("/autocompact 50000")
    assert app.agent.cfg["compaction"] == {**original, "enabled": True, "threshold_tokens": 50_000}
    assert session.read_settings()["compaction"] == app.agent.cfg["compaction"]
    assert "Auto-compaction: on · effective threshold: 50,000 tokens" in output.getvalue()


def test_manual_compaction_does_not_run_while_another_process_holds_the_session(tmp_path):
    if runtime.fcntl is None:
        pytest.skip("session locking needs flock")
    app, output = terminal(tmp_path)
    with app.agent._session_lock():
        app.handle("/compact")
        app.worker.join(5)
    assert not app.busy
    assert "already running in another Freehand process" in output.getvalue()
