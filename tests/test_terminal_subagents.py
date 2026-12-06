"""Terminal worker preferences apply to the current session and new sessions."""
import json

from freehand import session
from test_terminal_compaction import terminal


def test_terminal_subagent_preferences(tmp_path):
    app, output = terminal(tmp_path)
    assert "/subagents" in app.menu_commands()
    app.handle("/subagents")
    assert "Subagents: off · concurrent worker limit: 4" in output.getvalue()
    app.handle("/subagents limit 2")
    assert app.agent.cfg["subagents"] is False
    app.handle("/subagents on")
    for cfg in (app.agent.cfg, json.loads((app.dir / "config.json").read_text()),
                session.new_config(tmp_path, interactive=True)):
        assert cfg["subagents"] is True and cfg["max_subagent_threads"] == 2
    app.handle("/subagents off")
    assert session.read_settings()["subagents"] is False
    assert "Subagents: off · concurrent worker limit: 2" in output.getvalue()


def test_invalid_subagent_limit_preserves_settings(tmp_path):
    app, output = terminal(tmp_path, max_subagent_threads=3)
    before = session.read_settings(), (app.dir / "config.json").read_bytes()
    for value in ("0", "-2", "1.5", "three", "", "2 extra"):
        app.handle(f"/subagents limit {value}")
    assert app.agent.cfg["max_subagent_threads"] == 3
    assert (session.read_settings(), (app.dir / "config.json").read_bytes()) == before
    assert "positive integer" in output.getvalue() and "Usage: /subagents" in output.getvalue()
