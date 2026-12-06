"""Ultra reasoning stays model-specific, and processing speed follows effort in the UI."""
from __future__ import annotations

import pytest

from freehand import cli, modelmetadata, session, ui
from freehand.runtime import providers
from freehand.runtime.agent import Agent
from test_provider_conformance import _dummy_agent
from test_web_workbench import start
import test_web_e2e as e2e
import test_workbench as wb

chrome_page = e2e.chrome_page
client = wb.client


def test_ultra_support_remains_service_specific_and_survives_stale_metadata():
    older = {"openai": {"gpt-6.2-sol": "low medium high xhigh", "gpt-6-luna": "low high max"}}
    for host in ("https://api.openai.com/v1", "https://chatgpt.com/backend-api/codex"):
        assert modelmetadata.efforts([older], host, "gpt-6.2-sol") == ["low", "medium", "high", "xhigh", "max", "ultra"]
        assert "ultra" not in modelmetadata.efforts([older], host, "gpt-6-luna")
    assert modelmetadata.efforts([older], "https://gateway.example/v1", "gpt-6.2-sol") is None
    assert "ultra" not in modelmetadata.DEFAULT_EFFORTS
    assert modelmetadata.effort_levels([{"type": "effort", "values": ["ultra", "max", "high"]}]) == "high max ultra"
    assert session.fit_effort("ultra", ["high", "xhigh", "max"]) == "max"


def test_cli_accepts_ultra_for_supported_models_and_sends_it_unchanged(monkeypatch, capsys, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(session, "load_settings", lambda: {})
    seen = []

    def run_print(task, cwd, overrides, *args, **kwargs):
        seen.append(session.new_config(cwd, interactive=False, overrides=overrides))
        return 0

    monkeypatch.setattr(cli, "run_print", run_print)
    assert cli.main(["--model", "gpt-6.2-sol", "--effort", "ultra", "-p", "hi"]) == 0
    assert seen[0]["reasoning_effort"] == "ultra"
    assert cli.main(["--model", "gpt-6-luna", "--effort", "ultra", "-p", "hi"]) == 2
    assert "gpt-6-luna takes the reasoning effort" in capsys.readouterr().err
    dummy = _dummy_agent("gpt-6.2-sol", effort="ultra")
    dummy.cfg["service_tier"] = "ultrafast"
    body = providers.Responses().body(dummy, plan=True)
    assert body["reasoning"]["effort"] == "ultra" and body["service_tier"] == "ultrafast"


@pytest.mark.parametrize("provider,tier,suffix", [("openai-responses", "priority", " · fast"),
    ("openai-responses", "fast", " · fast"), ("openai-responses", "ultrafast", " · ultrafast"),
    ("openai-responses", "default", ""), ("openai-responses", None, ""), ("openai-chat", "priority", "")])
def test_terminal_status_places_speed_directly_after_effort(tmp_path, provider, tier, suffix):
    agent = Agent(tmp_path / "session")
    agent.cfg.update(model="gpt-6.2-sol", reasoning_effort="ultra", provider=provider, service_tier=tier)
    head = "gpt-6.2-sol · ultra" + suffix
    assert ui.footer_parts(agent)[0] == head
    assert ui.status_text(agent).startswith(head + " · context")


def test_browser_chip_shows_ultra_then_speed_and_reflects_pending_choices(client, chrome_page):
    session.save_setting("model", "gpt-6.2-sol")
    session.save_setting("reasoning_effort", "ultra")
    session.save_setting("service_tier", "priority")
    sid = wb.create(client)
    start(chrome_page, client, sid)
    label = "[...$('model').querySelectorAll('.effort, .speed')].map(n => n.textContent).join(' ')"
    chrome_page.wait_for(label + " === 'Ultra · Fast'")
    chrome_page.eval("setState({...view.state, pending: {...view.state.pending, service_tier: 'ultrafast'}})")
    chrome_page.wait_for(label + " === 'Ultra · Ultrafast'")
    chrome_page.eval("setState({...view.state, pending: {...view.state.pending, service_tier: 'default'}})")
    chrome_page.wait_for(label + " === 'Ultra'")
    assert not chrome_page.exceptions
