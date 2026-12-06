"""The processing-tier control belongs to Settings, not the conversation's model picker."""
from __future__ import annotations

import json

import pytest

from freehand import modelmetadata, session, ui
from test_web_model_settings import choose, click, edit, fill, loaded, open_models, save
from test_web_workbench import start
import test_web_e2e as e2e
import test_workbench as wb

client = wb.client
chrome_page = e2e.chrome_page
TIER = '[data-section=models] select[aria-label="Processing tier"]'


@pytest.fixture(autouse=True)
def offline_models(monkeypatch):
    monkeypatch.setattr(ui, "_fetch_models", lambda cfg: ["custom", "other"])


def selected(page):
    return page.eval(f"document.querySelector({json.dumps(TIER)}).value")


def test_tier_setting_round_trip_clear_and_existing_session_unchanged(client, chrome_page):
    session.save_setting("model", "custom")
    session.save_setting("reasoning_effort", "high")
    sid = wb.create(client)
    agent = client.hub.controller(sid).agent
    before = dict(agent.cfg)
    start(chrome_page, client, sid)
    open_models(chrome_page)
    assert selected(chrome_page) == ""
    choose(chrome_page, "Processing tier", "priority")
    save(chrome_page)
    loaded(chrome_page)
    assert selected(chrome_page) == "priority"
    assert session.read_settings()["service_tier"] == "priority"
    assert session.new_config(client.hub.cwd, interactive=True)["service_tier"] == "priority"
    assert session.read_settings()["model"] == "custom" and session.read_settings()["reasoning_effort"] == "high"
    assert agent.cfg == before and agent.meta["model_calls"] == 0
    choose(chrome_page, "Processing tier", "default")
    save(chrome_page)
    loaded(chrome_page)
    assert session.read_settings()["service_tier"] == "default"
    choose(chrome_page, "Processing tier", "")
    save(chrome_page)
    loaded(chrome_page)
    assert "service_tier" not in session.read_settings() and selected(chrome_page) == ""
    assert agent.cfg == before and not chrome_page.exceptions


def test_model_override_inherits_and_protocol_switch_hides_and_clears_tiers(client, chrome_page):
    session.save_setting("model", "custom")
    session.save_setting("service_tier", "priority")
    session.save_setting("model_options", {"custom": {"service_tier": "flex"}})
    start(chrome_page, client, wb.create(client))
    open_models(chrome_page)
    assert chrome_page.eval("document.querySelector('[aria-label=\"Override service_tier\"]').value") == "flex"
    choose(chrome_page, "Override service_tier", "")
    save(chrome_page)
    loaded(chrome_page)
    assert session.read_settings()["model_options"] == {"custom": {}}
    choose(chrome_page, "Override service_tier", "default")
    save(chrome_page)
    loaded(chrome_page)
    assert session.read_settings()["model_options"]["custom"]["service_tier"] == "default"
    for provider in ("anthropic", "openai-chat"):
        choose(chrome_page, "Protocol", provider)
        assert chrome_page.eval(f"document.querySelector({json.dumps(TIER)}).closest('.card').hidden")
        assert chrome_page.eval("document.querySelector('[aria-label=\"Override service_tier\"]')"
                                ".closest('label').hidden")
    choose(chrome_page, "Authentication", "none")
    fill(chrome_page, "Endpoint", "http://localhost:9000/v1")
    fill(chrome_page, "Default model", "custom")
    save(chrome_page)
    loaded(chrome_page)
    assert "service_tier" not in session.read_settings()
    assert session.read_settings()["model_options"] == {"custom": {}}
    assert not chrome_page.exceptions


def test_unknown_saved_tier_and_failed_save_preserve_draft(client, chrome_page):
    session.save_setting("service_tier", "future-tier")
    start(chrome_page, client, wb.create(client))
    open_models(chrome_page)
    assert selected(chrome_page) == "future-tier"
    fill(chrome_page, "Reasoning effort", "high")
    save(chrome_page)
    loaded(chrome_page)
    assert session.read_settings()["service_tier"] == "future-tier"
    chrome_page.eval("window.originalApi = api; api = async (path, body) => { "
                     "if (path === '/api/workbench/connection') throw new Error('fixture write failed'); "
                     "return originalApi(path, body); }")
    choose(chrome_page, "Processing tier", "priority")
    save(chrome_page)
    chrome_page.wait_for("$('notice').textContent.includes('fixture write failed')")
    assert selected(chrome_page) == "priority" and session.read_settings()["service_tier"] == "future-tier"
    assert not chrome_page.eval(f"document.querySelector({json.dumps(TIER)}).disabled")


def test_chatgpt_hint_and_mobile_layout(client, chrome_page):
    start(chrome_page, client, wb.create(client))
    open_models(chrome_page)
    choose(chrome_page, "Authentication", "chatgpt")
    choose(chrome_page, "Processing tier", "priority")
    save(chrome_page)
    loaded(chrome_page)
    assert session.read_settings()["auth"] == "chatgpt" and selected(chrome_page) == "priority"
    hint = chrome_page.eval(f"document.querySelector({json.dumps(TIER)}).closest('.card').textContent")
    assert "ChatGPT plan support is not confirmed" in hint and "new conversations only" in hint
    chrome_page.set_viewport(390, 844)
    assert chrome_page.eval("document.querySelector('.settings-page').scrollWidth "
                            "<= document.querySelector('.settings-page').clientWidth")
    assert not chrome_page.exceptions


def test_tier_control_is_translated_and_can_save_in_chinese(client, chrome_page):
    sid = wb.create(client)
    start(chrome_page, client, sid)
    chrome_page.eval("keep('freehand.appearance', {...recall('freehand.appearance',{}),language:'zh'})")
    start(chrome_page, client, sid)
    chrome_page.eval("void openSettings('account', 'advanced')")
    chrome_page.wait_for("Boolean(document.querySelector('[data-section=models] select[aria-label=处理档位]'))")
    hint = chrome_page.eval("document.querySelector('[aria-label=处理档位]').closest('.card').textContent")
    assert "未指定（跟随服务端）" in hint and "ChatGPT 订阅支持情况尚未确认" in hint
    chrome_page.eval("(() => {const node = document.querySelector('[aria-label=处理档位]'); "
                     "node.value='priority'; node.dispatchEvent(new Event('change', {bubbles:true}));})()")
    click(chrome_page, "保存")
    chrome_page.wait_for("[...document.querySelectorAll('.toast')].some(n => n.textContent.includes('已保存'))")
    assert session.read_settings()["service_tier"] == "priority" and not chrome_page.exceptions


def test_model_limit_suggestions_do_not_infer_or_scope_the_connection_tier(client, chrome_page, monkeypatch):
    catalog = {"catalog-one": {"context_window": 96000, "max_output_tokens": 12000},
               "catalog-two": {"context_window": 48000, "max_output_tokens": 6000}}
    monkeypatch.setattr(modelmetadata, "bundled", lambda: catalog)
    session.save_setting("model", "custom")
    start(chrome_page, client, wb.create(client))
    open_models(chrome_page)
    edit(chrome_page, "Default model", "catalog-one")
    chrome_page.wait_for("document.querySelector('[aria-label=\"Context window\"]').value === '96000'")
    assert selected(chrome_page) == ""
    choose(chrome_page, "Processing tier", "priority")
    for model in catalog:
        edit(chrome_page, "Default model", model)
        save(chrome_page)
        loaded(chrome_page)
        saved = session.read_settings()
        assert saved["service_tier"] == "priority" and selected(chrome_page) == "priority"
        assert saved["model_options"][model] == catalog[model]
        cfg = session.new_config(client.hub.cwd, interactive=True)
        assert cfg["service_tier"] == "priority" and cfg["context_window"] == catalog[model]["context_window"]
    assert session.read_settings()["model_options"] == catalog and not chrome_page.exceptions


def test_speed_slash_commands_change_only_the_current_conversation(client, chrome_page):
    session.save_setting("service_tier", "priority")
    sid = wb.create(client)
    start(chrome_page, client, sid)
    for command, tier, label in [("/fast", "default", "Standard"), ("/fast", "priority", "Fast"),
                                 ("/ultrafast", "ultrafast", "Ultrafast"), ("/ultrafast", "default", "Standard"),
                                 ("/fast", "priority", "Fast"), ("/standard", "default", "Standard")]:
        assert chrome_page.eval(f"runCommand({json.dumps(command)})") == "ran"
        chrome_page.wait_for(f"view.state.service_tier === {json.dumps(tier)}")
        message = json.dumps(f"Requested processing speed: {label}")
        chrome_page.wait_for(f"[...document.querySelectorAll('.toast-message')].at(-1)?.textContent === {message}")
    assert session.read_settings()["service_tier"] == "priority"
    assert not chrome_page.exceptions
