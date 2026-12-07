"""Compaction asks the model to use the ordinary transcript edit workflow."""
from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from fakes import FakeResponses, call, load_runtime, make_session, say
from freehand.runtime import compaction as c


def user(text):
    return {"type": "message", "role": "user", "content": [{"type": "input_text", "text": text}]}


def history():
    return [user("old user request"), say("obsolete detail\n" + "y" * 18000), user("current request")]


def prune(body):
    assert any(tool["name"] == "bash" for tool in body["tools"])
    assert "Use bash now to edit your own" in str(body["input"])
    assert "obsolete detail" in str(body["input"])
    return [call("bash", 1, command='''python3 - <<'PYEDIT'
import json, os
from pathlib import Path
p = Path(os.environ['FREEHAND_SESSION']) / 'transcript.json'
t = json.loads(p.read_text())
del t['items'][1]
p.write_text(json.dumps(t))
PYEDIT''')]


def agent(tmp_path, url="http://127.0.0.1:1", **config):
    opts = {"enabled": True, "threshold_tokens": 2000, "keep_recent_tokens": 200}
    opts.update(config.pop("compaction", {}))
    h = make_session(tmp_path, url, compaction=opts, **config)
    mod = load_runtime(h)
    a = mod.Agent(h)
    a.load_config()
    a.credentials = lambda force_refresh=False: ("test-key", "api_key")
    a.load_prompt()
    a.items = history()
    a.save_transcript()
    a.save_meta()
    return a, mod


def test_auto_requests_native_transcript_edit_then_continues_task(tmp_path):
    from freehand import control, export

    srv = FakeResponses([prune, [say("finished")]])
    try:
        a, _ = agent(tmp_path, srv.url)
        original = history()
        events = []
        a.observer = lambda kind, data: events.append((kind, data))
        assert a.run_turn(interactive=True) == ("replied", "finished")
        assert len(srv.requests) == 2
        assert "continue any active task" in str(srv.requests[0]["input"])
        assert "obsolete detail" not in str(srv.requests[1]["input"])
        assert a.items[:2] == [original[0], original[2]]
        assert a.meta["model_calls"] == 2 and a.meta["transcript_edits"] == 1
        edit, = [data for kind, data in events if kind == "transcript_edit"]
        assert edit["when"] == "mid-turn" and edit["tokens_after_est"] < edit["tokens_before"]
        archive, = a.out_dir.glob("compaction-*.json")
        assert json.loads(archive.read_text())["items"][:len(original)] == original
        displayed, = [event for event in control.history(a.h) if event.get("type") == "context_edit"]
        assert not displayed["you"] and "tokens (-" in displayed["note"]
        assert "tokens (-" in export.export_html(a.h)
    finally:
        srv.close()


def test_manual_and_threshold_send_identical_first_request(tmp_path):
    server = FakeResponses([[say("Nothing to prune")], [say("Nothing to prune")]])
    try:
        a, mod = agent(tmp_path, server.url, subagents=True)
        a.save_meta()
        assert a.run_turn(interactive=True)[0] == "replied"
        auto_body = server.requests[0]

        # Recreate exactly the same starting transcript and session, then force the trigger.
        a.items = history()
        a.save_transcript()
        resumed = mod.Agent(a.h)
        resumed.credentials = a.credentials
        assert resumed.start()
        assert resumed.compact_now()[0] == "replied"
        assert server.requests[1] == auto_body
    finally:
        server.close()


@pytest.mark.parametrize("options", [{"enabled": False}, {"threshold_tokens": 100_000}])
def test_no_trigger_when_disabled_or_under_threshold(tmp_path, options):
    server = FakeResponses([[say("normal reply")]])
    try:
        a, _ = agent(tmp_path, server.url, compaction=options)
        expected = a.provider.body(a, False)["input"]
        assert a.run_turn(interactive=True) == ("replied", "normal reply")
        assert len(server.requests) == 1 and server.requests[0]["input"] == expected
        assert not list(a.out_dir.glob("compaction-*.json"))
    finally:
        server.close()


def test_reminder_is_not_repeated_when_the_model_skips_it(tmp_path):
    server = FakeResponses([[call("bash", 1, command="true")], [say("done")], [say("still done")]])
    try:
        a, _ = agent(tmp_path, server.url)
        assert a.run_turn(interactive=True) == ("replied", "done")
        assert a.run_turn(interactive=True) == ("replied", "still done")
        for request in server.requests:
            assert str(request["input"]).count("Use bash now to edit your own") == 1
        records = [json.loads(line) for line in (a.log_dir / "journal.jsonl").read_text().splitlines()]
        assert len([e for e in records if e["kind"] == "compaction_prompt"]) == 1
        assert not list(a.out_dir.glob("compaction-*.json"))
    finally:
        server.close()


def test_overflow_needs_a_context_edit_or_larger_model(tmp_path):
    a, mod = agent(tmp_path, compaction={"threshold_tokens": 500000})
    calls = []

    def reject():
        calls.append(True)
        raise mod.ModelError(400, "prompt is too long")

    a.call_model = reject
    assert a.run_turn(interactive=True)[0] == "context_full"
    assert calls == [True]
    assert a.items == history()


def test_defaults_and_thresholds():
    assert c.settings({})["enabled"] is False
    cfg = {"context_window": 200000, "compaction": {"enabled": True}}
    assert c.threshold(cfg, c.settings(cfg)) == 183616
    cfg["compaction"].update(threshold_tokens=100000, model_overrides={
        "anthropic/my-model": {"threshold_tokens": 80000, "keep_recent_tokens": 12000}})
    assert c.threshold(cfg, c.settings(cfg)) == 100000
    cfg.update(provider="anthropic", model="my-model")
    assert c.threshold(cfg, c.settings(cfg)) == 80000
    assert c.settings(cfg)["keep_recent_tokens"] == 12000
    assert c.threshold({}, c.settings({})) is None
    assert c.threshold({}, c.settings({"compaction": {"threshold_tokens": 1000}})) == 1000


@pytest.mark.parametrize("value", [True, [], {"enabled": "true"}, {"threshold_tokens": 0},
                                  {"keep_recent_tokens": -1}, {"reserve_tokens": True},
                                  {"threshold_tokens": 1.5}, {"threshold_tokens": 2**53},
                                  {"model_overrides": []}, {"model_overrides": {"bad": {}}},
                                  {"model_overrides": {"p/m": {"enabled": False}}}, {"typo": 1}])
def test_invalid_settings(value):
    with pytest.raises(ValueError):
        c.validate(value)


def test_usage_checkpoint_rejects_edits_and_model_switches(tmp_path):
    a, _ = agent(tmp_path)
    a.meta["compaction_usage"] = {**c.usage_checkpoint(a), "tokens": 12345}
    a.items.append(user("new request"))
    assert c.context_tokens(a) == 12345 + c.estimate(a.items[-1])
    a.items[0]["content"][0]["text"] = "edited"
    assert c.context_tokens(a) < 12345
    a.items = history()
    assert c.context_tokens(a) == 12345
    a.cfg["model"] = "other"
    assert c.context_tokens(a) < 12345


def test_exact_threshold_does_not_trigger_and_config_survives_restart(tmp_path):
    a, mod = agent(tmp_path)
    a.cfg["compaction"]["threshold_tokens"] = c.context_tokens(a)
    assert not a.maybe_request_compaction()
    a.meta["compaction_usage"] = {**c.usage_checkpoint(a), "tokens": 7777}
    a.save_meta()
    resumed = mod.Agent(a.h)
    assert resumed.start()
    assert c.context_tokens(resumed) == 7777


def test_runtime_stays_python39_compatible():
    for name in ("agent.py", "compaction.py"):
        path = Path(__file__).parents[1] / "src" / "freehand" / "runtime" / name
        ast.parse(path.read_text(), feature_version=(3, 9))
