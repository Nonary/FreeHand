"""Exercise workers against an offline model server, including real shell and cancellation paths."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest

from fakes import FakeResponses, call, load_runtime, make_session, meta, say, transcript
from freehand import session


def tools(req):
    return [spec["name"] for spec in req["tools"]]


def text(req):
    return [part["text"] for item in req["input"] if item.get("role") == "user" for part in item["content"]]


def result(req, k):
    return next(i["output"] for i in req["input"] if i.get("call_id") == f"call_subagent_{k}"
                and i["type"] == "function_call_output")


def test_global_setting_is_opt_in_for_new_sessions(tmp_path, monkeypatch):
    monkeypatch.setattr(session, "load_settings", lambda: {})
    assert not session.new_config(tmp_path, interactive=True).get("subagents")
    monkeypatch.setattr(session, "load_settings", lambda: {"subagents": True})
    assert session.new_config(tmp_path, interactive=True)["subagents"] is True
    assert session.new_config(tmp_path, interactive=False)["subagents"] is True


@pytest.mark.parametrize("config", [{}, {"subagents": "true"}, {"subagents": True, "max_cost_usd": 1}])
def test_worker_tool_is_not_available_without_valid_opt_in_or_with_cost_cap(tmp_path, config):
    srv = FakeResponses([[call("subagent", 1, action="spawn", message="do not run")], [say("done")]])
    try:
        root = make_session(tmp_path, srv.url, **config)
        assert load_runtime(root).Agent(root).run() == 0
    finally:
        srv.close()
    assert [tools(req) for req in srv.requests] == [["bash"], ["bash"]]
    assert result(srv.requests[-1], 1) == "unknown tool subagent"
    assert not (root / "workers").exists()


@pytest.mark.parametrize("late", [False, True])
def test_worker_round_trip_and_followup(tmp_path, late):
    release = threading.Event()
    worker_requests = []
    messages = []
    seen = {}
    parent_calls = 0
    last_wait = None

    def respond(req):
        nonlocal parent_calls, last_wait
        if "send_to_parent" in tools(req):
            worker_requests.append(req)
            if len(worker_requests) == 1:
                release.wait(5)
                if late:
                    return [say("initial result before queued message")]
                return [call("send_to_parent", 1, message="worker progress"),
                        call("bash", 2, command="echo shared > worker.txt"),
                        call("subagent", 3, action="spawn", message="no recursion")]
            if "Message from the parent agent:\nfollow-up" in text(req):
                return [say("follow-up result")]
            return [say("worker result")]
        parent_calls += 1
        if parent_calls == 1:
            return [call("subagent", 1, action="spawn", message="check the files")]
        spawned = json.loads(result(req, 1))
        wid = spawned["id"]
        if parent_calls == 2:
            seen["spawned"] = spawned
            return [call("subagent", 2, action="send", id=wid, message="extra details"),
                    call("subagent", 3, action="status")]
        if parent_calls == 3:
            seen["send"] = json.loads(result(req, 2))
            seen["list"] = json.loads(result(req, 3))
            release.set()
        elif "second" in seen:
            seen["close"] = json.loads(result(req, 5))
            return [say("parent result")]
        elif last_wait is not None:
            status = json.loads(result(req, last_wait))
            messages.extend(status["messages"])
            if status["state"] == "completed":
                if "first" not in seen:
                    seen["first"] = status
                    last_wait = None
                    return [call("subagent", 4, action="send", id=wid, message="follow-up")]
                seen["second"] = status
                return [call("subagent", 5, action="close", id=wid)]
        else:
            seen["followup_sent"] = json.loads(result(req, 4))
        last_wait = 100 + parent_calls
        return [call("subagent", last_wait, action="wait", id=wid, timeout_s=1)]

    srv = FakeResponses([respond] * 40)
    try:
        root = make_session(tmp_path, srv.url, subagents=True, max_turns=20)
        assert load_runtime(root).Agent(root).run() == 0
    finally:
        release.set()
        srv.close()
    assert meta(root)["finish_summary"] == "parent result"
    assert seen["send"]["accepted"] and seen["followup_sent"]["accepted"]
    assert seen["list"]["workers"] == [{"id": seen["spawned"]["id"], "state": "running", "unread": 0}]
    assert seen["first"]["result"] == "worker result" and seen["second"]["result"] == "follow-up result"
    assert seen["close"]["state"] == "closed"
    assert messages == ([] if late else ["worker progress"])
    assert text(worker_requests[0]) == ["Task from the parent agent:\ncheck the files"]
    assert "Message from the parent agent:\nextra details" in text(worker_requests[1])
    assert all(tools(req) == ["bash", "send_to_parent"] for req in worker_requests)
    directory = Path(seen["spawned"]["session_dir"])
    assert directory.parent == root / "workers"
    assert str(directory / "transcript.json") in worker_requests[0]["instructions"]
    assert "follow-up result" in (directory / "log" / "result.md").read_text()
    assert not any("initial result" in str(item) for item in transcript(root))
    if not late:
        assert "unknown tool subagent" == result(worker_requests[1], 3)
        assert (tmp_path / "work" / "worker.txt").read_text() == "shared\n"


@pytest.mark.parametrize("close", [False, True])
def test_parent_finish_or_close_cancels_worker_bash(tmp_path, close):
    markers = [tmp_path / "work" / name for name in ("a", "b")]
    ready = []

    def respond(req):
        if "send_to_parent" in tools(req):
            name = "a" if text(req)[0].endswith(" a") else "b"
            return [call("bash", 1, command=f'echo "$FREEHAND_SESSION" > {name}; exec sleep 60')]
        if not any(i.get("type") == "function_call_output" for i in req["input"]):
            return [call("subagent", 1, action="spawn", message="start a"),
                    call("subagent", 2, action="spawn", message="start b")]
        if not ready:
            deadline = time.monotonic() + 5
            while not all(p.exists() and p.stat().st_size for p in markers) and time.monotonic() < deadline:
                time.sleep(0.01)
            ready.append(all(p.exists() for p in markers))
            if close:
                wid = json.loads(result(req, 1))["id"]
                return [call("subagent", 3, action="close", id=wid)]
        return [say("parent finished")]

    srv = FakeResponses([respond] * 10)
    try:
        root = make_session(tmp_path, srv.url, subagents=True, bash_timeout_s=10)
        start = time.monotonic()
        assert load_runtime(root).Agent(root).run() == 0
        assert time.monotonic() - start < 8
    finally:
        srv.close()
    assert ready == [True]
    roots = {Path(marker.read_text().strip()) for marker in markers}
    assert len(roots) == 2
    assert all(worker.parent == root / "workers" and meta(worker)["status"] == "closed" for worker in roots)
    if close:
        parent = next(req for req in reversed(srv.requests) if "subagent" in tools(req))
        assert json.loads(result(parent, 3))["state"] == "closed"


def test_interrupt_during_wait_cancels_open_worker_request(tmp_path):
    waiting = threading.Event()
    in_request = threading.Event()
    release = threading.Event()
    stopped = threading.Event()

    def respond(req):
        if "send_to_parent" in tools(req):
            in_request.set()
            release.wait(8)
            return [say("not delivered")]
        if not any(i.get("type") == "function_call_output" for i in req["input"]):
            return [call("subagent", 1, action="spawn", message="make a model call")]
        return [call("subagent", 2, action="wait", id=json.loads(result(req, 1))["id"], timeout_s=60)]

    srv = FakeResponses([respond] * 10)
    root = make_session(tmp_path, srv.url, subagents=True)
    runtime = load_runtime(root)
    agent = runtime.Agent(root)
    agent.start()

    def observe(kind, data):
        if kind == "tool_start" and data["args"].get("action") == "wait":
            waiting.set()

    def submit():
        try:
            agent.submit("start work")
        except runtime.Cancelled:
            agent.interrupted()
            stopped.set()

    agent.observer = observe
    thread = threading.Thread(target=submit, daemon=True)
    thread.start()
    try:
        assert waiting.wait(5) and in_request.wait(5)
        agent.cancel()
        assert stopped.wait(5)
        assert meta(next((root / "workers").iterdir()))["status"] == "closed"
        assert agent._workers is None
    finally:
        agent.cancel()
        release.set()
        thread.join(5)
        srv.close()


def test_worker_error_is_reported_and_id_expires_after_parent_turn(tmp_path):
    parent_calls = []

    def respond(req):
        if "send_to_parent" in tools(req):
            return []
        parent_calls.append(req)
        if len(parent_calls) == 1:
            return [call("subagent", 1, action="spawn", message="run the failing worker")]
        wid = json.loads(result(req, 1))["id"]
        if len(parent_calls) == 2:
            return [call("subagent", 2, action="wait", id=wid)]
        if len(parent_calls) == 4:
            return [call("subagent", 3, action="status", id=wid)]
        return [say("parent replied")]

    srv = FakeResponses([respond] * 10)
    try:
        root = make_session(tmp_path, srv.url, subagents=True)
        agent = load_runtime(root).Agent(root)
        agent.start()
        assert agent.submit("start work") == ("replied", "parent replied")
        assert agent.submit("check the old worker") == ("replied", "parent replied")
    finally:
        srv.close()
    failed = json.loads(result(parent_calls[2], 2))
    assert failed["state"] == "error" and "no final answer" in failed["result"]
    assert result(parent_calls[4], 3) == "subagent: id must name a worker spawned in this turn"
