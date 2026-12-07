"""Offline model-server tests for v2 agent tools and the worker scheduler."""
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


def worker(req):
    return "send_message" in tools(req) and "spawn_agent" not in tools(req)


def text(req):
    return [part["text"] for item in req["input"] if item.get("role") == "user" for part in item["content"]]


def mail(req):
    return [row for message in text(req) if message.startswith("[subagent mailbox]\n")
            for row in json.loads(message.split("\n", 1)[1])]


def result(req, name, k):
    return next(i["output"] for i in req["input"] if i.get("call_id") == f"call_{name}_{k}"
                and i["type"] == "function_call_output")


def test_global_thread_setting(tmp_path, monkeypatch):
    monkeypatch.setattr(session, "load_settings", lambda: {"subagents": True, "max_subagent_threads": 2})
    for interactive in (True, False):
        cfg = session.new_config(tmp_path, interactive=interactive)
        assert cfg["subagents"] is True and cfg["max_subagent_threads"] == 2


@pytest.mark.parametrize("config", [{}, {"subagents": "true"}, {"subagents": True, "max_subagent_threads": 0},
                                    {"subagents": True, "max_subagent_threads": True}])
def test_worker_tool_requires_valid_opt_in(tmp_path, config):
    srv = FakeResponses([[call("spawn_agent", 1, task_name="lookup", message="do not run")], [say("done")]])
    try:
        root = make_session(tmp_path, srv.url, **config)
        assert load_runtime(root).Agent(root).run() == 0
    finally:
        srv.close()
    assert [tools(req) for req in srv.requests] == [["bash"], ["bash"]]
    assert result(srv.requests[-1], "spawn_agent", 1) == "unknown tool spawn_agent"
    assert not (root / "workers").exists()


def test_delegation_prompt_tracks_effort_and_only_reaches_the_parent(tmp_path):
    def respond(req):
        if worker(req):
            return [say("worker done")]
        if "spawn_agent" in tools(req) and req["reasoning"]["effort"] == "ultra" and not mail(req):
            return [call("spawn_agent", 1, task_name="lookup", message="Look up the result"), call("wait_agent", 2)]
        return [say("done")]

    srv = FakeResponses([respond] * 5)
    try:
        root = make_session(tmp_path, srv.url, subagents=True, max_subagent_threads=24,
                            reasoning_effort="xhigh", service_tier="ultrafast")
        agent = load_runtime(root).Agent(root)
        agent.start()
        base = agent.prompt
        assert agent.submit("Do this yourself") == ("replied", "done")
        agent.cfg["reasoning_effort"] = "ultra"
        assert agent.submit("Find the result") == ("replied", "done")
        agent.cfg["subagents"] = False
        assert agent.submit("One more task") == ("replied", "done")
    finally:
        srv.close()
    xhigh, ultra, child, after_worker, disabled = srv.requests
    assert xhigh["instructions"] == (
        base + "\n\nDo not spawn subagents unless the user asks for or authorizes delegation.")
    assert xhigh["service_tier"] == "ultrafast" and xhigh["reasoning"]["effort"] == "xhigh"
    for req in (xhigh, ultra, after_worker):
        descriptions = {spec["name"]: spec["description"] for spec in req["tools"]}
        spawn = descriptions["spawn_agent"]
        assert "one to three distinct workers usually suffice for the whole turn" in spawn
        assert "keep the next blocking step and tightly coupled work local" in spawn
        assert "Use followup_task for related work when an existing worker already has the context" in spawn
        assert "distinct work that can run independently and materially help" in spawn
        assert "Do not duplicate work or spawn just because slots are free" in spawn
        assert "Concurrent worker limit: 24; this is a ceiling, not a target" in spawn
        assert "Keep doing non-overlapping work while agents run" in descriptions["wait_agent"]
    assert ultra["instructions"] == after_worker["instructions"]
    assert ultra["instructions"].startswith(base + "\n\nYou may spawn subagents when delegation would help.")
    assert "Respect the user's instructions about delegation." in ultra["instructions"]
    assert worker(child) and child["reasoning"]["effort"] == "ultra"
    assert "You are a worker for a parent agent" in child["instructions"]
    assert "spawn subagents" not in child["instructions"]
    assert tools(disabled) == ["bash"] and disabled["instructions"] == base
    assert agent.prompt == base


@pytest.mark.parametrize("limit", [1, 2])
def test_limit_queues_and_reuses_slots_instead_of_capping_total_spawns(tmp_path, limit):
    started = []
    statuses = []
    peak = 0
    released = threading.Event()
    enough_started = threading.Event()
    lock = threading.Lock()
    in_flight = 0
    names = list("abcde")
    parent_calls = 0

    def respond(req):
        nonlocal parent_calls, peak, in_flight
        if worker(req):
            name = text(req)[0].splitlines()[-1]
            with lock:
                in_flight += 1
                peak = max(peak, in_flight)
                started.append(name)
                if len(started) == limit:
                    enough_started.set()
            released.wait(5)
            with lock:
                in_flight -= 1
            return [say(f"result {name}")]
        parent_calls += 1
        if parent_calls == 1:
            return [call("spawn_agent", k, task_name=name, message=name, queue=True) for k, name in enumerate(names, 1)]
        if parent_calls == 2:
            enough_started.wait(5)
            return [call("list_agents", 1)]
        if parent_calls == 3:
            statuses.append(json.loads(result(req, "list_agents", 1)))
            released.set()
        if {m["from"] for m in mail(req) if m.get("state") == "completed"} == set(names):
            return [say("all work received")]
        return [call("wait_agent", parent_calls, timeout_ms=1000)]

    srv = FakeResponses([respond] * 30)
    try:
        root = make_session(tmp_path, srv.url, subagents=True, max_subagent_threads=limit, max_turns=20)
        assert load_runtime(root).Agent(root).run() == 0
    finally:
        released.set()
        srv.close()
    assert meta(root)["finish_summary"] == "all work received"
    assert peak == limit and set(started) == set(names) and len(started) == len(names)
    if limit == 1:
        assert started == names
    assert statuses[0]["running"] == limit and statuses[0]["queued"] == len(names) - limit
    assert statuses[0]["max_threads"] == limit
    assert {a["task_name"] for a in statuses[0]["agents"] if a["state"] == "queued"} == set(names[limit:])


def test_messages_to_idle_workers_do_not_start_turns_but_followups_do(tmp_path):
    worker_calls = {"a": [], "b": []}
    parent_calls = []
    phase = "spawn_a"

    def respond(req):
        nonlocal phase
        if worker(req):
            name = text(req)[0].splitlines()[-1]
            worker_calls[name].append(req)
            if name == "a":
                if len(worker_calls[name]) == 1:
                    return [say("a idle")]
                return [say("a followed up")]
            if len(worker_calls["b"]) == 1:
                return [call("send_message", 1, target="a", message="peer mail"),
                        call("send_message", 2, target="parent", message="parent mail"),
                        call("spawn_agent", 3, task_name="nested", message="do not run")]
            return [say("b idle")]
        parent_calls.append(req)
        k = len(parent_calls)
        if phase == "spawn_a":
            phase = "await_a"
            return [call("spawn_agent", 1, task_name="a", message="a")]
        if phase == "await_a" and any(m.get("result") == "a idle" for m in mail(req)):
            phase = "await_b"
            return [call("send_message", 1, target="a", message="parent to idle"),
                    call("spawn_agent", 2, task_name="b", message="b")]
        if phase == "await_b" and any(m.get("result") == "b idle" for m in mail(req)):
            phase = "check_idle"
            return [call("list_agents", 2, path_prefix="a")]
        if phase == "check_idle":
            phase = "await_followup"
            return [call("followup_task", 3, target="a", message="continue a")]
        if phase == "await_followup" and any(m.get("result") == "a followed up" for m in mail(req)):
            return [say("parent done")]
        return [call("wait_agent", k, timeout_ms=1000)]

    srv = FakeResponses([respond] * 40)
    try:
        root = make_session(tmp_path, srv.url, subagents=True, max_subagent_threads=1)
        assert load_runtime(root).Agent(root).run() == 0
    finally:
        srv.close()
    from freehand.control import history
    notes = [e["note"] for e in history(root) if e["type"] == "subagent_activity"]
    assert "b → a · sent a message: peer mail" in notes
    assert "parent → a · assigned a follow-up: continue a" in notes
    assert meta(root)["finish_summary"] == "parent done"
    assert len(worker_calls["a"]) == len(worker_calls["b"]) == 2
    assert tools(worker_calls["a"][0]) == ["bash", "send_message", "list_agents"]
    assert text(worker_calls["a"][0]) == ["Task from the parent agent:\na"]
    assert "Follow-up from parent:\ncontinue a" in text(worker_calls["a"][1])
    assert mail(worker_calls["a"][1]) == [{"from": "parent", "kind": "message", "message": "parent to idle"},
                                           {"from": "b", "kind": "message", "message": "peer mail"}]
    assert any(m.get("message") == "parent mail" for m in mail(parent_calls[-1]))
    listed = next(result(req, "list_agents", 2) for req in reversed(parent_calls))
    assert [a["state"] for a in json.loads(listed)["agents"]] == ["completed"]
    assert "not available" in result(worker_calls["b"][1], "spawn_agent", 3)


def test_interrupt_releases_slot_and_followup_reuses_worker(tmp_path):
    marker = tmp_path / "work" / "started"
    phases = []
    started = []
    parent_calls = []

    def respond(req):
        if worker(req):
            name = text(req)[0].splitlines()[-1]
            started.append(name)
            if name == "a" and not any("resume a" in t for t in text(req)):
                return [call("bash", 1, command='echo "$FREEHAND_SESSION" > started; exec sleep 60')]
            return [say(f"finished {name}")]
        parent_calls.append(req)
        k = len(parent_calls)
        if k == 1:
            return [call("spawn_agent", i, task_name=name, message=name, queue=True) for i, name in enumerate("abc", 1)]
        if k == 2:
            deadline = time.monotonic() + 5
            while not marker.exists() and time.monotonic() < deadline:
                time.sleep(0.01)
            return [call("interrupt_agent", 1, target="b"), call("interrupt_agent", 2, target="a")]
        if not phases and (any(m["from"] == "a" and m.get("state") == "interrupted" for m in mail(req))):
            phases.append("resume")
            return [call("followup_task", 1, target="a", message="resume a", queue=True)]
        if {m["from"] for m in mail(req) if m.get("state") == "completed"} == {"a", "c"}:
            return [say("done")]
        return [call("wait_agent", k, timeout_ms=1000)]

    srv = FakeResponses([respond] * 30)
    try:
        root = make_session(tmp_path, srv.url, subagents=True, max_subagent_threads=1, max_turns=18)
        assert load_runtime(root).Agent(root).run() == 0
    finally:
        srv.close()
    assert meta(root)["finish_summary"] == "done"
    assert started == ["a", "c", "a"]
    assert json.loads(result(parent_calls[-1], "interrupt_agent", 1))["previous_state"] == "queued"
    assert json.loads(result(parent_calls[-1], "interrupt_agent", 2))["previous_state"] == "running"
    worker_root = Path(marker.read_text().strip())
    assert worker_root.parent == root / "workers" and meta(worker_root)["finish_summary"] == "finished a"
    pairs = [item for item in transcript(worker_root) if item.get("type") == "function_call_output"]
    assert pairs and pairs[0]["call_id"] == "call_bash_1"


def test_parent_interrupt_cancels_worker_request_and_drops_queue(tmp_path):
    waiting, in_request, release, stopped = (threading.Event() for _ in range(4))
    tasks = []

    def respond(req):
        if worker(req):
            tasks.append(text(req)[0].splitlines()[-1])
            in_request.set()
            release.wait(8)
            return [say("not delivered")]
        if not any(i.get("type") == "function_call_output" for i in req["input"]):
            return [call("spawn_agent", i, task_name=name, message=name, queue=True) for i, name in enumerate("ab", 1)]
        return [call("wait_agent", 3, timeout_ms=60000)]

    srv = FakeResponses([respond] * 12)
    root = make_session(tmp_path, srv.url, subagents=True, max_subagent_threads=1)
    runtime = load_runtime(root)
    agent = runtime.Agent(root)
    agent.start()

    visible = threading.Event()
    activity = []

    def observe(kind, data):
        if kind == "subagent_activity":
            activity.append(data)
            if data.get("state") == "running":
                visible.set()
        if kind == "tool_start" and data["name"] == "wait_agent":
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
        assert waiting.wait(5) and in_request.wait(5) and visible.wait(5)
        agent.cancel()
        assert stopped.wait(5)
        assert [e["state"] for e in activity if e["task_name"] == "a"] == ["queued", "running", "interrupted"]
        assert [e["state"] for e in activity if e["task_name"] == "b"] == ["queued", "interrupted"]
        assert tasks == ["a"]
        assert meta(next((root / "workers").iterdir()))["status"] == "interrupted"
        assert agent._workers is None
    finally:
        agent.cancel()
        release.set()
        thread.join(5)
        srv.close()


def test_optional_cost_guard_counts_worker_usage_without_disabling_tools(tmp_path):
    def respond(req):
        if worker(req):
            return [say("worker result")]
        if not any(i.get("type") == "function_call_output" for i in req["input"]):
            return [call("spawn_agent", 1, task_name="a", message="a"), call("wait_agent", 2)]
        return [say("should be over budget")]

    srv = FakeResponses([respond] * 8)
    try:
        root = make_session(tmp_path, srv.url, subagents=True, max_cost_usd=0.008)
        assert load_runtime(root).Agent(root).run() == 0
    finally:
        srv.close()
    m = meta(root)
    assert m["status"] == "stopped_max_cost" and len(srv.requests) == 2
    assert m["cost_usd"] < 0.008 <= m["cost_usd"] + m["subagent_cost_usd"]


def test_followup_received_during_final_response_is_queued_for_same_worker(tmp_path):
    entered, release = threading.Event(), threading.Event()
    worker_calls = []
    parent_calls = 0

    def respond(req):
        nonlocal parent_calls
        if worker(req):
            worker_calls.append(req)
            if len(worker_calls) == 1:
                entered.set()
                release.wait(5)
                return [say("first result")]
            return [say("final result")]
        parent_calls += 1
        if parent_calls == 1:
            return [call("spawn_agent", 1, task_name="a", message="a")]
        if parent_calls == 2:
            entered.wait(5)
            return [call("followup_task", 1, target="a", message="late task")]
        if parent_calls == 3:
            release.set()
        if any(m.get("result") == "final result" for m in mail(req)):
            return [say("done")]
        return [call("wait_agent", parent_calls, timeout_ms=1000)]

    srv = FakeResponses([respond] * 20)
    try:
        root = make_session(tmp_path, srv.url, subagents=True, max_subagent_threads=1, max_turns=15)
        assert load_runtime(root).Agent(root).run() == 0
    finally:
        release.set()
        srv.close()
    assert meta(root)["finish_summary"] == "done"
    assert len(worker_calls) == 2 and "Follow-up from parent:\nlate task" in text(worker_calls[1])


def test_model_sees_limit_and_full_pool_does_not_keep_rejected_work(tmp_path):
    release = threading.Event()
    worker_names = []
    parent_calls = []
    phase = "before_limit"

    def respond(req):
        nonlocal phase
        if worker(req):
            name = text(req)[0].splitlines()[-1]
            worker_names.append(name)
            if name == "a":
                release.wait(5)
            return [say(f"result {name}")]
        parent_calls.append(req)
        if phase == "before_limit":
            phase = "full"
            return [call("spawn_agent", 1, task_name="a", message="a"),
                    call("spawn_agent", 2, task_name="b", message="stale b")]
        if phase == "full":
            phase = "wait_for_a"
            release.set()
        if phase == "wait_for_a" and any(m.get("result") == "result a" for m in mail(req)):
            phase = "wait_for_b"
            return [call("spawn_agent", 3, task_name="b", message="revised b")]
        if phase == "wait_for_b" and any(m.get("result") == "result revised b" for m in mail(req)):
            return [say("done")]
        return [call("wait_agent", len(parent_calls), timeout_ms=1000)]

    srv = FakeResponses([respond] * 24)
    try:
        root = make_session(tmp_path, srv.url, subagents=True, max_subagent_threads=1, max_turns=15)
        assert load_runtime(root).Agent(root).run() == 0
    finally:
        release.set()
        srv.close()
    assert meta(root)["finish_summary"] == "done"
    first_spawn = next(t for t in parent_calls[0]["tools"] if t["name"] == "spawn_agent")
    assert "Concurrent worker limit: 1; this is a ceiling, not a target" in first_spawn["description"]
    refused = json.loads(result(parent_calls[1], "spawn_agent", 2))
    assert not refused["accepted"] and refused["reason"] == "no_slot" and refused["available"] == 0
    assert worker_names == ["a", "revised b"]


def test_parent_footer_counts_live_and_saved_worker_usage(tmp_path, monkeypatch):
    from freehand import ui

    active = []
    subject = None

    def respond(req):
        if worker(req):
            return [say("worker result")]
        if not mail(req):
            return [call("spawn_agent", 1, task_name="a", message="a"), call("wait_agent", 2)]
        active.append((subject.session_usage(), ui.footer_parts(subject)[1]))
        return [say("done")]

    srv = FakeResponses([respond] * 4)
    try:
        root = make_session(tmp_path, srv.url, subagents=True)
        agent_type = load_runtime(root).Agent
        account = agent_type.account

        def account_with_distinct_performance(agent, response):
            usage = dict(response["usage"])
            is_worker = agent.h != root
            usage["input_tokens_details"] = {"cached_tokens": 0 if is_worker else usage["input_tokens"] // 4}
            if is_worker:
                usage["output_tokens"] = 500
            account(agent, {**response, "usage": usage, "_latency_s": 0.5 if is_worker else 2})

        monkeypatch.setattr(agent_type, "account", account_with_distinct_performance)
        subject = agent_type(root)
        assert subject.run() == 0
    finally:
        srv.close()
    parent = meta(root)
    child, = list((root / "workers").iterdir())
    worker_meta = meta(child)
    totals = subject.session_usage()
    (live, live_footer), = active
    assert live["model_calls"] == 2
    assert live["input_tokens"] == 1000 + worker_meta["input_tokens"]
    assert worker_meta["cost_usd"] < live["cost_usd"] < totals["cost_usd"]
    assert ui.token_totals(live) in live_footer
    assert "cache 25%" in live_footer and "25.0 tok/s" in live_footer
    for field in ("input_tokens", "cached_tokens", "output_tokens", "model_calls"):
        assert totals[field] == parent[field] + worker_meta[field]
    assert totals["cost_usd"] == pytest.approx(parent["cost_usd"] + worker_meta["cost_usd"], abs=1e-6)
    assert ui.token_totals(totals) in ui.footer_parts(subject)[1]
    assert f"${totals['cost_usd']:.2f}" in ui.footer_parts(subject)[1]
    assert subject.meta["last_context_tokens"] == 1002  # Only the most recent parent request.

    resumed = agent_type(root)
    assert resumed.start() and resumed.session_usage() == totals
    assert "cache 25%" in ui.footer_parts(resumed)[1] and "25.0 tok/s" in ui.footer_parts(resumed)[1]
    parent.pop("subagent_usage")
    (root / ".state" / "meta.json").write_text(json.dumps(parent), encoding="utf-8")
    legacy = agent_type(root)
    assert legacy.start() and legacy.session_usage() == totals


def test_unpriced_worker_usage_does_not_display_a_partial_cost_as_total(tmp_path):
    from freehand import ui

    root = tmp_path / "usage"
    agent = load_runtime(root).Agent(root)
    agent.meta.update(input_tokens=123, output_tokens=45, cost_usd=0.42,
                      subagent_usage={"input_tokens": 100, "output_tokens": 12, "cost_known": False})
    assert ui.footer_parts(agent)[1] == "total 223 in 57 out · $?"
    assert ui.cost_text(agent) == "cost unavailable"
