"""A turn-local pool of named agents with separate messages and follow-up tasks."""
from __future__ import annotations

import re
import threading
import time
import uuid
from collections import deque
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    from .agent import Agent

DEFAULT_THREADS = 4
MAX_TEXT = 4000
MAX_MESSAGES = 32
MAX_WAIT_MS = 60_000
USAGE_FIELDS = ("input_tokens", "cached_tokens", "output_tokens", "model_calls")


def _tool(name: str, description: str, required: list[str], **properties: Any) -> dict[str, Any]:
    return {"type": "function", "name": name, "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required,
                           "additionalProperties": False}}


_TARGET = {"type": "string", "description": "Task name or agent ID (workers can use parent)."}
_MESSAGE = {"type": "string", "maxLength": MAX_TEXT}
_QUEUE = {"type": "boolean", "description": "Keep this task queued if all slots are reserved. Default false."}
_SPECS = (
    _tool("spawn_agent", "Delegate a bounded, self-contained task in the shared workspace. "
          "Use the smallest useful team; one to three distinct workers usually suffice for the whole turn. "
          "Normally keep the next blocking step and tightly coupled work local. "
          "Use followup_task for related work when an existing worker already has the context. "
          "Spawn another worker only for distinct work that can run independently and materially help. "
          "Do not duplicate work or spawn just because slots are free. "
          "If full, do useful work locally and queue only if the task will still be useful later. "
          "Agents stop when your turn ends.",
          ["task_name", "message"],
          task_name={"type": "string", "description": "Unique lowercase name with digits or underscores."},
          message=_MESSAGE, queue=_QUEUE),
    _tool("send_message", "Message an agent without starting a turn.", ["target", "message"],
          target=_TARGET, message=_MESSAGE),
    _tool("followup_task", "Give a worker more work; schedules it if idle.", ["target", "message"],
          target=_TARGET, message=_MESSAGE, queue=_QUEUE),
    _tool("list_agents", "List agent statuses and worker slots.", [], path_prefix={"type": "string"}),
    _tool("wait_agent", "Wait for any incoming message, worker result or user input. "
          "Keep doing non-overlapping work while agents run; wait when you need a result to proceed.", [],
          timeout_ms={"type": "integer", "minimum": 1, "maximum": MAX_WAIT_MS}),
    _tool("interrupt_agent", "Stop queued or running work without deleting the agent.", ["target"], target=_TARGET),
)
TOOL_NAMES = frozenset(spec["name"] for spec in _SPECS)


def _specs(worker: bool) -> list[dict[str, Any]]:
    return [spec for spec in _SPECS if not worker or spec["name"] in ("send_message", "list_agents")]


class Worker:
    def __init__(self, name: str) -> None:
        self.id = f"worker-{uuid.uuid4().hex}"
        self.name = name
        self.state = "queued"
        self.work: str = ""
        self.agent: Agent | None = None

    def status(self) -> dict[str, Any]:
        return {"task_name": self.name, "agent_id": self.id, "state": self.state}


class Workers:
    def __init__(self, max_threads: int, create: Callable[[Workers, str], Agent],
                 check_cancel: Callable[[], None], cancelled: type[Exception],
                 user_pending: Callable[[], bool], parent_cost: Callable[[], float]) -> None:
        self._create = create
        self._check_cancel = check_cancel
        self._cancelled = cancelled
        self._user_pending = user_pending
        self._parent_cost = parent_cost
        self._changed = threading.Condition()
        self._max_threads = max_threads
        self._workers: dict[str, Worker] = {}
        self._names: dict[str, str] = {}
        self._queue: deque[Worker] = deque()
        self._threads: list[threading.Thread] = []
        self._active = 0
        self._closed = False
        self._mail: dict[str, list[dict[str, str]]] = {"parent": []}
        self._results: list[dict[str, str]] = []
        self._cost = 0.0
        self._usage = dict.fromkeys(USAGE_FIELDS, 0)
        self._cost_known = True
        self._activity: list[dict[str, Any]] = []

    def take_activity(self) -> list[dict[str, Any]]:
        # Render on the parent thread: workers must not race its stream renderer or hold the pool lock in a UI.
        with self._changed:
            events, self._activity = self._activity, []
            return events

    def _state(self, worker: Worker) -> None:
        self._activity.append({"event": "state", **worker.status()})

    def tools(self, worker: bool) -> list[dict[str, Any]]:
        specs = _specs(worker)
        if not worker:
            spawn = specs[0]
            specs[0] = {**spawn, "description": f"{spawn['description']} "
                        f"Concurrent worker limit: {self._max_threads}; this is a ceiling, not a target."}
        return specs

    def _capacity(self) -> dict[str, int]:
        return {"running": self._active, "queued": len(self._queue), "max_threads": self._max_threads,
                "available": max(0, self._max_threads - self._active - len(self._queue))}

    def _saturated(self) -> dict[str, Any]:
        return {"accepted": False, "reason": "no_slot", **self._capacity()}

    def account(self, cost: float, cost_known: bool, inp: int, cached: int, out: int) -> None:
        with self._changed:
            self._cost += cost
            self._cost_known = self._cost_known and cost_known
            self._usage["input_tokens"] += inp
            self._usage["cached_tokens"] += cached
            self._usage["output_tokens"] += out
            self._usage["model_calls"] += 1

    def usage(self) -> dict[str, Any]:
        with self._changed:
            return {**self._usage, "cost_usd": self._cost, "cost_known": self._cost_known}

    def cost(self) -> float:
        with self._changed:
            return self._cost

    def total_cost(self) -> float:
        return self._parent_cost() + self.cost()

    def take_updates(self, recipient: str | None) -> list[dict[str, str]]:
        with self._changed:
            updates = self._mail[recipient or "parent"]
            self._mail[recipient or "parent"] = []
            if recipient is None:
                updates += self._results
                self._results = []
            return updates

    def _enqueue(self, worker: Worker, work: str) -> None:
        # Only the pool consumes queued jobs; there is no thread per waiting task.
        if len(self._threads) < min(self._max_threads, self._active + len(self._queue) + 1):
            thread = threading.Thread(target=self._serve, daemon=True, name="freehand-subagent")
            thread.start()
            self._threads.append(thread)
        worker.state, worker.work = "queued", work
        self._state(worker)
        self._queue.append(worker)
        self._changed.notify_all()

    def _finish(self, worker: Worker, state: str, result: str = "") -> None:
        worker.state = state
        self._state(worker)
        if not self._closed:
            update = {"from": worker.name, "state": state}
            if result:
                suffix = "\n[truncated; see worker log]" if len(result) > MAX_TEXT else ""
                update["result"] = result[:MAX_TEXT] + suffix
            self._results.append(update)
        self._changed.notify_all()

    def _serve(self) -> None:
        while True:
            with self._changed:
                self._changed.wait_for(lambda: self._closed or bool(self._queue))
                if self._closed:
                    return
                worker = self._queue.popleft()
                try:
                    if worker.agent is None:
                        worker.agent = self._create(self, worker.id)
                    agent = worker.agent
                    agent.reset_cancel()
                except Exception as exc:
                    self._finish(worker, "error", f"Could not start worker ({type(exc).__name__}): {exc}")
                    continue
                worker.state = "running"
                self._state(worker)
                work, worker.work = worker.work, ""
                self._active += 1
            try:
                state, result = agent.submit(work, clear_cancel=False)
                state = "completed" if state == "replied" else state
            except self._cancelled:
                state, result = "interrupted", "Stopped by the parent."
            except Exception as exc:
                state, result = "error", f"Worker failed ({type(exc).__name__}): {exc}"
            try:
                if state == "interrupted":
                    agent.repair_tool_pairs()
                agent.finish(state, result)
            except Exception as exc:
                state, result = "error", f"Could not save worker result ({type(exc).__name__}): {exc}"
            with self._changed:
                self._active -= 1
                if worker.state == "interrupting":
                    state, result = "interrupted", "Stopped by the parent."
                self._finish(worker, state, result)
                # An explicit follow-up arriving during a final response must not get stranded. Plain mail stays idle.
                if state == "completed" and not self._closed:
                    for i, incoming in enumerate(self._mail[worker.id]):
                        if incoming["kind"] == "followup":
                            self._mail[worker.id].pop(i)
                            self._enqueue(worker, f"Follow-up from {incoming['from']}:\n{incoming['message']}")
                            break
                elif any(m["kind"] == "followup" for m in self._mail[worker.id]):
                    self._mail[worker.id] = [m for m in self._mail[worker.id] if m["kind"] != "followup"]

    def _worker(self, target: Any) -> Worker | None:
        if not isinstance(target, str):
            return None
        return self._workers.get(self._names.get(target, target))

    def _message(self, sender: str | None, target: Any, message: str, followup: bool,
                 queue: bool) -> dict[str, Any]:
        worker = self._worker(target)
        if worker is None and not (target == "parent" and sender is not None and not followup):
            raise ValueError("unknown target agent")
        if worker is not None and worker.id == sender:
            raise ValueError("cannot message yourself")
        name = self._workers[sender].name if sender is not None else "parent"
        if followup and worker is not None and worker.state not in ("queued", "running", "interrupting"):
            if not queue and not self._capacity()["available"]:
                return self._saturated()
            self._enqueue(worker, f"Follow-up from {name}:\n{message}")
            return {**worker.status(), "accepted": True, **self._capacity()}
        if followup and worker is not None and worker.state == "interrupting":
            raise ValueError("agent is still interrupting; wait for it to stop before assigning work")
        inbox = self._mail[worker.id if worker is not None else "parent"]
        if len(inbox) >= MAX_MESSAGES:
            raise ValueError("target's mailbox is full")
        inbox.append({"from": name, "kind": "followup" if followup else "message", "message": message})
        self._changed.notify_all()
        return {**(worker.status() if worker is not None else {"task_name": "parent"}), "accepted": True}

    def _wait(self, timeout_ms: int) -> dict[str, Any]:
        deadline = time.monotonic() + timeout_ms / 1000
        while True:
            self._check_cancel()
            with self._changed:
                if self._closed:
                    raise ValueError("the parent turn has ended")
                updates = self._mail["parent"] + self._results
                if updates:
                    return {"updated": list(dict.fromkeys(m["from"] for m in updates))}
                if self._user_pending():
                    return {"user_input": True}
                if not self._active and not self._queue:
                    return {"idle": True}
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return {"timed_out": True}
                self._changed.wait(min(0.2, remaining))

    def stop(self) -> None:
        with self._changed:
            if self._closed:
                return
            self._closed = True
            active = [w.agent for w in self._workers.values() if w.state in ("running", "interrupting")]
            for worker in self._queue:
                self._finish(worker, "interrupted")
            self._queue.clear()
            self._changed.notify_all()
        for agent in active:
            if agent is not None:
                agent.cancel()

    def close(self) -> None:
        self.stop()
        for thread in self._threads:
            thread.join()
        for worker in self._workers.values():
            if worker.agent is not None and hasattr(worker.agent.provider, "close"):
                worker.agent.provider.close()

    def call(self, sender: str | None, tool: str, args: dict[str, Any]) -> dict[str, Any]:
        spec = next((s["parameters"] for s in _specs(sender is not None) if s["name"] == tool), None)
        if spec is None:
            raise ValueError("tool is not available to this agent")
        if args.keys() - spec["properties"].keys() or set(spec["required"]) - args.keys():
            raise ValueError("missing or unexpected arguments")
        text = args.get("message")
        if "message" in spec["required"] and (not isinstance(text, str) or not text.strip() or len(text) > MAX_TEXT):
            raise ValueError(f"message must be non-empty text of at most {MAX_TEXT} characters")
        queue = args.get("queue", False)
        if type(queue) is not bool:
            raise ValueError("queue must be true or false")
        if tool == "wait_agent":
            timeout = args.get("timeout_ms", 10_000)
            if type(timeout) is not int or not 1 <= timeout <= MAX_WAIT_MS:
                raise ValueError(f"timeout_ms must be an integer from 1 to {MAX_WAIT_MS}")
            return self._wait(timeout)
        with self._changed:
            if self._closed:
                raise ValueError("the parent turn has ended")
            if tool == "spawn_agent":
                name = args["task_name"]
                if not isinstance(name, str) or not re.fullmatch(r"[a-z0-9_]{1,64}", name) or name == "parent":
                    raise ValueError("task_name must be 1–64 lowercase letters, digits or underscores (not parent)")
                if name in self._names:
                    raise ValueError("task_name already exists; use followup_task to reuse it")
                if not queue and not self._capacity()["available"]:
                    return self._saturated()
                worker = Worker(name)
                self._enqueue(worker, f"Task from the parent agent:\n{text}")
                self._workers[worker.id], self._names[name], self._mail[worker.id] = worker, worker.id, []
                return {**worker.status(), "accepted": True, **self._capacity()}
            if tool in ("send_message", "followup_task"):
                result = self._message(sender, args["target"], text, tool == "followup_task", queue)
                if result.get("accepted"):
                    self._activity.append({"event": tool, "sender": self._workers[sender].name if sender else "parent",
                                           "target": result["task_name"], "message": text})
                return result
            if tool == "list_agents":
                prefix = args.get("path_prefix", "")
                if not isinstance(prefix, str):
                    raise ValueError("path_prefix must be text")
                return {"agents": [w.status() for w in self._workers.values() if w.name.startswith(prefix)],
                        **self._capacity()}
            worker = self._worker(args["target"])
            if worker is None:
                raise ValueError("unknown target agent")
            previous = worker.state
            if previous == "queued":
                self._queue.remove(worker)
                self._finish(worker, "interrupted")
            elif previous == "running":
                worker.state = "interrupting"
                self._state(worker)
            self._mail[worker.id] = [m for m in self._mail[worker.id] if m["kind"] != "followup"]
        if previous == "running" and worker.agent is not None:
            worker.agent.cancel()
        return {**worker.status(), "previous_state": previous}
