"""Turn-local workers and their mailboxes. The parent remains the only agent talking to the person."""
from __future__ import annotations

import threading
import time
import uuid
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    from .agent import Agent

MAX_WORKERS = 4
MAX_TEXT = 4000
MAX_INPUTS = 32
MAX_REPORTS = 4
MAX_WAIT = 60


def tool(name: str, description: str, required: list[str], **properties: Any) -> dict[str, Any]:
    return {"type": "function", "name": name, "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required,
                           "additionalProperties": False}}


def parent_tool() -> dict[str, Any]:
    return tool(
        "subagent",
        "Delegate work in parallel. Workers share your workdir, not your conversation: give a self-contained task "
        "and avoid overlapping edits. Spawn returns an id. Send queues a message or gives a finished worker a "
        "follow-up. Status lists workers; with an id it also reads their messages and result. Wait for a worker's "
        "message or completion. Close stops a worker. All workers stop when your turn ends.",
        ["action"], action={"type": "string", "enum": ["spawn", "send", "status", "wait", "close"]},
        id={"type": "string", "description": "Worker id; required except for spawn and list status."},
        message={"type": "string", "description": "Task for spawn or message for send.", "maxLength": MAX_TEXT},
        timeout_s={"type": "integer", "description": "Wait only; default 10 seconds.", "minimum": 1,
                   "maximum": MAX_WAIT},
    )


def worker_tool() -> dict[str, Any]:
    return tool("send_to_parent", "Send a progress message or question to the parent agent without ending your task.",
                ["message"], message={"type": "string", "maxLength": MAX_TEXT})


def message_arg(args: dict[str, Any]) -> str:
    text = args.get("message")
    if not isinstance(text, str) or not text.strip() or len(text) > MAX_TEXT:
        raise ValueError(f"message must be non-empty text of at most {MAX_TEXT} characters")
    return text


class Worker:
    def __init__(self, agent: Agent) -> None:
        self.agent = agent
        self.state = "running"
        self.result: str | None = None
        self.reports: list[str] = []
        self.inputs = 0
        self.thread: threading.Thread | None = None
        self.closed = False

    def status(self, worker_id: str, *, read: bool = False) -> dict[str, Any]:
        data: dict[str, Any] = {"id": worker_id, "state": self.state, "unread": len(self.reports)}
        if read:
            data["messages"], self.reports = self.reports, []
            if self.result is not None:
                data["result"] = self.result
        return data


class Workers:
    def __init__(self, create: Callable[[str, Callable[[str], str]], Agent], check_cancel: Callable[[], None],
                 cancelled: type[Exception]) -> None:
        self._create = create
        self._check_cancel = check_cancel
        self._cancelled = cancelled
        self._changed = threading.Condition()
        self._workers: dict[str, Worker] = {}

    def _report(self, worker_id: str, text: str) -> str:
        with self._changed:
            worker = self._workers[worker_id]
            if worker.closed:
                return "The worker is closed."
            if len(worker.reports) >= MAX_REPORTS:
                return "The parent's mailbox is full; use your final reply to report the result."
            worker.reports.append(text)
            self._changed.notify_all()
        return "Message queued for the parent."

    def _launch(self, worker: Worker, text: str) -> None:
        thread = threading.Thread(target=self._run, args=(worker, text), daemon=True,
                                  name=f"freehand-{worker.agent.h.name}")
        thread.start()
        worker.thread = thread

    def _run(self, worker: Worker, text: str) -> None:
        agent = worker.agent
        while True:
            try:
                state, result = agent.submit(text, clear_cancel=False)
                state = "completed" if state == "replied" else state
            except self._cancelled:
                state, result = "closed", "Stopped by the parent."
            except Exception as exc:  # a worker failure must not crash the parent
                state, result = "error", f"Worker failed ({type(exc).__name__}): {exc}"
            try:
                agent.finish(state, result)
            except Exception as exc:
                state, result = "error", f"Could not save worker result ({type(exc).__name__}): {exc}"
            with self._changed:
                if worker.closed:
                    return
                # A message received while the final response was streaming missed the inbox drain.
                # Take it under the same lock as send(), so it either starts a follow-up here or in send().
                pending = agent.take_pending(1) if state == "completed" else []
                if pending:
                    text = pending[0][0]
                    continue
                worker.state = state
                worker.result = result[:MAX_TEXT] + ("\n[truncated; see worker log]" if len(result) > MAX_TEXT else "")
                self._changed.notify_all()
                return

    def _spawn(self, text: str) -> dict[str, Any]:
        if len(self._workers) >= MAX_WORKERS:
            raise ValueError(f"at most {MAX_WORKERS} workers can be spawned per turn")
        with self._changed:
            worker_id = f"worker-{uuid.uuid4().hex}"
            agent = self._create(worker_id, lambda message: self._report(worker_id, message))
            worker = self._workers[worker_id] = Worker(agent)
            try:
                self._launch(worker, "Task from the parent agent:\n" + text)
            except RuntimeError:
                del self._workers[worker_id]
                raise
            return {**worker.status(worker_id), "session_dir": str(agent.h)}

    def _send(self, worker_id: str, worker: Worker, text: str) -> dict[str, Any]:
        with self._changed:
            if worker.closed or worker.state not in ("running", "completed"):
                raise ValueError(f"cannot send to a worker in state {worker.state}")
            if worker.inputs >= MAX_INPUTS:
                raise ValueError(f"at most {MAX_INPUTS} messages can be sent to a worker per turn")
            worker.inputs += 1
            text = "Message from the parent agent:\n" + text
            if worker.state == "running":
                worker.agent.queue_message(text)
            else:
                self._launch(worker, text)
                worker.state, worker.result = "running", None
            return {**worker.status(worker_id), "accepted": True}

    def _wait(self, worker: Worker, seconds: int) -> bool:
        """Called with the condition held. Returns whether the wait timed out."""
        deadline = time.monotonic() + seconds
        while worker.state == "running" and not worker.reports:
            self._check_cancel()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return True
            self._changed.wait(min(0.2, remaining))
        return False

    def _stop(self, worker: Worker) -> bool:
        with self._changed:
            if worker.closed:
                return False
            worker.closed = True
            if worker.state == "running":
                worker.state = "closed"
            self._changed.notify_all()
        if worker.state == "closed":
            worker.agent.cancel()
        return True

    def _join(self, worker: Worker) -> None:
        if worker.thread is not None:
            worker.thread.join()
        if hasattr(worker.agent.provider, "close"):
            worker.agent.provider.close()

    def close(self) -> None:
        stopping = [worker for worker in self._workers.values() if self._stop(worker)]
        for worker in stopping:
            self._join(worker)

    def call(self, args: dict[str, Any]) -> dict[str, Any]:
        action = args.get("action")
        allowed = {"spawn": {"message"}, "send": {"id", "message"}, "status": {"id"},
                   "wait": {"id", "timeout_s"}, "close": {"id"}}
        if not isinstance(action, str) or action not in allowed:
            raise ValueError("action must be spawn, send, status, wait or close")
        if args.keys() - allowed[action] - {"action"}:
            raise ValueError(f"unexpected arguments for {action}")
        if action == "spawn":
            return self._spawn(message_arg(args))
        if action == "status" and "id" not in args:
            with self._changed:
                return {"workers": [w.status(i) for i, w in self._workers.items()]}
        worker_id = args.get("id")
        worker = self._workers.get(worker_id) if isinstance(worker_id, str) else None
        if worker is None:
            raise ValueError("id must name a worker spawned in this turn")
        if action == "send":
            return self._send(worker_id, worker, message_arg(args))
        if action == "close":
            if self._stop(worker):
                self._join(worker)
            # Keep any result/reports already produced; only active work was interrupted.
            with self._changed:
                worker.state = "closed"
        with self._changed:
            if action == "wait":
                seconds = args.get("timeout_s", 10)
                if type(seconds) is not int or not 1 <= seconds <= MAX_WAIT:
                    raise ValueError(f"timeout_s must be an integer from 1 to {MAX_WAIT}")
                timed_out = self._wait(worker, seconds)
                return {**worker.status(worker_id, read=True), "timed_out": timed_out}
            return worker.status(worker_id, read=True)
