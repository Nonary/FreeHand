"""Settings and context estimates for automatic model-directed transcript edits.

Adapted from pi-mono (https://github.com/badlogic/pi-mono, MIT License, Copyright (c) 2026 Earendil Inc.):
packages/coding-agent/src/core/compaction/compaction.ts and utils.ts, packages/coding-agent/src/core/messages.ts and
packages/ai/src/utils/overflow.ts. See THIRD_PARTY_NOTICES.md for the full license.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

DEFAULTS = {"enabled": False, "threshold_tokens": None, "reserve_tokens": 16384, "keep_recent_tokens": 20000}


class SummaryRequest:
    """Isolate a side request while sharing cancellation, transports and accounting with the real agent."""

    def __init__(self, agent: Any) -> None:
        object.__setattr__(self, "agent", agent)
        object.__setattr__(self, "cfg", dict(agent.cfg))
        object.__setattr__(self, "items", [])
        object.__setattr__(self, "prompt", "")
        object.__setattr__(self, "tools", [])
        object.__setattr__(self, "request_ends", [])

    def __getattr__(self, name: str) -> Any:
        return getattr(self.agent, name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in self.__dict__:
            object.__setattr__(self, name, value)
        else:
            # In particular, the active HTTP stream must remain reachable by Agent.cancel().
            setattr(self.agent, name, value)


def validate(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError("compaction must be a JSON object")
    if set(value) - (set(DEFAULTS) | {"model_overrides"}):
        raise ValueError("unknown compaction setting")
    if "enabled" in value and type(value["enabled"]) is not bool:
        raise ValueError("compaction.enabled must be true or false")

    def budgets(obj: dict[str, Any]) -> None:
        for key in ("threshold_tokens", "reserve_tokens", "keep_recent_tokens"):
            if key not in obj or (key == "threshold_tokens" and obj[key] is None):
                continue
            n = obj[key]
            if type(n) is not int or not (1 if key == "threshold_tokens" else 0) <= n <= 2**53 - 1:
                label = "positive" if key == "threshold_tokens" else "non-negative"
                raise ValueError(f"compaction.{key} must be a {label} safe integer")
    budgets(value)
    overrides = value.get("model_overrides", {})
    if not isinstance(overrides, dict):
        raise ValueError("compaction.model_overrides must be an object")
    for key, entry in overrides.items():
        if not isinstance(key, str) or "/" not in key or not isinstance(entry, dict):
            raise ValueError("compaction.model_overrides uses provider/model keys and object values")
        if set(entry) - {"threshold_tokens", "reserve_tokens", "keep_recent_tokens"}:
            raise ValueError("model compaction overrides only accept token budgets")
        budgets(entry)
    return value


def settings(cfg: dict[str, Any]) -> dict[str, Any]:
    value = validate(cfg.get("compaction"))
    result = {**DEFAULTS, **{k: v for k, v in value.items() if k != "model_overrides"}}
    key = f"{cfg.get('provider', 'openai-responses')}/{cfg.get('model', '')}"
    result.update(value.get("model_overrides", {}).get(key, {}))
    return result


def threshold(cfg: dict[str, Any], resolved: dict[str, Any]) -> int | None:
    fixed = resolved["threshold_tokens"]
    window = cfg.get("context_window")
    if isinstance(window, int) and window > 0:
        limit = max(1, window - resolved["reserve_tokens"])
        return min(fixed, limit) if fixed is not None else limit
    return fixed


def estimate(value: Any) -> int:
    def chars(v: Any) -> int:
        if isinstance(v, str):
            return len(v)
        if isinstance(v, list):
            return sum(chars(x) for x in v)
        if isinstance(v, dict):
            if v.get("type") in ("image", "input_image", "image_url"):
                return 4800
            return sum(chars(x) for k, x in v.items()
                       if k not in ("id", "signature", "encrypted_content", "thought_signature"))
        return 0
    return (chars(value) + 3) // 4


def fingerprint(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def usage_checkpoint(agent: Any) -> dict[str, Any]:
    return {"count": len(agent.items), "prefix": fingerprint(agent.items),
            "request": fingerprint([agent.cfg.get("model"), agent.provider.name, agent.prompt, agent.tools])}


def context_tokens(agent: Any) -> int:
    baseline = agent.meta.get("compaction_usage") or {}
    count = baseline.get("count", 0)
    if (baseline.get("tokens", 0) > 0 and count <= len(agent.items)
            and baseline.get("prefix") == fingerprint(agent.items[:count])
            and baseline.get("request") == fingerprint(
                [agent.cfg.get("model"), agent.provider.name, agent.prompt, agent.tools])):
        return baseline["tokens"] + estimate(agent.items[count:])
    return estimate(agent.prompt) + estimate(agent.tools) + estimate(agent.items)


def overflow(exc: Any) -> bool:
    import re
    body = str(getattr(exc, "body", ""))
    if re.search(r"rate limit|too many requests|throttl", body, re.I):
        return False
    return (getattr(exc, "status", None) == 413 or getattr(exc, "code", None) == "context_length_exceeded"
            or bool(re.search(r"context[_ ](?:length|window).*(?:exceed|limit)|exceeds.*context (?:window|length)|"
                              r"maximum context|prompt (?:is )?too long|input token count.*exceeds|"
                              r"maximum prompt length|exceeded model token limit|context window exceeds|"
                              r"reduce the length of the messages|exceeds the available context size|"
                              r"exceeded the model's context size", body, re.I)))
