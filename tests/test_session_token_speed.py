"""The terminal's session throughput uses model time, not turn or session wall time."""

from freehand import ui
from freehand.runtime.agent import Agent


def test_footer_uses_session_throughput_after_resume(tmp_path):
    agent = Agent(tmp_path)
    assert "tok/s" not in ui.footer_parts(agent)[1]
    agent.account({"usage": {"output_tokens": 100}, "_latency_s": 2})
    assert "50.0 tok/s" in ui.footer_parts(agent)[1]

    # A long tool run advances the session clock, but not model-call time.
    agent.meta["tool_calls"] += 1
    agent.meta["t0"] -= 60
    agent.account({"usage": {"output_tokens": 180}, "_latency_s": 6})
    agent.save_meta()

    resumed = Agent(tmp_path)
    assert resumed.load_state()
    assert resumed.meta["elapsed_s"] >= 60
    assert "35.0 tok/s" in ui.footer_parts(resumed)[1]  # (100 + 180) / (2 + 6)
