"""Tests for the OpenCode provider's event normalization and argv building.

Event samples are trimmed from real `opencode run --format json` output.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents.opencode import _build_argv, _normalize, _Totals  # noqa: E402

SESSION = "ses_d9c0de475ffeVBrZftLoSrC6rC"

TOOL_EVENT = {
    "type": "tool_use",
    "sessionID": SESSION,
    "part": {
        "type": "tool",
        "tool": "bash",
        "callID": "toolu_01",
        "state": {
            "status": "completed",
            "input": {"command": "cat secret.txt"},
            "output": "flag{test_123}\n",
        },
    },
}
STEP_FINISH = {
    "type": "step_finish",
    "sessionID": SESSION,
    "part": {
        "type": "step-finish",
        "reason": "tool-calls",
        "tokens": {
            "total": 10537, "input": 4, "output": 52, "reasoning": 3,
            "cache": {"write": 10481, "read": 7},
        },
        "cost": 0.0267305,
    },
}


def test_text_event_becomes_assistant_text_and_records_session() -> None:
    state: dict = {}
    raw = {"type": "text", "sessionID": SESSION, "part": {"type": "text", "text": "flag{x}"}}
    events = _normalize(raw, _Totals(), state)
    assert events == [{"type": "assistant", "message": {"content": [
        {"type": "text", "text": "flag{x}"},
    ]}}]
    assert state["opencode_session_id"] == SESSION


def test_completed_tool_yields_tool_use_then_result() -> None:
    use, result = _normalize(TOOL_EVENT, _Totals(), {})
    block = use["message"]["content"][0]
    assert block == {
        "type": "tool_use", "id": "toolu_01", "name": "bash",
        "input": {"command": "cat secret.txt"},
    }
    res = result["message"]["content"][0]
    assert result["type"] == "user"
    assert res["tool_use_id"] == "toolu_01"
    assert res["content"] == "flag{test_123}\n"
    assert res["is_error"] is False


def test_errored_tool_marks_result_as_error() -> None:
    raw = {"type": "tool_use", "part": {
        "tool": "bash", "callID": "c2",
        "state": {"status": "error", "input": {}, "error": "permission denied"},
    }}
    _, result = _normalize(raw, _Totals(), {})
    res = result["message"]["content"][0]
    assert res["is_error"] is True
    assert res["content"] == "permission denied"


def test_running_tool_has_no_result_yet() -> None:
    raw = {"type": "tool_use", "part": {
        "tool": "bash", "callID": "c3", "state": {"status": "running", "input": {}},
    }}
    events = _normalize(raw, _Totals(), {})
    assert len(events) == 1 and events[0]["type"] == "assistant"


def test_step_finish_accumulates_usage_into_result() -> None:
    totals = _Totals()
    assert _normalize(STEP_FINISH, totals, {}) == []
    assert _normalize(STEP_FINISH, totals, {}) == []
    result = totals.result_event("openai/gpt-5.6-sol", 0.0, "success")
    assert result["type"] == "result"
    assert result["is_error"] is False
    assert result["num_turns"] == 2
    assert result["usage"] == {
        "input_tokens": 8,
        "output_tokens": 110,
        "cache_read_input_tokens": 14,
        "cache_creation_input_tokens": 20962,
    }
    assert abs(result["total_cost_usd"] - 0.053461) < 1e-9
    assert "openai/gpt-5.6-sol" in result["model_usage"]


def test_error_event_extracts_message() -> None:
    raw = {"type": "error", "error": {
        "name": "UnknownError", "data": {"message": "Unexpected server error."},
    }}
    assert _normalize(raw, _Totals(), {}) == [
        {"type": "error", "message": "UnknownError: Unexpected server error."},
    ]


def test_step_start_and_unknown_events_are_dropped() -> None:
    assert _normalize({"type": "step_start", "part": {}}, _Totals(), {}) == []
    assert _normalize({"type": "something_new"}, _Totals(), {}) == []


def test_argv_puts_prompt_after_double_dash_and_resumes_session() -> None:
    argv = _build_argv("openai/gpt-5.6-sol", "high", "ses_1", "--rm -rf /")
    assert argv[1:6] == ["run", "--format", "json", "--auto", "--thinking"]
    assert argv[argv.index("--model") + 1] == "openai/gpt-5.6-sol"
    assert argv[argv.index("--variant") + 1] == "high"
    assert argv[argv.index("--session") + 1] == "ses_1"
    assert argv[-2:] == ["--", "--rm -rf /"]


def test_argv_omits_empty_options() -> None:
    argv = _build_argv("", "", None, "hi")
    assert "--model" not in argv and "--variant" not in argv and "--session" not in argv


def test_background_model_cache_never_blocks_and_fills_in() -> None:
    import threading
    import time as _t

    from agents.base import BackgroundModelCache

    release = threading.Event()
    fetched = (("m-live", "Live"),)

    def slow_fetch():
        release.wait(5)
        return fetched

    fallback = (("m-static", "Static"),)
    cache = BackgroundModelCache(slow_fetch, fallback, ttl_seconds=600)
    t0 = _t.monotonic()
    assert cache.get() == fallback  # returns immediately while fetching
    assert _t.monotonic() - t0 < 0.5
    release.set()
    deadline = _t.monotonic() + 5
    while cache.get() != fetched and _t.monotonic() < deadline:
        _t.sleep(0.01)
    assert cache.get() == fetched


def test_background_model_cache_keeps_fallback_on_failure() -> None:
    from agents.base import BackgroundModelCache

    def boom():
        raise RuntimeError("network down")

    fallback = (("m-static", "Static"),)
    cache = BackgroundModelCache(boom, fallback, ttl_seconds=600)
    assert cache.get() == fallback
    import time as _t
    _t.sleep(0.2)
    assert cache.get() == fallback


def test_kill_marked_reaps_detached_tool_processes() -> None:
    """Tools opencode starts in their own session are still reaped on stop."""
    import asyncio
    import os
    import subprocess

    import pytest

    if not Path("/proc/self/environ").exists():
        pytest.skip("needs Linux /proc")

    from agents import opencode

    token = "test" + os.urandom(4).hex()
    child = subprocess.Popen(
        ["sleep", "300"],
        env={**os.environ, opencode.RUN_TOKEN_ENV: token},
        start_new_session=True,  # like opencode's bash tool
    )
    try:
        assert opencode._pids_with_token(token) == [child.pid]
        asyncio.run(opencode._kill_marked(token))
        assert child.wait(timeout=5) != 0
        assert opencode._pids_with_token(token) == []
    finally:
        if child.poll() is None:
            child.kill()
