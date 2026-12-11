"""OpenCode provider — drives `opencode run --format json` as a subprocess.

OpenCode talks to provider APIs directly (e.g. OPENAI_API_KEY), so it works
with OpenAI keys that Codex refuses (such as orgs on the ChatGPT API-credit
benefit). Each turn is one `opencode run` process; sessions are resumed with
`--session <id>`.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import signal
import subprocess
import time
from collections.abc import AsyncIterator
from pathlib import Path

from .base import AgentProvider, BackgroundModelCache

log = logging.getLogger("ctf-solver.opencode")

DEFAULT_MODEL = "openai/gpt-5.6-sol"
STATIC_MODELS: tuple[tuple[str, str], ...] = (
    ("openai/gpt-5.6-sol", "GPT-5.6 Sol"),
    ("openai/gpt-5.6-terra", "GPT-5.6 Terra"),
    ("openai/gpt-5.6-luna", "GPT-5.6 Luna"),
    ("openai/gpt-6.2-sol", "GPT-6.2 Sol"),
    ("anthropic/claude-opus-5-5", "Claude Opus 5.5"),
    ("anthropic/claude-sonnet-5-5", "Claude Sonnet 5.5"),
)
# Only surface current model families from the OpenAI model list; it also
# returns embeddings, audio, image and legacy models we never want here.
OPENAI_MODEL_PREFIXES = ("gpt-5.5", "gpt-5.6", "gpt-6")
OPENAI_MODEL_EXCLUDE = ("healthcare", "audio", "realtime", "transcribe", "tts", "image")
MODEL_CACHE_TTL_SECONDS = 600
MODEL_FETCH_TIMEOUT_SECONDS = 10
STREAM_LIMIT_BYTES = 64 * 1024 * 1024
STDERR_TAIL_LINES = 20
# Set on every opencode process and inherited by the tools it spawns. OpenCode
# starts bash tools in their own process group, so killing opencode's group
# misses them; the marker finds them even after they are reparented to init.
RUN_TOKEN_ENV = "CTF_AGENT_OPENCODE_TOKEN"
KILL_GRACE_SECONDS = 3
BROADCAST_FOLLOWUP = (
    "[Teammate breakthrough received]:\n{msg}\n\n"
    "Incorporate this into your approach if relevant. "
    "Continue working on the challenge."
)



# ---------------------------------------------------------------------------
# Model discovery
# ---------------------------------------------------------------------------

def _fetch_openai_models(api_key: str) -> list[tuple[str, str]]:
    import requests

    resp = requests.get(
        "https://api.openai.com/v1/models",
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=MODEL_FETCH_TIMEOUT_SECONDS,
    )
    resp.raise_for_status()
    ids = sorted(
        (m.get("id", "") for m in resp.json().get("data", [])),
        reverse=True,
    )
    return [
        (f"openai/{mid}", mid)
        for mid in ids
        if (mid.startswith(OPENAI_MODEL_PREFIXES) or "cyber" in mid)
        and not any(x in mid for x in OPENAI_MODEL_EXCLUDE)
    ]


def _fetch_anthropic_models(api_key: str) -> list[tuple[str, str]]:
    from .claude import fetch_anthropic_models

    return [
        (f"anthropic/{mid}", f"{label} (Anthropic)")
        for mid, label in fetch_anthropic_models(api_key)
    ]


def _discover_models() -> tuple[tuple[str, str], ...]:
    """Models visible to the configured keys, cached; static list on failure.

    Listing straight from the provider APIs means access-gated models (e.g.
    OpenAI Daybreak / Anthropic CVP tiers) appear once the account has them.
    """
    discovered: list[tuple[str, str]] = []
    for env_key, fetch in (
        ("OPENAI_API_KEY", _fetch_openai_models),
        ("ANTHROPIC_API_KEY", _fetch_anthropic_models),
    ):
        key = os.environ.get(env_key, "").strip()
        if not key:
            continue
        try:
            discovered.extend(fetch(key))
        except Exception as exc:
            log.warning("OpenCode model discovery via %s failed: %s", env_key, exc)

    seen: set[str] = set()
    merged: list[tuple[str, str]] = []
    # Default first so it is preselected, then discovered, then static extras.
    for value, label in [STATIC_MODELS[0], *discovered, *STATIC_MODELS]:
        if value not in seen:
            seen.add(value)
            merged.append((value, label))
    return tuple(merged)


_model_cache = BackgroundModelCache(
    _discover_models, STATIC_MODELS, MODEL_CACHE_TTL_SECONDS
)


# ---------------------------------------------------------------------------
# Event normalization
# ---------------------------------------------------------------------------

def _tool_events(part: dict) -> list[dict]:
    state = part.get("state") or {}
    status = state.get("status", "")
    call_id = part.get("callID") or part.get("id") or ""
    events = [{
        "type": "assistant",
        "message": {"content": [{
            "type": "tool_use",
            "id": call_id,
            "name": part.get("tool", "tool"),
            "input": state.get("input") or {},
        }]},
    }]
    if status in ("completed", "error"):
        is_error = status == "error"
        output = state.get("error") if is_error else state.get("output")
        events.append({
            "type": "user",
            "message": {"content": [{
                "type": "tool_result",
                "tool_use_id": call_id,
                "content": str(output or ""),
                "is_error": is_error,
            }]},
        })
    return events


def _error_text(error: object) -> str:
    if isinstance(error, dict):
        data = error.get("data") or {}
        message = data.get("message") if isinstance(data, dict) else ""
        name = error.get("name", "")
        return f"{name}: {message}".strip(": ") or json.dumps(error)
    return str(error)


class _Totals:
    def __init__(self) -> None:
        self.cost = 0.0
        self.input = 0
        self.output = 0
        self.cache_read = 0
        self.cache_write = 0
        self.steps = 0

    def add_step(self, part: dict) -> None:
        tokens = part.get("tokens") or {}
        cache = tokens.get("cache") or {}
        self.cost += float(part.get("cost") or 0)
        self.input += int(tokens.get("input") or 0)
        self.output += int(tokens.get("output") or 0) + int(tokens.get("reasoning") or 0)
        self.cache_read += int(cache.get("read") or 0)
        self.cache_write += int(cache.get("write") or 0)
        self.steps += 1

    def result_event(self, model: str, started: float, subtype: str) -> dict:
        usage = {
            "input_tokens": self.input,
            "output_tokens": self.output,
            "cache_read_input_tokens": self.cache_read,
            "cache_creation_input_tokens": self.cache_write,
        }
        return {
            "type": "result",
            "subtype": subtype,
            "is_error": subtype != "success",
            "total_cost_usd": self.cost,
            "usage": usage,
            "num_turns": self.steps,
            "duration_ms": int((time.monotonic() - started) * 1000),
            "model_usage": {
                model or "opencode": {
                    "inputTokens": self.input,
                    "outputTokens": self.output,
                    "cacheReadInputTokens": self.cache_read,
                    "cacheCreationInputTokens": self.cache_write,
                    "costUSD": self.cost,
                },
            },
        }


def _normalize(raw: dict, totals: _Totals, session_state: dict | None) -> list[dict]:
    session_id = raw.get("sessionID")
    if session_id and session_state is not None:
        session_state["opencode_session_id"] = session_id

    etype = raw.get("type", "")
    part = raw.get("part") or {}
    if etype == "text" and part.get("text"):
        return [{"type": "assistant", "message": {"content": [
            {"type": "text", "text": part["text"]},
        ]}}]
    if etype == "reasoning" and part.get("text"):
        return [{"type": "assistant", "message": {"content": [
            {"type": "thinking", "thinking": part["text"]},
        ]}}]
    if etype == "tool_use":
        return _tool_events(part)
    if etype == "step_finish":
        totals.add_step(part)
        return []
    if etype == "error":
        return [{"type": "error", "message": _error_text(raw.get("error"))}]
    return []


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def _build_argv(model: str, effort: str, session_id: str | None, prompt: str) -> list[str]:
    cli = shutil.which("opencode") or "opencode"
    argv = [cli, "run", "--format", "json", "--auto", "--thinking"]
    if model:
        argv += ["--model", model]
    if effort:
        argv += ["--variant", effort]
    if session_id:
        argv += ["--session", session_id]
    # "--" so a prompt starting with "-" is never parsed as a flag.
    argv += ["--", prompt]
    return argv


def _pids_with_token(token: str) -> list[int]:
    """PIDs whose environment carries this run's marker (Linux /proc)."""
    needle = f"{RUN_TOKEN_ENV}={token}".encode()
    pids = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit() or int(entry.name) == os.getpid():
            continue
        try:
            if needle in (entry / "environ").read_bytes().split(b"\0"):
                pids.append(int(entry.name))
        except OSError:
            continue
    return pids


def _signal_pids(pids: list[int], sig: signal.Signals) -> None:
    for pid in pids:
        try:
            os.kill(pid, sig)
        except (ProcessLookupError, PermissionError):
            pass


async def _kill_marked(token: str) -> None:
    pids = _pids_with_token(token)
    if not pids:
        return
    _signal_pids(pids, signal.SIGTERM)
    try:
        await asyncio.sleep(KILL_GRACE_SECONDS)
    finally:
        # Runs even if the stop path cancels us again during the grace period.
        _signal_pids(_pids_with_token(token), signal.SIGKILL)


async def _kill_group(proc: asyncio.subprocess.Process) -> None:
    if proc.returncode is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        await asyncio.wait_for(proc.wait(), timeout=5)
    except (ProcessLookupError, asyncio.TimeoutError, OSError):
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, OSError):
            pass


async def _run_turn(
    prompt: str,
    model: str,
    effort: str,
    cwd: str | Path,
    session_state: dict | None,
    env: dict[str, str],
    run: dict | None,
    totals: _Totals,
) -> AsyncIterator[dict]:
    session_id = (session_state or {}).get("opencode_session_id")
    argv = _build_argv(model, effort, session_id, prompt)
    token = os.urandom(8).hex()
    # argv list, no shell: the prompt is never interpreted by a shell.
    proc = await asyncio.create_subprocess_exec(
        *argv,
        cwd=str(cwd),
        env={**env, RUN_TOKEN_ENV: token},
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        start_new_session=True,
        limit=STREAM_LIMIT_BYTES,
    )
    if run is not None:
        run["_agent_root_pid"] = proc.pid
        run["_agent_pgid"] = proc.pid

    stderr_tail: list[str] = []

    async def _drain_stderr() -> None:
        assert proc.stderr is not None
        async for line in proc.stderr:
            text = line.decode(errors="replace").rstrip()
            if text:
                stderr_tail.append(text)
                del stderr_tail[:-STDERR_TAIL_LINES]

    stderr_task = asyncio.create_task(_drain_stderr())
    saw_error = False
    finished_cleanly = False
    try:
        assert proc.stdout is not None
        async for line in proc.stdout:
            text = line.decode(errors="replace").strip()
            if not text:
                continue
            try:
                raw = json.loads(text)
            except json.JSONDecodeError:
                log.debug("OpenCode non-JSON stdout: %s", text[:200])
                continue
            for event in _normalize(raw, totals, session_state):
                saw_error = saw_error or event["type"] == "error"
                yield event
        returncode = await proc.wait()
        await stderr_task
        finished_cleanly = returncode == 0
        if returncode != 0 and not saw_error:
            detail = "\n".join(stderr_tail) or "no stderr"
            yield {
                "type": "error",
                "message": f"opencode exited with code {returncode}\n{detail}",
            }
    finally:
        await _kill_group(proc)
        if not stderr_task.done():
            stderr_task.cancel()
        # On stop/cancel/crash, also reap tools opencode spawned in other
        # process groups. A clean exit keeps anything the agent left running
        # on purpose (e.g. a local server it uses on the next turn).
        if not finished_cleanly:
            await _kill_marked(token)


async def _run_agent(
    prompt: str,
    model: str = "",
    effort: str = "",
    cwd: str | Path = ".",
    continue_session: bool = False,
    session_state: dict | None = None,
    challenge_id: str = "",
    run_id: str = "",
    **kwargs,
) -> AsyncIterator[dict]:
    """Run OpenCode, yielding normalized events.

    `opencode run` takes one message per process, so teammate broadcasts are
    delivered between turns: after a turn ends, any pending broadcast starts a
    follow-up turn on the same session.
    """
    from .broadcast import get_pending_broadcast

    if session_state is not None and not continue_session:
        session_state.pop("opencode_session_id", None)

    env = os.environ.copy()
    env.update({k: str(v) for k, v in (kwargs.get("_env") or {}).items() if v})
    run = kwargs.get("_run")
    model = model or DEFAULT_MODEL
    totals = _Totals()
    started = time.monotonic()
    failed = False

    try:
        message: str | None = prompt
        while message is not None:
            async for event in _run_turn(
                message, model, effort, cwd, session_state, env, run, totals
            ):
                failed = failed or event["type"] == "error"
                yield event
            message = None
            if failed or not (challenge_id and run_id):
                break
            pending = await get_pending_broadcast(challenge_id, run_id)
            if pending:
                yield {
                    "type": "system",
                    "subtype": "teammate_broadcast",
                    "message": f"[Teammate breakthrough]: {pending}",
                }
                message = BROADCAST_FOLLOWUP.format(msg=pending)
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        log.error("OpenCode run error: %s", exc, exc_info=True)
        failed = True
        yield {"type": "error", "message": str(exc)}

    yield totals.result_event(
        model, started, "error_during_execution" if failed else "success"
    )


# ---------------------------------------------------------------------------
# CLI fallback / auth / usage
# ---------------------------------------------------------------------------

def _build_command(challenge: dict, prompt: str, is_continue: bool) -> list[str]:
    argv = _build_argv(challenge.get("model", ""), challenge.get("effort", ""), None, prompt)
    if is_continue:
        argv.insert(2, "--continue")
    return argv


def _normalize_saved_events(events: list[dict]) -> list[dict]:
    return events


def _normalize_live_event(event: dict, challenge: dict) -> dict | None:
    return event


def _get_usage_data() -> dict | None:
    configured = [
        name for name, key in (("OpenAI", "OPENAI_API_KEY"), ("Anthropic", "ANTHROPIC_API_KEY"))
        if os.environ.get(key, "").strip()
    ]
    if not configured:
        return None
    version = ""
    try:
        result = subprocess.run(
            ["opencode", "--version"], capture_output=True, text=True, timeout=5
        )
        version = result.stdout.strip()
    except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
        pass
    return {
        "auth_rows": [
            {"label": "Method", "value": "API key (env)"},
            {"label": "Providers", "value": ", ".join(configured)},
            {"label": "Version", "value": version},
        ],
        "stat_rows": [],
        "daily_activity": [],
        "daily_activity_title": "Daily Activity (OpenCode)",
    }


provider = AgentProvider(
    name="opencode",
    label="OpenCode",
    models=STATIC_MODELS,
    default_model=DEFAULT_MODEL,
    auth_connect_command="set OPENAI_API_KEY / ANTHROPIC_API_KEY in the service env",
    badge_mode="model",
    build_command=_build_command,
    normalize_saved_events=_normalize_saved_events,
    normalize_live_event=_normalize_live_event,
    get_usage_data=_get_usage_data,
    get_models=_model_cache.get,
    metadata_uses_discovery=True,
    run_agent=_run_agent,
    effort_levels=(
        ("", "Provider default"),
        ("low", "Low"),
        ("medium", "Medium"),
        ("high", "High"),
        ("xhigh", "XHigh"),
    ),
    default_effort="high",
)
