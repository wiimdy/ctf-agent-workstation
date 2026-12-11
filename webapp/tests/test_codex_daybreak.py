"""Tests for Codex Daybreak (cyber access program) selection."""

import json
from pathlib import Path

import pytest

from agents import codex


def _write_cache(path: Path, programs: dict | None) -> None:
    entry = {"slug": "gpt-5.6-sol"}
    if programs is not None:
        entry["available_access_programs"] = programs
    path.write_text(json.dumps({"models": [entry]}))


@pytest.fixture
def cache_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "models_cache.json"
    monkeypatch.setattr(codex, "CODEX_MODELS_CACHE_FILE", path)
    monkeypatch.setenv(codex.CODEX_DAYBREAK_ENV, "1")
    return path


def test_daybreak_off_without_opt_in(
    cache_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_cache(
        cache_file,
        {"cyber": ["daybreak_blue"], "daybreak_availability": "available"},
    )
    monkeypatch.delenv(codex.CODEX_DAYBREAK_ENV)
    assert codex._daybreak_program("gpt-5.6-sol") is None


def test_daybreak_requested_when_available(cache_file: Path) -> None:
    _write_cache(
        cache_file,
        {"cyber": ["standard", "daybreak_blue"], "daybreak_availability": "available"},
    )
    assert codex._daybreak_program("gpt-5.6-sol") == "daybreakBlue"


@pytest.mark.parametrize(
    "programs",
    [
        None,
        {"cyber": ["standard"], "daybreak_availability": "available"},
        {"cyber": ["daybreak_blue"], "daybreak_availability": "enrollmentRequired"},
    ],
)
def test_daybreak_not_requested_when_unavailable(
    cache_file: Path, programs: dict | None
) -> None:
    _write_cache(cache_file, programs)
    assert codex._daybreak_program("gpt-5.6-sol") is None


def test_daybreak_not_requested_for_unknown_or_default_model(cache_file: Path) -> None:
    _write_cache(
        cache_file,
        {"cyber": ["daybreak_blue"], "daybreak_availability": "available"},
    )
    assert codex._daybreak_program("other-model") is None
    assert codex._daybreak_program("") is None


def test_daybreak_missing_or_corrupt_cache(cache_file: Path) -> None:
    assert codex._daybreak_program("gpt-5.6-sol") is None
    cache_file.write_text("{not json")
    assert codex._daybreak_program("gpt-5.6-sol") is None
