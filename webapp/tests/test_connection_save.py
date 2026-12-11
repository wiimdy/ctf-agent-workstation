"""Tests for saving a platform connection without importing challenges."""

import importlib
import os
import sys
from pathlib import Path

import pytest
from starlette.testclient import TestClient

PASSWORD = "test-password"


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv("APP_PASSWORD", PASSWORD)
    monkeypatch.setenv("SESSION_SECRET", "s" * 48)
    monkeypatch.setenv("APP_ROOT_DIR", str(tmp_path))
    sys.modules.pop("app", None)
    app_module = importlib.import_module("app")
    app_module.STATE_ROOT_DIR.mkdir(parents=True, exist_ok=True)
    test_client = TestClient(app_module.app, base_url="https://testserver")
    resp = test_client.post("/api/login", json={"password": PASSWORD})
    assert resp.status_code == 200
    test_client.headers["x-csrf-token"] = resp.json()["csrf_token"]
    test_client.app_module = app_module
    return test_client


def test_save_connection_persists_without_import(client: TestClient) -> None:
    config = {"url": "https://ctf.example.com", "token": "ctfd_abcdef123456"}
    resp = client.post(
        "/api/connections/save", json={"plugin": "ctfd", "config": config}
    )
    assert resp.status_code == 200
    conn_id = resp.json()["id"]

    listed = client.get("/api/connections").json()
    assert [c["id"] for c in listed] == [conn_id]
    assert client.app_module.load_connections()[0]["config"] == config


def test_save_connection_is_idempotent(client: TestClient) -> None:
    body = {"plugin": "ctfd", "config": {"url": "https://ctf.example.com"}}
    client.post("/api/connections/save", json=body)
    client.post("/api/connections/save", json=body)
    assert len(client.app_module.load_connections()) == 1


@pytest.mark.parametrize(
    ("body", "status"),
    [
        ({"plugin": "nope", "config": {"url": "https://x"}}, 404),
        ({"plugin": "ctfd", "config": {"url": ""}}, 400),
        ({"plugin": "ctfd", "config": "bad"}, 400),
    ],
)
def test_save_connection_rejects_invalid(
    client: TestClient, body: dict, status: int
) -> None:
    assert client.post("/api/connections/save", json=body).status_code == status


def test_save_connection_requires_csrf(client: TestClient) -> None:
    del client.headers["x-csrf-token"]
    body = {"plugin": "ctfd", "config": {"url": "https://ctf.example.com"}}
    assert client.post("/api/connections/save", json=body).status_code == 403
    assert not os.path.exists(client.app_module.CONNECTIONS_FILE)
