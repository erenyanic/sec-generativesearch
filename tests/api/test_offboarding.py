"""Offboarding from the admin routes, on the real stores (D65, D1, D3; WI-2.8).

An admin disables, enables and deletes accounts and issues reset links.  What a person
loses is looked at from their own browser and in the database itself.
"""

from __future__ import annotations

import base64
import logging
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from psycopg import sql

from sec_generative_search.api.dependencies import SESSION_COOKIE_NAME
from sec_generative_search.config.settings import reload_settings
from sec_generative_search.core.edgar_identity import (
    EdgarIdentity,
    InMemorySessionEdgarIdentityStore,
)
from sec_generative_search.core.logging import LOGGER_NAME
from sec_generative_search.core.security import session_key
from sec_generative_search.core.user_auth import AccountRole, verify_enrolment_token
from sec_generative_search.database import MetadataRegistry
from sec_generative_search.database.chats import ChatStore
from sec_generative_search.database.postgres import PostgresPool
from sec_generative_search.database.rate_counters import RateCounterStore
from sec_generative_search.database.sessions import SessionStore
from sec_generative_search.database.users import UserStore
from tests.conftest import KEY_RING, PostgresDatabase, enrol_account, use_link, vault_blob

pytestmark = [pytest.mark.security, pytest.mark.decision("D65")]

_PEPPER = "pepper-not-a-secret"


def _b64(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).rstrip(b"=").decode("ascii")


class _Tasks:
    """Which accounts' ingests were cancelled; the real thing is in ``test_task_manager.py``."""

    def __init__(self) -> None:
        self.cancelled: list[int] = []

    def cancel_tasks_of(self, owner_id: int) -> int:
        self.cancelled.append(owner_id)
        return 1


@pytest.fixture
def app(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    app_pool: PostgresPool,
    empty_tables: PostgresDatabase,
) -> Iterator[FastAPI]:
    from sec_generative_search.api.app import create_app

    monkeypatch.chdir(tmp_path)
    for key in list(os.environ):
        if key.startswith(("API_", "DB_")):
            monkeypatch.delenv(key)
    monkeypatch.setenv("API_AUTH_PEPPER", _PEPPER)
    reload_settings()
    app = create_app()
    registry = MetadataRegistry(app_pool)
    app.state.registry = registry
    app.state.session_store = SessionStore(registry)
    app.state.rate_counters = RateCounterStore(registry)
    app.state.user_store = UserStore(registry, key_ring=KEY_RING)
    app.state.chat_store = ChatStore(registry)
    app.state.edgar_identity_store = InMemorySessionEdgarIdentityStore(ttl_seconds=3600)
    app.state.task_manager = _Tasks()
    yield app
    reload_settings()


class _Person:
    """An account and one browser."""

    def __init__(self, app: FastAPI, username: str, role: AccountRole = AccountRole.USER) -> None:
        self.app, self.username = app, username
        self.proof = username.encode().ljust(32, b"p")
        self.vault = vault_blob(b"vault of " + username.encode())
        self.id = enrol_account(
            app.state.user_store,
            username=username,
            role=role,
            auth_proof=self.proof,
            ciphertext_vault=self.vault,
        )
        self.client = TestClient(app, base_url="https://testserver")
        assert self.sign_in().status_code == 200

    def sign_in(self) -> Any:
        body = {"username": self.username, "auth_proof": _b64(self.proof)}
        return self.client.post("/api/auth/login", json=body)

    def chat(self, text: str) -> None:
        turn = {
            "turn_id": str(uuid4()),
            "question": _b64(vault_blob(b"q " + text.encode())),
            "answer": _b64(vault_blob(b"a " + text.encode())),
            "starts": True,
        }
        stored = self.client.post(f"/api/chats/{uuid4()}/turns", json=turn)
        assert stored.status_code == 201


@pytest.fixture
def root(app: FastAPI) -> _Person:
    return _Person(app, "root", AccountRole.ADMIN)


@pytest.fixture
def alice(app: FastAPI) -> _Person:
    return _Person(app, "alice")


def _error(response: Any) -> tuple[int, str]:
    return response.status_code, response.json()["error"]


def _everything(app: FastAPI) -> str:
    """Every row of every table as text: what a dump of the database holds."""
    with app.state.registry.pool.connection() as conn:
        names = [
            name
            for (name,) in conn.execute(
                "SELECT tablename FROM pg_tables WHERE schemaname = 'public'"
            ).fetchall()
        ]
        assert {"users", "chat_turns", "former_data_keys", "sessions"} <= set(names)
        return "\n".join(
            f"{name}: {row[0]}"
            for name in names
            for row in conn.execute(
                sql.SQL("SELECT t::text FROM {} t").format(sql.Identifier(name))
            ).fetchall()
        )


def test_after_disable_no_session_works_and_no_new_one_starts(
    app: FastAPI, root: _Person, alice: _Person
) -> None:
    old = alice.client.cookies[SESSION_COOKIE_NAME]
    phone = TestClient(app, base_url="https://testserver")
    phone.cookies.set(SESSION_COOKIE_NAME, app.state.session_store.create(alice.id))
    for browser in (alice.client, phone):
        assert browser.get("/api/auth/vault").status_code == 200

    done = root.client.post(f"/api/admin/users/{alice.id}/disable")
    assert (done.status_code, done.json()) == (200, {"user_id": alice.id, "disabled": True})
    for browser in (alice.client, phone):
        for path in ("/api/auth/vault", "/api/chats", "/api/status/"):
            assert _error(browser.get(path)) == (401, "session_required")
    # The unlocking pieces went with the rows, so a kept browser copy is worthless (D8).
    with app.state.registry.pool.connection() as conn:
        assert conn.execute("SELECT DISTINCT user_id FROM sessions").fetchall() == [(root.id,)]
    # The right password gets the answer that a wrong one gets.
    refused = alice.sign_in()
    alice.proof, right = b"w" * 32, alice.proof
    wrong = alice.sign_in()
    assert _error(refused) == (401, "login_refused")
    assert refused.json() == wrong.json()
    assert "set-cookie" not in refused.headers
    # And the admin's own session goes on.
    assert root.client.get("/api/admin/users").status_code == 200

    undone = root.client.post(f"/api/admin/users/{alice.id}/enable")
    assert undone.json() == {"user_id": alice.id, "disabled": False}
    # Reversible: the same password opens the same vault. The old session stays dead.
    alice.client.cookies.set(SESSION_COOKIE_NAME, old)
    assert alice.client.get("/api/auth/vault").status_code == 401
    alice.client.cookies.clear()
    alice.proof = right
    assert alice.sign_in().json()["ciphertext_vault"] == _b64(alice.vault)


def test_disable_keeps_the_chats_and_drops_what_is_only_in_memory(
    app: FastAPI, root: _Person, alice: _Person
) -> None:
    alice.chat("kept")
    identities = app.state.edgar_identity_store
    keys = {p.id: session_key(p.client.cookies[SESSION_COOKIE_NAME]) for p in (root, alice)}
    for person in (root, alice):
        identities.set(keys[person.id], EdgarIdentity("N", "n@example.com"), user_id=person.id)
    assert root.client.post(f"/api/admin/users/{alice.id}/disable").status_code == 200
    assert identities.get(keys[alice.id]) is None
    assert identities.get(keys[root.id]) is not None
    assert app.state.task_manager.cancelled == [alice.id]
    root.client.post(f"/api/admin/users/{alice.id}/enable")
    alice.sign_in()
    assert alice.client.get("/api/chats").json()["total"] == 1


def test_after_delete_nothing_of_the_person_is_left_to_decrypt(
    app: FastAPI, root: _Person, alice: _Person
) -> None:
    """The vault, every copy of the data key (escrow and the one of a forgotten
    password included), the chats, the sessions and an open link."""
    store: UserStore = app.state.user_store
    alice.chat("before the forgotten password")
    new = {"auth_proof": b"n" * 32, "ciphertext_vault": alice.vault, "salt_m": b"z" * 16}
    use_link(store, store.recover("alice"), **new)
    alice.proof = b"n" * 32
    alice.sign_in()
    alice.chat("after it")
    store.store_escrow_copy(alice.id, b"\x01" + b"escrow".ljust(416, b"e"))
    store.recover("alice")
    root.chat("the admin's own")

    blobs = (alice.vault, b"\x01" + b"escrow".ljust(416, b"e"), vault_blob(b"q after it"))
    marks = ("alice", *(blob.hex() for blob in blobs))
    before = _everything(app)
    assert all(mark in before for mark in marks)
    for table in ("former_data_keys", "pending_accounts", "password_credentials"):
        assert f"{table}: " in before

    done = root.client.delete(f"/api/admin/users/{alice.id}")
    assert done.json() == {"deleted": True, "user_id": alice.id}
    after = _everything(app)
    assert not [mark for mark in marks if mark in after]
    for table in ("former_data_keys", "pending_accounts"):
        assert f"{table}: " not in after
    with app.state.registry.pool.connection() as conn:
        for (table,) in conn.execute(
            "SELECT conrelid::regclass::text FROM pg_constraint "
            "WHERE confrelid = 'users'::regclass AND confdeltype = 'c'"
        ).fetchall():
            owners = conn.execute(f"SELECT DISTINCT user_id FROM {table}").fetchall()  # noqa: S608
            assert owners in ([], [(root.id,)]), table
    assert app.state.task_manager.cancelled == [alice.id]
    assert _error(alice.client.get("/api/auth/vault")) == (401, "session_required")
    assert _error(alice.sign_in()) == (401, "login_refused")
    assert root.client.get("/api/chats").json()["total"] == 1


@pytest.mark.decision("D1")
def test_the_last_admin_in_use_is_neither_disabled_nor_left_alone(
    app: FastAPI, root: _Person, alice: _Person
) -> None:
    assert _error(root.client.post(f"/api/admin/users/{root.id}/disable")) == (409, "last_admin")
    second = _Person(app, "second", AccountRole.ADMIN)
    assert root.client.post(f"/api/admin/users/{second.id}/disable").status_code == 200
    # A disabled admin is no admin: root is the last one again.
    for refused in (
        root.client.post(f"/api/admin/users/{root.id}/disable"),
        root.client.delete(f"/api/admin/users/{root.id}"),
        root.client.post(f"/api/admin/users/{root.id}/role", json={"role": "user"}),
    ):
        assert _error(refused) == (409, "last_admin")
    assert app.state.task_manager.cancelled == [second.id]
    assert root.client.get("/api/admin/users").status_code == 200


def test_an_unknown_account_is_404_and_nothing_is_cancelled(app: FastAPI, root: _Person) -> None:
    for action in ("disable", "enable", "reset-link"):
        r = root.client.post(f"/api/admin/users/99999/{action}")
        assert _error(r) == (404, "user_not_found"), action
    assert _error(root.client.delete("/api/admin/users/99999")) == (404, "user_not_found")
    assert app.state.task_manager.cancelled == []


def test_the_list_shows_each_account_and_nothing_secret(
    app: FastAPI, root: _Person, alice: _Person
) -> None:
    store: UserStore = app.state.user_store
    bob = _Person(app, "bob")
    store.invite("carol", AccountRole.USER)
    for _ in range(10):
        with pytest.raises(Exception, match="refused"):
            store.verify_login("alice", b"w" * 32)
    root.client.post(f"/api/admin/users/{bob.id}/disable")

    listed = root.client.get("/api/admin/users")
    assert listed.headers["cache-control"] == "no-store"
    rows = {row["username"]: row for row in listed.json()["users"]}
    # An invitation that nobody used is not an account.
    assert list(rows) == ["alice", "bob", "root"]
    assert set(rows["alice"]) == {
        "id",
        "username",
        "role",
        "created_at",
        "last_login",
        "locked_until",
        "disabled_at",
    }
    assert [rows[name]["role"] for name in rows] == ["user", "user", "admin"]
    assert [bool(rows[name]["locked_until"]) for name in rows] == [True, False, False]
    assert [bool(rows[name]["disabled_at"]) for name in rows] == [False, True, False]
    assert all(row["last_login"] for row in rows.values())
    assert _error(bob.client.get("/api/admin/users")) == (401, "session_required")


def test_the_reset_link_is_the_server_commands_and_changes_nothing_until_used(
    app: FastAPI, root: _Person, alice: _Person, caplog: pytest.LogCaptureFixture
) -> None:
    alice.chat("old")
    package = logging.getLogger(LOGGER_NAME)
    propagate, package.propagate = package.propagate, True
    try:
        with caplog.at_level(logging.DEBUG):
            made = root.client.post(f"/api/admin/users/{alice.id}/reset-link")
    finally:
        package.propagate = propagate
    assert (made.status_code, made.headers["cache-control"]) == (201, "no-store")
    link = made.json()
    token = link["enrolment_token"]
    assert link["enrol_url"] == f"/enrol#token={token}"
    payload = verify_enrolment_token(token, _PEPPER)
    assert (payload.username, payload.role) == ("alice", AccountRole.USER)
    # Its own audit line says who asked, and never the link.
    (line,) = {r.message for r in caplog.records if "account_reset_link_minted" in r.message}
    assert f"user_id={alice.id} by={root.id}" in line
    assert token not in caplog.text and "alice" not in line

    assert alice.client.get("/api/chats").json()["total"] == 1
    assert alice.sign_in().status_code == 200

    body = {
        "token": token,
        "salt_m": _b64(b"r" * 16),
        "auth_proof": _b64(b"r" * 32),
        "ciphertext_vault": _b64(vault_blob(b"empty")),
        "locked_data_key": _b64(b"\x01" + b"r" * 60),
        "kdf_algo": "pbkdf2-sha256",
        "pbkdf2_iterations": 600_000,
    }
    assert root.client.post("/api/auth/enrol", json=body).status_code == 201
    assert _error(alice.client.get("/api/chats")) == (401, "session_required")
    assert _error(alice.sign_in()) == (401, "login_refused")
    alice.proof = b"r" * 32
    assert alice.sign_in().json()["ciphertext_vault"] == _b64(vault_blob(b"empty"))


def test_a_reset_link_cannot_empty_the_vault_of_a_disabled_account(
    app: FastAPI, root: _Person, alice: _Person
) -> None:
    """Disable can be undone, so whoever holds an open link must not undo it for good."""
    open_link = root.client.post(f"/api/admin/users/{alice.id}/reset-link").json()
    root.client.post(f"/api/admin/users/{alice.id}/disable")
    refused = root.client.post(f"/api/admin/users/{alice.id}/reset-link")
    assert _error(refused) == (409, "account_disabled")
    body = {
        "token": open_link["enrolment_token"],
        "salt_m": _b64(b"r" * 16),
        "auth_proof": _b64(b"r" * 32),
        "ciphertext_vault": _b64(vault_blob(b"empty")),
        "locked_data_key": _b64(b"\x01" + b"r" * 60),
        "kdf_algo": "pbkdf2-sha256",
        "pbkdf2_iterations": 600_000,
    }
    assert root.client.post("/api/auth/enrol", json=body).status_code == 409
    root.client.post(f"/api/admin/users/{alice.id}/enable")
    # Not even afterwards.
    assert root.client.post("/api/auth/enrol", json=body).status_code == 409
    assert alice.sign_in().json()["ciphertext_vault"] == _b64(alice.vault)


@pytest.mark.decision("D2")
def test_another_site_cannot_offboard_anybody(root: _Person, alice: _Person) -> None:
    foreign = {"Sec-Fetch-Site": "cross-site"}
    base = f"/api/admin/users/{alice.id}"
    for r in (
        root.client.post(f"{base}/disable", headers=foreign),
        root.client.post(f"{base}/enable", headers=foreign),
        root.client.post(f"{base}/reset-link", headers=foreign),
        root.client.delete(base, headers=foreign),
    ):
        assert _error(r) == (403, "cross_site_request")
    assert alice.client.get("/api/auth/vault").status_code == 200
