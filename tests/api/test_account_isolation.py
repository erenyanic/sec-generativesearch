"""One account never reaches another's rows (rule ID; D28, D3; WI-2.3).

Two people sign in through the routes, on the real stores in PostgreSQL, and each tries
to reach what belongs to the other: the vault, the password, the sessions, the EDGAR
identity and the ingest tasks.  No route takes an account's ID from the request except
the admin ones, so what is left to try is one's own session with the other's data.
"""

from __future__ import annotations

import base64
import os
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from sec_generative_search.api.dependencies import SESSION_COOKIE_NAME
from sec_generative_search.api.tasks import TaskInfo, TaskState
from sec_generative_search.config.settings import reload_settings
from sec_generative_search.core.edgar_identity import InMemorySessionEdgarIdentityStore
from sec_generative_search.core.security import session_key
from sec_generative_search.core.user_auth import AccountRole
from sec_generative_search.database import MetadataRegistry
from sec_generative_search.database.postgres import PostgresPool
from sec_generative_search.database.rate_counters import RateCounterStore
from sec_generative_search.database.sessions import SessionStore
from sec_generative_search.database.users import UserStore
from tests.conftest import KEY_RING, LOCKED_KEY, PostgresDatabase, enrol_account, vault_blob

pytestmark = [pytest.mark.security, pytest.mark.decision("D28", "D3")]


def _b64(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).rstrip(b"=").decode("ascii")


class _Tasks:
    """The task manager's lookups; starting real ingests is not this test's subject."""

    def __init__(self) -> None:
        self.rows: dict[str, TaskInfo] = {}
        self.cancelled: list[str] = []

    def plant(self, task_id: str, owner_id: int) -> str:
        info = TaskInfo(task_id=task_id, tickers=["AAPL"], form_types=["10-K"], owner_id=owner_id)
        info.state = TaskState.RUNNING
        self.rows[task_id] = info
        return task_id

    def get_task(self, task_id: str) -> TaskInfo | None:
        return self.rows.get(task_id)

    def list_tasks(self) -> list[TaskInfo]:
        return list(self.rows.values())

    def list_tasks_for_owner(self, owner_id: int) -> list[TaskInfo]:
        return [row for row in self.rows.values() if row.owner_id == owner_id]

    def cancel_task(self, task_id: str) -> bool:
        self.cancelled.append(task_id)
        return True


@pytest.fixture
def app(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    app_pool: PostgresPool,
    empty_tables: PostgresDatabase,
) -> Iterator:
    from sec_generative_search.api.app import create_app

    monkeypatch.chdir(tmp_path)
    for key in list(os.environ):
        if key.startswith(("API_", "DB_")):
            monkeypatch.delenv(key)
    monkeypatch.setenv("API_AUTH_PEPPER", "pepper-not-a-secret")
    reload_settings()
    app = create_app()
    registry = MetadataRegistry(app_pool)
    app.state.registry = registry
    app.state.session_store = SessionStore(registry)
    app.state.rate_counters = RateCounterStore(registry)
    app.state.user_store = UserStore(registry, key_ring=KEY_RING)
    app.state.edgar_identity_store = InMemorySessionEdgarIdentityStore(ttl_seconds=3600)
    app.state.encrypted_credential_store = None
    app.state.task_manager = _Tasks()
    yield app
    reload_settings()


class _Person:
    def __init__(self, app, username: str, role: AccountRole = AccountRole.USER) -> None:
        self.username = username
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

    def sign_in(self) -> dict:
        r = self.client.post(
            "/api/auth/login", json={"username": self.username, "auth_proof": _b64(self.proof)}
        )
        assert (r.status_code, r.headers["cache-control"]) == (200, "no-store")
        return r.json()


@pytest.fixture
def alice(app) -> _Person:
    return _Person(app, "alice")


@pytest.fixture
def bob(app) -> _Person:
    return _Person(app, "bob")


def test_each_gets_and_writes_only_their_own_vault(app, alice: _Person, bob: _Person) -> None:
    assert alice.sign_in()["ciphertext_vault"] == _b64(alice.vault)
    assert bob.sign_in()["ciphertext_vault"] == _b64(bob.vault)
    # Naming the other account in the body or the address changes nothing.
    written = vault_blob(b"written by bob", nonce=b"j" * 12)
    r = bob.client.post(
        f"/api/auth/vault?user_id={alice.id}",
        json={"ciphertext_vault": _b64(written), "replaces": _b64(b"i" * 12)},
    )
    assert r.status_code == 200
    assert alice.sign_in()["ciphertext_vault"] == _b64(alice.vault)
    assert bob.sign_in()["ciphertext_vault"] == _b64(written)


@pytest.mark.decision("D8")
def test_a_page_load_gets_ones_own_vault_and_piece(app, alice: _Person, bob: _Person) -> None:
    for person in (alice, bob):
        signed_in = person.sign_in()
        loaded = person.client.get(f"/api/auth/vault?user_id={alice.id}").json()
        assert loaded == {
            "user_id": person.id,
            "username": person.username,
            "ciphertext_vault": _b64(person.vault),
            "vault_unlock": signed_in["vault_unlock"],
        }


def test_a_password_change_needs_ones_own_password(app, alice: _Person, bob: _Person) -> None:
    alice.sign_in()
    bob.sign_in()
    body = {
        "auth_proof_old": _b64(alice.proof),
        "auth_proof_new": _b64(b"n" * 32),
        "salt_m": _b64(b"t" * 16),
        "kdf_algo": "pbkdf2-sha256",
        "pbkdf2_iterations": 600_000,
        "locked_data_key": _b64(LOCKED_KEY),
    }
    # Bob's session with Alice's password: checked against Bob's account.
    assert bob.client.post("/api/auth/password", json=body).status_code == 401
    alice.sign_in()
    bob.sign_in()


def test_signing_out_everywhere_ends_ones_own_sessions(app, alice: _Person, bob: _Person) -> None:
    alice.sign_in()
    bob.sign_in()
    assert bob.client.delete("/api/auth/sessions").json() == {"ended": 1}
    assert bob.client.get("/api/ingest/tasks").status_code == 401
    assert alice.client.get("/api/ingest/tasks").status_code == 200


def test_the_edgar_identity_stays_with_its_person(app, alice: _Person, bob: _Person) -> None:
    alice.sign_in()
    bob.sign_in()
    identity = {"name": "Alice", "email": "alice@example.com"}
    assert alice.client.post("/api/session/edgar", json=identity).status_code in {200, 201}
    assert bob.client.delete("/api/session/edgar").json() == {"cleared": False}
    key = session_key(alice.client.cookies[SESSION_COOKIE_NAME])
    assert app.state.edgar_identity_store.get(key) is not None


def test_a_task_is_its_owners_and_the_admins(app, alice: _Person, bob: _Person) -> None:
    root = _Person(app, "root", AccountRole.ADMIN)
    for person in (alice, bob, root):
        person.sign_in()
    tasks: _Tasks = app.state.task_manager
    hers = tasks.plant("a" * 32, alice.id)
    his = tasks.plant("b" * 32, bob.id)

    def listed(person: _Person) -> set[str]:
        return {t["task_id"] for t in person.client.get("/api/ingest/tasks").json()["tasks"]}

    assert (listed(alice), listed(bob), listed(root)) == ({hers}, {his}, {hers, his})
    # Not found, like a task that never was: the answer does not confirm that it exists.
    foreign = bob.client.get(f"/api/ingest/tasks/{hers}")
    missing = bob.client.get(f"/api/ingest/tasks/{'c' * 32}")
    assert foreign.status_code == missing.status_code == 404
    assert foreign.text.replace(hers, "") == missing.text.replace("c" * 32, "")
    assert bob.client.delete(f"/api/ingest/tasks/{hers}").status_code == 404
    assert tasks.cancelled == []
    assert root.client.delete(f"/api/ingest/tasks/{hers}").status_code == 200
    assert tasks.cancelled == [hers]
