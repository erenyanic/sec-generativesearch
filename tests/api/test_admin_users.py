"""Security tests for the admin user-management surface.

Coverage:

- Two-tier guard: every route refuses without both ``X-API-Key`` AND
  ``X-Admin-Key``.
- ``POST /api/admin/users`` mints a single-use enrolment token bound
  to the requested username; refuses ``409 username_exists`` for an
  already-enrolled user.
- ``DELETE /api/admin/users/{user_id}`` wipes the vault.
- ``POST /api/admin/users/{user_id}/unlock`` clears the lockout state.
- ``503 user_tier_disabled`` envelope when the user store is missing.
"""

from __future__ import annotations

import base64
import os
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from sec_generative_search.api.dependencies import SESSION_COOKIE_NAME
from sec_generative_search.config.settings import reload_settings
from sec_generative_search.core.edgar_identity import InMemorySessionEdgarIdentityStore
from sec_generative_search.core.user_auth import (
    AccountRole,
    verify_enrolment_token,
)
from sec_generative_search.database.metadata import MetadataRegistry
from sec_generative_search.database.postgres import PostgresPool
from sec_generative_search.database.rate_counters import RateCounterStore
from sec_generative_search.database.sessions import SessionStore
from sec_generative_search.database.users import UserStore
from tests.conftest import KEY_RING, PostgresDatabase, enrol_account

_PEPPER = "pepper-not-a-secret"
_API_KEY = "test-api-key-not-a-secret"  # pragma: allowlist secret
_ADMIN_KEY = "test-admin-key-not-a-secret"  # pragma: allowlist secret


def _b64(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).rstrip(b"=").decode("ascii")


@pytest.fixture
def admin_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[None]:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "chroma").mkdir()
    for key in list(os.environ.keys()):
        if key.startswith(("API_", "DB_")):
            monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("API_KEY", _API_KEY)
    monkeypatch.setenv("API_ADMIN_KEY", _ADMIN_KEY)
    monkeypatch.setenv("API_AUTH_PEPPER", _PEPPER)
    monkeypatch.setenv("DB_CHROMA_PATH", "./chroma")
    reload_settings()
    yield
    reload_settings()


@pytest.fixture
def admin_app(admin_env: None, app_pool: PostgresPool, empty_tables: PostgresDatabase):
    from sec_generative_search.api.app import create_app

    app = create_app()
    registry = MetadataRegistry(app_pool)
    user_store = UserStore(registry, key_ring=KEY_RING)
    app.state.registry = registry
    app.state.session_store = SessionStore(registry)
    app.state.rate_counters = RateCounterStore(registry)
    app.state.edgar_identity_store = InMemorySessionEdgarIdentityStore(ttl_seconds=3600)
    app.state.encrypted_credential_store = None
    app.state.user_store = user_store

    class NoTasks:
        def cancel_tasks_of(self, _owner_id: int) -> int:
            return 0

    app.state.task_manager = NoTasks()
    yield app


@pytest.fixture
def admin_id(admin_app) -> int:
    """The one admin account, ``root``."""
    return _seed_user(admin_app, username="root", role=AccountRole.ADMIN)


@pytest.fixture
def admin_client(admin_app, admin_id: int) -> TestClient:
    """Signed in as ``root``; the shared keys are each test's to send."""
    return _client_of(admin_app, admin_id)


def _client_of(admin_app, user_id: int) -> TestClient:
    client = TestClient(admin_app, base_url="https://testserver")
    client.cookies.set(SESSION_COOKIE_NAME, admin_app.state.session_store.create(user_id))
    return client


def _admin_headers() -> dict[str, str]:
    return {"X-API-Key": _API_KEY, "X-Admin-Key": _ADMIN_KEY}


def _seed_user(admin_app, *, username: str = "alice", role: AccountRole = AccountRole.USER) -> int:
    store: UserStore = admin_app.state.user_store
    return enrol_account(store, username=username, role=role)


# ---------------------------------------------------------------------------
# Two-tier auth guard
# ---------------------------------------------------------------------------


@pytest.mark.security
class TestAdminTierGuard:
    def test_create_user_without_admin_key_rejected(self, admin_client: TestClient) -> None:
        r = admin_client.post(
            "/api/admin/users",
            json={"username": "alice"},
            headers={"X-API-Key": _API_KEY},
        )
        # Either 401 (no admin key) or 403 (admin key validation). Both
        # are valid refusals; the wire MUST reject without both keys.
        assert r.status_code in {401, 403}

    def test_create_user_without_any_key_rejected(self, admin_client: TestClient) -> None:
        r = admin_client.post(
            "/api/admin/users",
            json={"username": "alice"},
        )
        assert r.status_code == 401

    def test_create_user_with_only_admin_key_returns_401(self, admin_client: TestClient) -> None:
        """The two-tier order matters: api-key-missing should land BEFORE
        admin-key-validation so a leaked admin key alone cannot probe
        the destructive surface for shape information."""
        r = admin_client.post(
            "/api/admin/users",
            json={"username": "alice"},
            headers={"X-Admin-Key": _ADMIN_KEY},
        )
        assert r.status_code == 401


# ---------------------------------------------------------------------------
# Enrolment token mint
# ---------------------------------------------------------------------------


@pytest.mark.security
class TestCreateUserRoute:
    def test_happy_path_mints_token(self, admin_client: TestClient) -> None:
        r = admin_client.post(
            "/api/admin/users",
            json={"username": "alice"},
            headers=_admin_headers(),
        )
        assert r.status_code == 201
        body = r.json()
        assert body["username"] == "alice"
        # The token must verify under the deployment pepper.
        payload = verify_enrolment_token(body["enrolment_token"], _PEPPER)
        assert payload.username == "alice"
        assert body["expires_at"] == payload.expires_at
        assert payload.role is AccountRole.USER and body["role"] == "user"
        # enrol_url is a path only — no scheme or host — and the token is in the
        # fragment, which a browser never sends (SV-F16).
        assert body["enrol_url"].startswith("/enrol#token=")

    def test_existing_username_returns_409(self, admin_app, admin_client: TestClient) -> None:
        _seed_user(admin_app)
        r = admin_client.post(
            "/api/admin/users",
            json={"username": "alice"},
            headers=_admin_headers(),
        )
        assert r.status_code == 409
        assert r.json()["error"] == "username_exists"


# ---------------------------------------------------------------------------
# Roles and the last admin (D1; WI-2.1)
# ---------------------------------------------------------------------------


@pytest.mark.security
@pytest.mark.decision("D1")
class TestRoles:
    def test_an_invitation_can_carry_the_admin_role(self, admin_client: TestClient) -> None:
        r = admin_client.post(
            "/api/admin/users",
            json={"username": "alice", "role": "admin"},
            headers=_admin_headers(),
        )
        assert (r.status_code, r.json()["role"]) == (201, "admin")
        payload = verify_enrolment_token(r.json()["enrolment_token"], _PEPPER)
        assert payload.role is AccountRole.ADMIN

    @pytest.mark.parametrize("role", ["superuser", "", None, "ADMIN"])
    def test_an_unknown_role_is_refused(self, admin_client: TestClient, role: object) -> None:
        for path, body in (
            ("/api/admin/users", {"username": "alice", "role": role}),
            ("/api/admin/users/1/role", {"role": role}),
        ):
            assert admin_client.post(path, json=body, headers=_admin_headers()).status_code == 422

    def test_promote_and_demote(self, admin_app, admin_client: TestClient) -> None:
        store: UserStore = admin_app.state.user_store
        user_id = _seed_user(admin_app)
        for role in ("admin", "user"):
            r = admin_client.post(
                f"/api/admin/users/{user_id}/role", json={"role": role}, headers=_admin_headers()
            )
            assert (r.status_code, r.json()) == (200, {"user_id": user_id, "role": role})
            record = store.get_by_id(user_id)
            assert record is not None and record.role == role

    def test_the_last_admin_stays(self, admin_app, admin_client: TestClient, admin_id: int) -> None:
        user_id = admin_id
        for r in (
            admin_client.post(
                f"/api/admin/users/{user_id}/role", json={"role": "user"}, headers=_admin_headers()
            ),
            admin_client.delete(f"/api/admin/users/{user_id}", headers=_admin_headers()),
        ):
            assert (r.status_code, r.json()["error"]) == (409, "last_admin")
        record = admin_app.state.user_store.get_by_id(user_id)
        assert record is not None and record.role is AccountRole.ADMIN

    def test_an_unknown_account_is_404(self, admin_client: TestClient) -> None:
        r = admin_client.post(
            "/api/admin/users/99999/role", json={"role": "user"}, headers=_admin_headers()
        )
        assert (r.status_code, r.json()["error"]) == (404, "user_not_found")


@pytest.mark.security
@pytest.mark.decision("D28", "D3")
class TestTheRoleIsReadOnEveryRequest:
    """Rule A against PostgreSQL: an open session does not remember a role."""

    def test_a_demotion_and_a_promotion_count_from_the_next_request(self, admin_app) -> None:
        store: UserStore = admin_app.state.user_store
        _seed_user(admin_app, username="root", role=AccountRole.ADMIN)
        user_id = _seed_user(admin_app, role=AccountRole.ADMIN)
        client = _client_of(admin_app, user_id)

        def unlock() -> tuple[int, str | None]:
            r = client.post(f"/api/admin/users/{user_id}/unlock", headers=_admin_headers())
            return r.status_code, r.json().get("error")

        assert unlock() == (200, None)
        store.set_role(user_id, AccountRole.USER)
        assert unlock() == (403, "admin_required")
        store.set_role(user_id, AccountRole.ADMIN)
        assert unlock() == (200, None)
        store.delete_user(user_id)
        assert unlock() == (401, "session_required")

    def test_both_shared_keys_do_not_make_a_user_an_admin(self, admin_app) -> None:
        user = _client_of(admin_app, _seed_user(admin_app))
        r = user.post("/api/admin/users", json={"username": "eve"}, headers=_admin_headers())
        assert (r.status_code, r.json()["error"]) == (403, "admin_required")
        nobody = TestClient(admin_app, base_url="https://testserver")
        r = nobody.post("/api/admin/users", json={"username": "eve"}, headers=_admin_headers())
        assert (r.status_code, r.json()["error"]) == (401, "session_required")


# ---------------------------------------------------------------------------
# Delete + unlock
# ---------------------------------------------------------------------------


@pytest.mark.security
class TestDeleteUserRoute:
    def test_delete_happy_path(self, admin_app, admin_client: TestClient) -> None:
        user_id = _seed_user(admin_app)
        r = admin_client.delete(
            f"/api/admin/users/{user_id}",
            headers=_admin_headers(),
        )
        assert r.status_code == 200
        body = r.json()
        assert body["deleted"] is True
        assert body["user_id"] == user_id

    def test_delete_unknown_returns_404(self, admin_client: TestClient) -> None:
        r = admin_client.delete(
            "/api/admin/users/99999",
            headers=_admin_headers(),
        )
        assert r.status_code == 404
        assert r.json()["error"] == "user_not_found"


@pytest.mark.security
class TestUnlockUserRoute:
    def test_unlock_happy_path(self, admin_app, admin_client: TestClient) -> None:
        user_id = _seed_user(admin_app)
        store: UserStore = admin_app.state.user_store
        # Burn the bucket to lock the account.
        import contextlib

        from sec_generative_search.core.exceptions import AuthError

        for _ in range(10):
            with contextlib.suppress(AuthError):
                store.verify_login("alice", b"wrong-proof-xxxxxxxxxxxxxxxxxxxx")
        record = store.get_password_credential(user_id)
        assert record is not None and record.locked_until is not None
        # Admin unlock clears the state.
        r = admin_client.post(
            f"/api/admin/users/{user_id}/unlock",
            headers=_admin_headers(),
        )
        assert r.status_code == 200
        assert r.json()["unlocked"] is True
        record = store.get_password_credential(user_id)
        assert record is not None and record.locked_until is None

    def test_unlock_unknown_returns_404(self, admin_client: TestClient) -> None:
        r = admin_client.post(
            "/api/admin/users/99999/unlock",
            headers=_admin_headers(),
        )
        assert r.status_code == 404


# ---------------------------------------------------------------------------
# 503 user-tier-disabled
# ---------------------------------------------------------------------------


@pytest.mark.security
class TestAdminTierDisabled:
    def test_create_user_without_user_store_returns_503(
        self, admin_app, admin_client: TestClient
    ) -> None:
        admin_app.state.user_store = None
        r = admin_client.post(
            "/api/admin/users",
            json={"username": "alice"},
            headers=_admin_headers(),
        )
        assert r.status_code == 503
        assert r.json()["error"] == "user_tier_disabled"
