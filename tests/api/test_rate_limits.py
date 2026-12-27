"""Rate limits per account, failed sign-ins and the order of checks (D4, D25; WI-2.4).

What a count means is tested in ``tests/database/test_rate_counters.py``.
"""

from __future__ import annotations

import base64
import inspect
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from sec_generative_search.api.dependencies import (
    SESSION_COOKIE_NAME,
    enforce_route_role,
    get_current_session,
    require_session,
)
from sec_generative_search.api.limits import (
    AccountLimitMiddleware,
    AddressLimitMiddleware,
    SessionLookupMiddleware,
)
from sec_generative_search.api.middleware import (
    ContentSizeLimitMiddleware,
    CorrelationIdMiddleware,
    CrashMiddleware,
    OriginCheckMiddleware,
    SecurityHeadersMiddleware,
)
from sec_generative_search.api.policies import all_rate_categories
from sec_generative_search.config.settings import reload_settings
from sec_generative_search.core.correlation import get_correlation_id
from sec_generative_search.core.edgar_identity import InMemorySessionEdgarIdentityStore
from sec_generative_search.core.exceptions import AuthError, DatabaseUnavailableError
from sec_generative_search.core.user_auth import AccountRole
from sec_generative_search.database.metadata import MetadataRegistry
from sec_generative_search.database.postgres import PostgresPool
from sec_generative_search.database.rate_counters import RateCounterStore
from sec_generative_search.database.sessions import SessionStore
from sec_generative_search.database.users import UserStore
from tests.conftest import KEY_RING, MemoryRateCounters, PostgresDatabase, enrol_account, signed_in

pytestmark = [pytest.mark.security, pytest.mark.decision("D4", "D25")]

_FOREIGN = {"Sec-Fetch-Site": "cross-site", "Origin": "https://evil.example"}


def _b64(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).rstrip(b"=").decode("ascii")


class TestAccountLimit:
    """After sign-in a limit is the account's: any session, any address."""

    def _app(self, api_client_factory) -> FastAPI:
        return api_client_factory(API_RATE_LIMIT_SESSION="2").app

    @staticmethod
    def _use(client: TestClient) -> int:
        return client.delete("/api/session/edgar").status_code

    def test_one_account_never_uses_up_anothers(self, api_client_factory) -> None:
        app = self._app(api_client_factory)
        busy, other = signed_in(app, user_id=1), signed_in(app, user_id=2)
        assert [self._use(busy) for _ in range(3)] == [200, 200, 429]
        assert self._use(other) == 200

    def test_the_address_does_not_matter(self, api_client_factory) -> None:
        app = self._app(api_client_factory)
        answers = []
        for host in ("198.51.100.1", "198.51.100.2", "198.51.100.3"):
            client = signed_in(app)
            client._transport.client = (host, 1)
            answers.append(self._use(client))
        assert answers == [200, 200, 429]

    def test_an_admin_has_limits_like_anybody(self, api_client_factory) -> None:
        app = self._app(api_client_factory)
        one = signed_in(app, AccountRole.ADMIN, user_id=1)
        two = signed_in(app, AccountRole.ADMIN, user_id=2)
        assert [self._use(one) for _ in range(3)] == [200, 200, 429]
        assert self._use(two) == 200

    def test_the_refusal_says_how_long_and_nothing_about_whom(self, api_client_factory) -> None:
        client = signed_in(self._app(api_client_factory), user_id=4711)
        for _ in range(2):
            self._use(client)
        refused = client.delete("/api/session/edgar")
        assert refused.json()["error"] == "rate_limited"
        assert int(refused.headers["Retry-After"]) > 0
        assert refused.headers["Cache-Control"] == "no-store"
        assert "4711" not in refused.text

    def test_zero_switches_a_bucket_off(self, api_client_factory) -> None:
        app = api_client_factory(API_RATE_LIMIT_SESSION="0").app
        assert {self._use(signed_in(app)) for _ in range(50)} == {200}
        assert not app.state.rate_counters.counts


class TestNotCounted:
    def test_health_and_salt_lookups(self, api_client: TestClient) -> None:
        """The sign-in page looks up a salt on every load; five loads used to lock
        the whole organisation out (G-1.3)."""
        for _ in range(50):
            assert api_client.get("/api/health").status_code == 200
            # 503: this app has no accounts; what matters is that it is no 429.
            params = api_client.post("/api/auth/login-params", json={"username": "x"})
            assert params.status_code == 503
        assert not api_client.app.state.rate_counters.counts


class TestOrderOfChecks:
    """D25's order: cheap refusals first, and no check spends what a later one guards."""

    def test_the_layers(self, api_app) -> None:
        layers = [entry.cls for entry in api_app.user_middleware]
        assert layers[1:] == [
            CorrelationIdMiddleware,
            SecurityHeadersMiddleware,
            CrashMiddleware,
            ContentSizeLimitMiddleware,
            AddressLimitMiddleware,
            SessionLookupMiddleware,
            OriginCheckMiddleware,
            AccountLimitMiddleware,
        ]

    def test_every_bucket_of_the_table_has_a_limit(self, api_app) -> None:
        for entry in api_app.user_middleware:
            if entry.cls in (AddressLimitMiddleware, AccountLimitMiddleware):
                assert set(entry.kwargs["limits"]) == set(all_rate_categories())

    @pytest.fixture
    def trace(self, api_app, monkeypatch) -> list[str]:
        """What a request asked of the database, in order."""
        asked: list[str] = []
        sessions, counters = api_app.state.session_store, api_app.state.rate_counters
        resolve, hit = sessions.resolve, counters.hit
        monkeypatch.setattr(
            sessions, "resolve", lambda raw: asked.append("session") or resolve(raw)
        )
        monkeypatch.setattr(
            counters,
            "hit",
            lambda bucket, subject, *rest: (
                asked.append(str(subject)) or hit(bucket, subject, *rest)
            ),
        )
        return asked

    def test_an_oversize_body_asks_the_database_nothing(self, api_app, trace) -> None:
        client, big = signed_in(api_app), b"x" * 200_000
        trace.clear()
        for path in ("/api/auth/login", "/api/session/edgar"):
            assert client.post(path, content=big).status_code == 413
        assert trace == []

    def test_a_foreign_request_spends_nothing_of_the_account(self, api_app, trace) -> None:
        client = signed_in(api_app)
        trace.clear()
        assert client.delete("/api/session/edgar", headers=_FOREIGN).status_code == 403
        assert trace == ["session"]
        trace.clear()
        assert client.delete("/api/session/edgar").status_code == 200
        assert trace == ["session", "account"]

    def test_a_route_before_sign_in_counts_the_address_and_reads_no_session(
        self, api_app, trace
    ) -> None:
        client = signed_in(api_app)
        trace.clear()
        assert client.post("/api/auth/enrol", json={}).status_code == 422
        assert trace == ["address"]

    def test_without_a_session_nothing_is_counted(self, api_client, trace) -> None:
        assert api_client.get("/api/status/").status_code == 401
        api_client.cookies.set(SESSION_COOKIE_NAME, "made-up")
        assert api_client.get("/api/status/").status_code == 401
        assert trace == ["session"]


class TestChecksHaveTheirOwnThreads:
    def test_they_never_use_the_routes_threads(self, api_app, monkeypatch) -> None:
        """Slow routes may use up the shared pool; the checks must still answer.
        Their log lines carry the request's ID."""
        seen: list[tuple[str, str, str | None]] = []

        def trace(store: object, method: str) -> None:
            real = getattr(store, method)

            def traced(*args: object) -> object:
                thread = threading.current_thread().name
                seen.append((method, thread.partition("_")[0], get_correlation_id()))
                return real(*args)

            monkeypatch.setattr(store, method, traced)

        trace(api_app.state.session_store, "resolve")
        trace(api_app.state.rate_counters, "hit")
        trace(api_app.state.rate_counters, "give_back")
        client = signed_in(api_app)
        seen.clear()
        headers = {"X-Request-ID": "check-1234"}
        assert client.delete("/api/session/edgar", headers=headers).status_code == 200
        assert client.post("/api/auth/login", json={}, headers=headers).status_code == 422
        expected = ["resolve", "hit", "hit", "give_back"]
        assert seen == [(name, "request-check", "check-1234") for name in expected]

    def test_the_role_gate_takes_no_thread(self) -> None:
        for dependency in (enforce_route_role, require_session, get_current_session):
            assert inspect.iscoroutinefunction(dependency), dependency.__name__


@pytest.mark.decision("D74")
class TestOutage:
    """What cannot be checked does not pass."""

    @pytest.mark.parametrize("broken", ["session", "counter"])
    def test_it_is_503_with_the_headers_of_any_answer(self, api_app, monkeypatch, broken) -> None:
        def down(*_args: object) -> None:
            raise DatabaseUnavailableError("x", details="SQLSTATE none (PoolTimeout).")

        client = signed_in(api_app)
        if broken == "session":
            monkeypatch.setattr(api_app.state.session_store, "resolve", down)
        else:
            monkeypatch.setattr(api_app.state.rate_counters, "hit", down)
        answer = client.delete("/api/session/edgar")
        assert (answer.status_code, answer.json()["error"]) == (503, "database_unavailable")
        assert answer.headers["Retry-After"] == "5"
        assert answer.headers["X-Request-ID"] and answer.headers["X-Frame-Options"] == "DENY"
        assert "set-cookie" not in answer.headers and "SQLSTATE" not in answer.text

    def test_a_route_before_sign_in_too(self, api_client, monkeypatch) -> None:
        def down(*_args: object) -> None:
            raise DatabaseUnavailableError("x", details="SQLSTATE none (PoolTimeout).")

        monkeypatch.setattr(api_client.app.state.rate_counters, "hit", down)
        assert api_client.delete("/api/auth/session").status_code == 503
        assert api_client.get("/api/health").status_code == 200

    def test_without_counters_nothing_passes(self, api_app) -> None:
        del api_app.state.rate_counters
        client = signed_in(api_app)
        assert client.delete("/api/session/edgar").status_code == 500


# ---------------------------------------------------------------------------
# Failed sign-ins, on the real stores
# ---------------------------------------------------------------------------


@pytest.fixture
def login_env(tmp_path: Path, clean_env: pytest.MonkeyPatch) -> Iterator[pytest.MonkeyPatch]:
    clean_env.chdir(tmp_path)
    clean_env.setenv("API_AUTH_PEPPER", "pepper-not-a-secret")
    reload_settings()
    yield clean_env
    reload_settings()


def _login_app(pool: PostgresPool) -> FastAPI:
    from sec_generative_search.api.app import create_app

    app = create_app()
    registry = MetadataRegistry(pool)
    app.state.registry = registry
    app.state.session_store = SessionStore(registry)
    app.state.rate_counters = RateCounterStore(registry)
    app.state.user_store = UserStore(registry, key_ring=KEY_RING)
    app.state.edgar_identity_store = InMemorySessionEdgarIdentityStore(ttl_seconds=3600)
    app.state.encrypted_credential_store = None
    return app


@pytest.fixture
def login_app(login_env, app_pool: PostgresPool, empty_tables: PostgresDatabase) -> FastAPI:
    app = _login_app(app_pool)
    enrol_account(app.state.user_store, username="alice")
    enrol_account(app.state.user_store, username="root", role=AccountRole.ADMIN)
    return app


def _attempt(app: FastAPI, username: str, *, right: bool, host: str = "198.51.100.1") -> int:
    client = TestClient(app, base_url="https://testserver", client=(host, 1))
    proof = _b64((b"a" if right else b"w") * 32)
    body = {"username": username, "auth_proof": proof}
    return client.post("/api/auth/login", json=body).status_code


class TestFailedSignIns:
    def test_a_sign_in_that_works_is_not_counted(self, login_app) -> None:
        """More people than the address limit allows, from one office."""
        assert {_attempt(login_app, "alice", right=True) for _ in range(25)} == {200}

    @pytest.mark.parametrize("username", ["alice", "root", "nobody"])
    def test_three_failures_per_username_from_any_address(self, login_app, username) -> None:
        """An admin is not exempt, and an unknown name answers like a known one."""
        answers = [
            _attempt(login_app, username, right=False, host=f"198.51.100.{i}") for i in range(4)
        ]
        assert answers == [401, 401, 401, 429]
        if username != "nobody":
            assert _attempt(login_app, username, right=True) == 429
        assert _attempt(login_app, "somebody-else", right=False) == 401

    def test_guesses_at_the_same_moment_do_not_pass_together(self, login_app) -> None:
        with ThreadPoolExecutor(8) as workers:
            answers = list(
                workers.map(lambda _: _attempt(login_app, "alice", right=False), range(16))
            )
        assert (answers.count(401), answers.count(429)) == (3, 13)

    def test_many_usernames_from_one_address(self, login_app) -> None:
        answers = [_attempt(login_app, f"guess{i}", right=False) for i in range(21)]
        assert answers == [401] * 20 + [429]
        assert _attempt(login_app, "alice", right=True) == 429
        assert _attempt(login_app, "alice", right=True, host="198.51.100.2") == 200

    def test_a_refused_or_malformed_attempt_does_not_use_up_the_address(self, login_app) -> None:
        answers = [_attempt(login_app, "alice", right=False) for _ in range(40)]
        assert answers.count(401) == 3
        client = TestClient(login_app, base_url="https://testserver", client=("198.51.100.1", 1))
        for _ in range(40):
            assert client.post("/api/auth/login", json={}).status_code == 422
        assert _attempt(login_app, "root", right=True) == 200

    def test_a_restart_forgets_nothing(self, login_app, app_pool: PostgresPool) -> None:
        for _ in range(3):
            _attempt(login_app, "alice", right=False)
        assert _attempt(_login_app(app_pool), "alice", right=True) == 429

    def test_an_admin_unlock_ends_the_wait_too(self, login_app) -> None:
        store: UserStore = login_app.state.user_store
        for _ in range(10):
            with suppress(AuthError):
                store.verify_login("alice", b"w" * 32)
        for _ in range(3):
            assert _attempt(login_app, "alice", right=True) == 401, "locked"
        assert _attempt(login_app, "alice", right=True) == 429
        user = store.get_by_username("alice")
        assert user is not None and store.unlock(user.id)
        assert _attempt(login_app, "alice", right=True) == 200

    def test_zero_switches_either_limit_off(self, login_env, login_app, app_pool) -> None:
        login_env.setenv("API_RATE_LIMIT_LOGIN", "0")
        login_env.setenv("API_RATE_LIMIT_LOGIN_PER_USERNAME", "0")
        reload_settings()
        app = _login_app(app_pool)
        app.state.rate_counters = MemoryRateCounters()
        assert {_attempt(app, "nobody", right=False) for _ in range(30)} == {401}
        assert not app.state.rate_counters.counts
