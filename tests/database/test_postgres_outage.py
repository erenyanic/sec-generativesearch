"""PostgreSQL slow or gone: fail fast, sign nobody out, recover alone (D74; WI-1.6).

The fault tests run the real API (its lifespan, its pool, its middleware) and take the
server away in four ways: the connection is cut, the server answers nothing at all, its
name stops resolving as well, as a stopped container's does (these through a small TCP
proxy, so they run beside the rest of the suite), and the server itself is stopped.

The last one stops the whole server, so it runs alone, in a step of its own in CI's
``postgres`` job, and only where ``SEC_GS_TEST_POSTGRES_CONTAINER`` names the container
to stop.
"""

from __future__ import annotations

import ast
import asyncio
import base64
import contextlib
import importlib
import logging
import os
import secrets
import socket
import subprocess
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import psycopg
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from psycopg import errors
from psycopg_pool import PoolTimeout

from sec_generative_search.api.errors import database_error as api_database_error
from sec_generative_search.api.errors import install_error_handlers
from sec_generative_search.config.settings import DatabaseSettings, reload_settings
from sec_generative_search.core.exceptions import DatabaseError, DatabaseUnavailableError
from sec_generative_search.core.user_auth import SALT_BYTES
from sec_generative_search.database import postgres
from tests.conftest import LOCKED_KEY, PostgresDatabase, enrol_account, vault_blob

pytestmark = [pytest.mark.security, pytest.mark.decision("D074")]

_CONTAINER = "SEC_GS_TEST_POSTGRES_CONTAINER"
_TOOL = "SEC_GS_TEST_CONTAINER_TOOL"
# "Within about 2 s": the pool's wait, plus a busy test machine.
_ANSWER_SECONDS = 4.0
_RECOVERY_SECONDS = 15.0
_PROOF = b"p" * 32
_STORED_KEY = "stored-key-no-answer-may-carry"


def _b64(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).rstrip(b"=").decode("ascii")


# ---------------------------------------------------------------------------
# Taking the server away
# ---------------------------------------------------------------------------


class _Proxy:
    """A TCP proxy to the server that can drop every connection, or pass nothing on."""

    def __init__(self, host: str, port: int) -> None:
        self._upstream = (host, port)
        self._flowing = threading.Event()
        self._flowing.set()
        self._lock = threading.Lock()
        self._open: list[socket.socket] = []
        self._listener: socket.socket | None = None
        self.port = 0
        self._listen()

    def _listen(self) -> None:
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", self.port))
        listener.listen(64)
        self.port = listener.getsockname()[1]
        self._listener = listener
        threading.Thread(target=self._accept, args=(listener,), daemon=True).start()

    def _accept(self, listener: socket.socket) -> None:
        while True:
            try:
                client, _ = listener.accept()
            except OSError:
                return
            self._flowing.wait()
            try:
                server = socket.create_connection(self._upstream, timeout=10)
            except OSError:
                client.close()
                continue
            server.settimeout(None)
            with self._lock:
                self._open += [client, server]
            for source, target in ((client, server), (server, client)):
                threading.Thread(target=self._pump, args=(source, target), daemon=True).start()

    def _pump(self, source: socket.socket, target: socket.socket) -> None:
        with contextlib.suppress(OSError):
            while data := source.recv(65536):
                self._flowing.wait()
                target.sendall(data)
        for end in (source, target):
            with contextlib.suppress(OSError):
                end.shutdown(socket.SHUT_RDWR)
            end.close()

    def cut(self) -> None:
        """Refuse new connections and drop the open ones, as a stopped server does."""
        listener, self._listener = self._listener, None
        if listener is not None:
            # shutdown() wakes the thread that is blocked in accept().
            with contextlib.suppress(OSError):
                listener.shutdown(socket.SHUT_RDWR)
            listener.close()
        with self._lock:
            ends, self._open = self._open, []
        for end in ends:
            with contextlib.suppress(OSError):
                end.shutdown(socket.SHUT_RDWR)

    def freeze(self) -> None:
        """Take connections and answer nothing, as a frozen server or a cut network does."""
        self._flowing.clear()

    def restore(self) -> None:
        self._flowing.set()
        if self._listener is None:
            self._listen()


@dataclass(frozen=True)
class _Outage:
    """Where the API connects, and how to take the server away and bring it back."""

    host: str
    port: int
    begin: Callable[[], None]
    end: Callable[[], None]


def _container(action: str) -> None:
    name = os.environ[_CONTAINER]
    assert name, f"{_CONTAINER} is set but names no container"
    tool = os.environ.get(_TOOL, "docker")
    subprocess.run([tool, action, name], check=True, capture_output=True, timeout=60)  # noqa: S603


def _start_again() -> None:
    _container("start")
    deadline = time.monotonic() + 60
    while True:
        try:
            psycopg.connect(connect_timeout=2).close()
            return
        except psycopg.OperationalError:
            assert time.monotonic() < deadline, "the server did not come back"
            time.sleep(0.2)


class _Admin:
    """The superuser, with a connection per statement: the server stops in between."""

    def __init__(self, info: Any) -> None:
        self.info = SimpleNamespace(host=info.host, port=info.port)

    def execute(self, query: Any, params: Any = None) -> None:
        with psycopg.connect(autocommit=True) as conn:
            conn.execute(query, params)


@pytest.fixture(scope="session")
def postgres_admin() -> Iterator[_Admin]:
    """Replaces the shared fixture, whose one connection would not survive the stop."""
    if os.environ.get("SEC_GS_TEST_POSTGRES") != "1":
        pytest.skip("needs a throwaway PostgreSQL server (SEC_GS_TEST_POSTGRES=1; README, Testing)")
    with psycopg.connect(autocommit=True) as conn:
        admin = _Admin(conn.info)
    yield admin


_NAME = "postgres.sec-gs.test"


class _Names:
    """Resolves :data:`_NAME` to the proxy; in an outage a lookup of it hangs."""

    def __init__(self, env: pytest.MonkeyPatch) -> None:
        self._real = socket.getaddrinfo
        self._gone = False
        self._release = threading.Event()
        env.setattr(socket, "getaddrinfo", self._look_up)

    def _look_up(self, host: Any, *args: Any, **kwargs: Any) -> Any:
        if host != _NAME:
            return self._real(host, *args, **kwargs)
        if self._gone:
            # A lookup begun in the outage stays stuck after it, as in a container.
            self._release.wait(60)
            raise socket.gaierror(socket.EAI_AGAIN, "Temporary failure in name resolution")
        return self._real("127.0.0.1", *args, **kwargs)

    def vanish(self) -> None:
        self._gone = True

    def come_back(self) -> None:
        self._gone = False

    def release(self) -> None:
        self._release.set()


@pytest.fixture(params=["cut", "frozen", "nameless", "stopped"])
def outage(
    request: pytest.FixtureRequest,
    migrated_database: PostgresDatabase,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[_Outage]:
    host, port = migrated_database.host, migrated_database.port
    if request.param == "stopped":
        if _CONTAINER not in os.environ:
            pytest.skip(f"stops the whole server; runs alone, with {_CONTAINER} (README, Testing)")
        try:
            yield _Outage(host, port, lambda: _container("stop"), _start_again)
        finally:
            _start_again()
        return
    proxy = _Proxy(host, port)
    names = _Names(monkeypatch)

    def vanish() -> None:
        names.vanish()
        proxy.cut()

    def come_back() -> None:
        names.come_back()
        proxy.restore()

    begin, end, address = {
        "cut": (proxy.cut, proxy.restore, "127.0.0.1"),
        "frozen": (proxy.freeze, proxy.restore, "127.0.0.1"),
        "nameless": (vanish, come_back, _NAME),
    }[request.param]
    try:
        yield _Outage(address, proxy.port, begin, end)
    finally:
        names.release()
        proxy.restore()
        proxy.cut()


# ---------------------------------------------------------------------------
# The API under an outage
# ---------------------------------------------------------------------------


@pytest.fixture
def client(
    outage: _Outage,
    migrated_database: PostgresDatabase,
    clean_env: pytest.MonkeyPatch,
    tmp_path: Path,
) -> Iterator[TestClient]:
    """The real API with its lifespan, reaching the server through *outage*."""
    with migrated_database.connect(migrated_database.owner) as conn:
        conn.execute(
            "TRUNCATE filings, task_history, provider_credentials, users, "
            "password_credentials, pending_accounts, sessions, rate_counters, "
            "machine_tokens, chat_turns, former_data_keys"
        )
        conn.execute("TRUNCATE column_data_keys")
    (tmp_path / "master").write_text(secrets.token_hex(32), encoding="utf-8")
    clean_env.chdir(tmp_path)
    for name, value in {
        "DB_HOST": outage.host,
        "DB_PORT": str(outage.port),
        "DB_NAME": migrated_database.name,
        "DB_ROLE": migrated_database.app,
        "DB_PASSWORD_FILE": str(migrated_database.password_file),
        "DB_COLUMN_MASTER_KEY_FILE": str(tmp_path / "master"),
        "DB_CHROMA_PATH": str(tmp_path / "chroma"),
        "DB_PERSIST_PROVIDER_CREDENTIALS": "true",
        "API_AUTH_PEPPER": "pepper-not-a-secret",
    }.items():
        clean_env.setenv(name, value)
    for name in ("OPENAI_API_KEY", "OPENAI_API_KEY_FILE"):
        clean_env.delenv(name, raising=False)
    app_module = importlib.import_module("sec_generative_search.api.app")
    clean_env.setattr(app_module, "build_embedder", lambda _settings: object())
    reload_settings()
    app = app_module.create_app()
    with TestClient(
        app, base_url="https://testserver", raise_server_exceptions=False
    ) as test_client:
        enrol_account(app.state.user_store, auth_proof=_PROOF)
        app.state.encrypted_credential_store.set("__admin__", "openai", _STORED_KEY)
        yield test_client


_PLAN = {
    "raw_query": "revenue",
    "query_en": "revenue",
    "detected_language": "en",
    "tickers": [],
    "form_types": [],
    "date_range": None,
    "intent": "find revenue",
    "suggested_answer_mode": "concise",
}
_CHAT = "/api/chats/6f1d2c3b-4a59-4e68-8778-695a4b3c2d1e"
_TURN = {
    "turn_id": "0a1b2c3d-4e5f-4a6b-8c7d-8e9fa0b1c2d3",
    "question": _b64(vault_blob(b"q")),
    "answer": _b64(vault_blob(b"a")),
    "starts": True,
}
_VAULT = {"ciphertext_vault": _b64(vault_blob(b"new")), "replaces": _b64(b"i" * 12)}
_PASSWORD = {
    "auth_proof_old": _b64(_PROOF),
    "auth_proof_new": _b64(b"n" * 32),
    "salt_m": _b64(b"t" * SALT_BYTES),
    "kdf_algo": "pbkdf2-sha256",
    "pbkdf2_iterations": 600_000,
    "locked_data_key": _b64(LOCKED_KEY),
}
_LOGIN = {"username": "alice", "auth_proof": _b64(_PROOF)}
# Every kind of route that needs PostgreSQL.  The three answer routes read the stored key
# first: an outage there must not read as "no key" and fall through to another one.
_NEEDS_THE_DATABASE: list[tuple[str, str, dict[str, Any] | None]] = [
    ("GET", "/api/status/", None),
    ("GET", "/api/filings/", None),
    ("GET", "/api/filings/0000320193-23-000077", None),
    ("DELETE", "/api/filings/0000320193-23-000077", None),
    ("POST", "/api/auth/login-params", {"username": "alice"}),
    ("POST", "/api/auth/login", _LOGIN),
    ("POST", "/api/auth/login", {**_LOGIN, "auth_proof": _b64(b"wrong" * 6 + b"xx")}),
    ("GET", "/api/auth/vault", None),
    ("POST", "/api/auth/vault", _VAULT),
    ("POST", "/api/auth/password", _PASSWORD),
    ("POST", "/api/session/edgar", {"name": "Ada", "email": "ada@example.com"}),
    ("DELETE", "/api/auth/session", None),
    ("DELETE", "/api/auth/sessions", None),
    ("GET", "/api/ingest/tasks", None),
    ("GET", "/api/chats", None),
    ("GET", _CHAT, None),
    ("POST", f"{_CHAT}/turns", _TURN),
    ("DELETE", _CHAT, None),
    ("DELETE", "/api/chats?confirm=true", None),
    ("POST", "/api/admin/users", {"username": "bob"}),
    ("DELETE", "/api/admin/users/1", None),
    ("POST", "/api/admin/users/1/unlock", None),
    ("POST", "/api/admin/users/1/role", {"role": "admin"}),
    ("GET", f"/api/ingest/tasks/{'a' * 32}", None),
    ("DELETE", f"/api/ingest/tasks/{'a' * 32}", None),
    ("POST", "/api/rag/plan", {"query": "revenue", "provider": "openai"}),
    ("POST", "/api/rag/query", {"plan": _PLAN, "provider": "openai"}),
    ("POST", "/api/rag/stream", {"plan": _PLAN, "provider": "openai"}),
]


def _timed(
    client: TestClient, method: str, path: str, body: dict[str, Any] | None = None
) -> tuple[httpx.Response, float]:
    started = time.monotonic()
    response = client.request(method, path, json=body)
    return response, time.monotonic() - started


@pytest.mark.decision("D055", "D074", "D126")
def test_an_outage_answers_503_signs_nobody_out_and_ends_without_a_restart(
    client: TestClient, outage: _Outage, caplog: pytest.LogCaptureFixture
) -> None:
    assert client.post("/api/auth/login", json=_LOGIN).status_code == 200
    assert client.post("/api/auth/vault", json=_VAULT).status_code == 200
    cookies = dict(client.cookies)
    assert cookies, "alice is signed in"

    outage.begin()
    with ThreadPoolExecutor(len(_NEEDS_THE_DATABASE) + 1) as workers:
        try:
            answers = [
                (f"{method} {path}", workers.submit(_timed, client, method, path, body))
                for method, path, body in _NEEDS_THE_DATABASE
            ]
            # All of them now wait for a connection.  None may hold the event loop: a route
            # that needs no database answers at once.
            time.sleep(0.5)
            health, seconds = workers.submit(_timed, client, "GET", "/api/health").result(
                timeout=15
            )
            assert health.status_code == 200
            assert seconds < 1.0, f"health waited {seconds:.1f} s behind the database"
            for name, answer in answers:
                response, seconds = answer.result(timeout=15)
                assert response.status_code == 503, (
                    f"{name}: {response.status_code} {response.text}"
                )
                assert response.json()["error"] == "database_unavailable", name
                assert response.headers["Retry-After"] == "5", name
                assert "set-cookie" not in response.headers, f"{name} touched the session"
                assert seconds < _ANSWER_SECONDS, f"{name} took {seconds:.1f} s"
                for private in ("SQLSTATE", "PoolTimeout", outage.host, _STORED_KEY, "alice"):
                    assert private not in response.text, name
        finally:
            # Before the threads are joined: a request that hangs would hang the test.
            outage.end()

    deadline = time.monotonic() + _RECOVERY_SECONDS
    while client.get("/api/status/").status_code != 200:
        assert time.monotonic() < deadline, "the API did not recover by itself"
        time.sleep(0.2)
    # The same session still works: nobody was signed out.
    assert client.post("/api/auth/vault", json=_VAULT).status_code == 200
    assert dict(client.cookies) == cookies
    assert _STORED_KEY not in caplog.text


# ---------------------------------------------------------------------------
# The pool
# ---------------------------------------------------------------------------


def _shown(conn: psycopg.Connection, *names: str) -> list[str]:
    return [str(conn.execute(f"SHOW {name}").fetchone()[0]) for name in names]


_LIMIT_NAMES = ("statement_timeout", "lock_timeout", "idle_in_transaction_session_timeout")


class TestConnectionLimits:
    @pytest.mark.parametrize(
        ("limits", "shown"),
        [
            (postgres.REQUEST_LIMITS, ["5s", "2s", "1min"]),
            (postgres.MAINTENANCE_LIMITS, ["0", "10s", "1min"]),
        ],
        ids=["requests", "maintenance"],
    )
    def test_every_connection_carries_its_limits_and_keepalives(
        self, migrated_database: PostgresDatabase, limits: postgres.TimeLimits, shown: list[str]
    ) -> None:
        with (
            postgres.open_pool(
                migrated_database.settings(), application_name="t", max_size=1, limits=limits
            ) as pool,
            pool.connection() as conn,
        ):
            assert _shown(conn, *_LIMIT_NAMES) == shown
            assert _shown(conn, "tcp_keepalives_idle") == ["60"]
            sock = socket.socket(fileno=os.dup(conn.fileno()))
            with sock:
                assert sock.getsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE) == 1
                assert sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPIDLE) == 60
                # Sent data that is never acknowledged: keepalives do not cover it.
                assert sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_USER_TIMEOUT) == 10_000
            assert pool.timeout == postgres.POOL_WAIT_SECONDS == 2.0
            # psycopg's 300 s lets the pauses between attempts grow to minutes, 10 s to
            # three seconds.
            assert pool.reconnect_timeout <= 2

    def test_requests_are_the_default_and_commands_get_the_maintenance_limits(
        self, migrated_database: PostgresDatabase
    ) -> None:
        with (
            postgres.open_pool(
                migrated_database.settings(), application_name="t", max_size=1
            ) as pool,
            pool.connection() as conn,
        ):
            assert _shown(conn, *_LIMIT_NAMES) == ["5s", "2s", "1min"]
        assert postgres._process_pool is None
        try:
            with postgres.process_pool(migrated_database.settings()).connection() as conn:
                assert _shown(conn, *_LIMIT_NAMES) == ["0", "10s", "1min"]
        finally:
            postgres.close_process_pool()

    def test_a_slow_query_and_a_held_lock_end_at_the_limit_and_are_no_outage(
        self, migrated_database: PostgresDatabase
    ) -> None:
        limits = postgres.TimeLimits(statement=1, lock=0)
        with postgres.open_pool(
            migrated_database.settings(), application_name="t", max_size=1, limits=limits
        ) as pool:
            with pytest.raises(errors.QueryCanceled) as slow, pool.connection() as conn:
                conn.execute("SELECT pg_sleep(30)")
            # The connection serves the next caller.
            with pool.connection() as conn:
                assert conn.execute("SELECT 1").fetchone() == (1,)
        assert type(postgres.database_error("x", slow.value)) is DatabaseError

        limits = postgres.TimeLimits(statement=0, lock=1)
        with (
            migrated_database.connect(migrated_database.owner) as holder,
            postgres.open_pool(
                migrated_database.settings(), application_name="t", max_size=1, limits=limits
            ) as pool,
        ):
            holder.execute("LOCK TABLE filings IN ACCESS EXCLUSIVE MODE")
            with pytest.raises(errors.LockNotAvailable), pool.connection() as conn:
                conn.execute("SELECT count(*) FROM filings")


class TestCheckedConnections:
    def test_after_a_restart_no_caller_meets_a_dead_connection(
        self, migrated_database: PostgresDatabase, postgres_admin: _Admin
    ) -> None:
        """Eight idle connections die at once, as at a restart: the next call succeeds."""
        with postgres.open_pool(
            migrated_database.settings(), application_name="t", max_size=8
        ) as pool:
            barrier = threading.Barrier(8)

            def hold(_: int) -> int:
                with pool.connection() as conn:
                    barrier.wait(10)
                    return conn.info.backend_pid

            with ThreadPoolExecutor(8) as workers:
                assert len(set(workers.map(hold, range(8)))) == 8
            postgres_admin.execute(
                "SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE usename = %s",
                (migrated_database.app,),
            )
            started = time.monotonic()
            with pool.connection() as conn:
                assert conn.execute("SELECT 1").fetchone() == (1,)
            assert time.monotonic() - started < 1.5

    def test_the_check_opens_no_transaction(self, migrated_database: PostgresDatabase) -> None:
        with (
            postgres.open_pool(
                migrated_database.settings(), application_name="t", max_size=1
            ) as pool,
            pool.connection() as conn,
        ):
            assert conn.info.transaction_status is psycopg.pq.TransactionStatus.IDLE
            assert conn.autocommit is False


# ---------------------------------------------------------------------------
# What counts as an outage, and what the API says (no server needed)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raised", "unavailable"),
    [
        (PoolTimeout("no connection"), True),
        (psycopg.OperationalError("server closed the connection unexpectedly"), True),
        (errors.AdminShutdown("restart"), True),
        (errors.CrashShutdown("crash"), True),
        (errors.CannotConnectNow("starting up"), True),
        (errors.TooManyConnections("full"), True),
        (errors.ConnectionFailure("lost"), True),
        (errors.UniqueViolation("Key (username)=(alice) already exists"), False),
        (errors.QueryCanceled("statement timeout"), False),
        (errors.LockNotAvailable("lock timeout"), False),
        (errors.InsufficientPrivilege("users"), False),
        (errors.DiskFull("no space"), False),
        (psycopg.ProgrammingError("a bug"), False),
    ],
    ids=lambda value: type(value).__name__ if isinstance(value, Exception) else None,
)
def test_only_an_unreachable_server_is_an_outage(raised: psycopg.Error, unavailable: bool) -> None:
    error = postgres.database_error("Failed to read", raised)
    assert isinstance(error, DatabaseUnavailableError) is unavailable
    assert str(raised) not in str(error), "psycopg's text quotes row values"
    answer = api_database_error(error)
    assert answer.status_code == (503 if unavailable else 500)
    assert answer.detail["error"] == ("database_unavailable" if unavailable else "database_error")
    assert (answer.headers == {"Retry-After": "5"}) is unavailable
    assert "SQLSTATE" not in str(answer.detail)


def test_an_outage_no_route_caught_is_503_and_logs_no_request_data(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = FastAPI()
    install_error_handlers(app)

    @app.get("/lookup/{name}")
    def lookup(name: str) -> None:
        raise postgres.database_error("Failed to read user", PoolTimeout(name))

    monkeypatch.setattr(logging.getLogger("sec_generative_search"), "propagate", True)
    response = TestClient(app, raise_server_exceptions=False).get("/lookup/a-private-name")
    assert response.status_code == 503
    assert response.json()["error"] == "database_unavailable"
    assert response.headers["Retry-After"] == "5"
    assert "SQLSTATE none (PoolTimeout)" in caplog.text
    assert "a-private-name" not in "".join(
        record.getMessage() for record in caplog.records if record.name.startswith("sec_gen")
    )


def test_an_outage_while_the_user_store_opens_refuses_the_start(
    clean_env: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Carrying on would leave sign-in off until the next restart."""
    app_module = importlib.import_module("sec_generative_search.api.app")
    closed: list[bool] = []

    def unreachable(_registry: object, **_kwargs: object) -> None:
        raise DatabaseUnavailableError("Failed to count users")

    clean_env.chdir(tmp_path)
    clean_env.setenv("DB_CHROMA_PATH", str(tmp_path / "chroma"))
    clean_env.setattr(app_module, "build_embedder", lambda _settings: object())
    clean_env.setattr(app_module, "process_pool", lambda *_args, **_kwargs: object())
    clean_env.setattr(app_module, "process_key_ring", lambda *_args: object())
    clean_env.setattr(app_module, "close_process_pool", lambda: closed.append(True))
    clean_env.setattr(app_module, "UserStore", unreachable)
    reload_settings()

    async def boot() -> None:
        async with app_module.lifespan(FastAPI()):
            pytest.fail("the API started")

    with pytest.raises(DatabaseUnavailableError):
        asyncio.run(boot())
    assert closed == [True]


# Dependencies whose object queries PostgreSQL.
_DATABASE_DEPENDENCIES = {
    "get_encrypted_credential_store",
    "get_filing_store",
    "get_current_session",
    "get_registry",
    "get_session_store",
    "get_task_owner",
    "require_session",
    "require_session_store",
    "get_task_manager",
    "get_user_store",
}


def test_no_route_queries_postgres_on_the_event_loop() -> None:
    """An ``async def`` route runs on the event loop, where one lookup that waits for a
    connection holds up every other request; a plain ``def`` runs in a thread."""
    routes = Path(importlib.import_module("sec_generative_search.api.routes").__file__).parent
    offenders = [
        f"{path.name}:{node.name}"
        for path in sorted(routes.glob("*.py"))
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.AsyncFunctionDef)
        and _DATABASE_DEPENDENCIES & {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
    ]
    assert offenders == []


def test_the_connection_parameters_carry_the_limits_and_no_secret(tmp_path: Path) -> None:
    (tmp_path / "password").write_text("a-password-nobody-may-see", encoding="utf-8")
    settings = DatabaseSettings(host="db", password_file=str(tmp_path / "password"))
    kwargs = postgres.connection_kwargs(settings, application_name="t")
    assert (kwargs["keepalives"], kwargs["keepalives_idle"]) == (1, 60)
    assert kwargs["tcp_user_timeout"] == 10_000
    options = postgres.session_options(postgres.REQUEST_LIMITS).split(" -c ")
    assert {"-c statement_timeout=5s", "lock_timeout=2s"} <= set(options)
    assert "idle_in_transaction_session_timeout=60s" in options
    assert "a-password-nobody-may-see" not in " ".join(options)
