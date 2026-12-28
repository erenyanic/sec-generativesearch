"""Shared pytest fixtures for SEC-GenerativeSearch.

The PostgreSQL fixtures are here, not under ``tests/database``: the stores,
the user tier's routes and the integration tests all need the server.  They
skip unless ``SEC_GS_TEST_POSTGRES=1``, which CI's ``postgres`` job sets for
the whole suite, and with it a server that cannot be reached fails.
"""

from __future__ import annotations

import dataclasses
import os
import secrets
import shutil
import subprocess
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import psycopg
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from psycopg import sql

from sec_generative_search.api.dependencies import SESSION_COOKIE_NAME
from sec_generative_search.config.settings import DatabaseSettings
from sec_generative_search.core.envelope import ColumnKeyRing, FileMasterKey, new_data_key
from sec_generative_search.core.security import TokenPermission, session_key
from sec_generative_search.core.user_auth import (
    SALT_BYTES,
    AccountRole,
    verify_enrolment_token,
)
from sec_generative_search.database.column_keys import open_key_ring
from sec_generative_search.database.machine_tokens import TOKEN_PREFIX, MachineToken
from sec_generative_search.database.migrate import run_migrations
from sec_generative_search.database.postgres import PostgresPool, open_pool
from sec_generative_search.database.schema import shipped_migrations
from sec_generative_search.database.sessions import Session
from sec_generative_search.database.users import EnrolmentLink, UserStore


@pytest.fixture(autouse=True)
def _restore_settings_singleton() -> Iterator[None]:
    """Put the settings singleton back to the object it was before the test.

    Fixtures that call ``reload_settings()`` in teardown run *before*
    ``monkeypatch`` restores the environment (teardown is reverse setup
    order), so the rebuilt singleton can carry a test's patched env — e.g.
    ``DB_MAX_FILINGS=1`` from ``tests/api/test_task_manager.py`` — into the
    next test.  Serially the alphabetical file order hid it; under
    ``pytest -n auto`` a worker ran ``tests/database`` straight after and
    failed (F31).  Restoring the pre-test object instead
    of rebuilding costs nothing per test.
    """
    from sec_generative_search.config import settings as settings_module

    before = settings_module._settings_instance
    yield
    settings_module._settings_instance = before


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[pytest.MonkeyPatch]:
    """Remove all env vars that influence Settings defaults.

    Used by settings tests so that one test's env var does not leak into
    another.  Pydantic Settings reads os.environ at instantiation time,
    so isolating that environment keeps tests deterministic.
    """
    prefixes = (
        "EDGAR_",
        "EMBEDDING_",
        "CHUNKING_",
        "DB_",
        "LLM_",
        "LOCAL_LLM_",
        "PROVIDER_",
        "RAG_",
        "SEARCH_",
        "LOG_FILE_",
        "LOG_LEVEL",
        "LOG_REDACT_QUERIES",
        "HUGGING_FACE_",
        "API_",
    )
    for key in list(os.environ.keys()):
        if key.startswith(prefixes):
            monkeypatch.delenv(key, raising=False)
    yield monkeypatch


_ROLES_SQL = Path(__file__).resolve().parents[1] / "deploy" / "postgres" / "roles.sql"
_POSTGRES_FLAG = "SEC_GS_TEST_POSTGRES"


@dataclass(frozen=True)
class PostgresDatabase:
    """A throwaway database with its own three roles, made by the role script."""

    host: str
    port: int
    name: str
    owner: str
    app: str
    maintenance: str
    password_file: Path

    @property
    def password(self) -> str:
        return self.password_file.read_text(encoding="utf-8")

    @property
    def prefix(self) -> str:
        """What replaces ``sec_gs_`` in the role names of the shipped files."""
        return self.owner.removesuffix("owner")

    def connect(self, role: str) -> psycopg.Connection:
        return psycopg.connect(
            host=self.host, port=self.port, dbname=self.name, user=role, password=self.password
        )

    def settings(self, role: str | None = None) -> DatabaseSettings:
        return DatabaseSettings(
            host=self.host,
            port=self.port,
            name=self.name,
            role=role or self.app,
            password_file=str(self.password_file),
        )

    def run_role_script(self) -> subprocess.CompletedProcess[str]:
        """The shipped file as its header says to run it, with this database's role names."""
        psql = shutil.which("psql")
        assert psql is not None, "the PostgreSQL tests need psql"
        shipped = _ROLES_SQL.read_text(encoding="utf-8")
        return subprocess.run(  # noqa: S603 — a fixed command
            [psql, "-X", "-q", "-1", "-v", "ON_ERROR_STOP=1", "-d", self.name, "-f", "-"],
            input=shipped.replace("sec_gs_", self.prefix),
            capture_output=True,
            text=True,
            check=False,
        )

    def migration_files(self, directory: Path) -> Path:
        """The shipped migration files, written to *directory* with this database's roles."""
        directory.mkdir(parents=True, exist_ok=True)
        for entry in shipped_migrations().iterdir():
            text = entry.read_text(encoding="utf-8").replace("sec_gs_", self.prefix)
            (directory / entry.name).write_text(text, encoding="utf-8")
        return directory


@pytest.fixture(scope="session")
def postgres_admin() -> Iterator[psycopg.Connection]:
    """A superuser's connection to a throwaway server, from libpq's ``PG*`` variables.

    Skips unless ``SEC_GS_TEST_POSTGRES=1``, which CI's ``postgres`` job sets: the
    fixtures create and drop roles, so they never touch a server by accident.  With
    the flag, a server that cannot be reached fails; it is never a skip.
    """
    if os.environ.get(_POSTGRES_FLAG) != "1":
        pytest.skip(f"needs a throwaway PostgreSQL server ({_POSTGRES_FLAG}=1; README, Testing)")
    with psycopg.connect(autocommit=True) as conn:
        yield conn


@pytest.fixture(scope="module")
def postgres_database(
    postgres_admin: psycopg.Connection, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[PostgresDatabase]:
    """A database of its own per module and worker: roles belong to the whole server,
    so parallel workers need different role names, not only different databases."""
    tag = f"t{secrets.token_hex(6)}"
    password_file = tmp_path_factory.mktemp("postgres") / "password"
    password_file.write_text(secrets.token_hex(16), encoding="utf-8")
    database = PostgresDatabase(
        host=postgres_admin.info.host,
        port=postgres_admin.info.port,
        name=tag,
        owner=f"{tag}_owner",
        app=f"{tag}_app",
        maintenance=f"{tag}_maintenance",
        password_file=password_file,
    )
    roles = (database.app, database.maintenance, database.owner)
    postgres_admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(tag)))
    try:
        result = database.run_role_script()
        assert result.returncode == 0, result.stderr
        for role in roles:
            postgres_admin.execute(
                sql.SQL("ALTER ROLE {} PASSWORD {}").format(
                    sql.Identifier(role), sql.Literal(database.password)
                )
            )
        yield database
    finally:
        postgres_admin.execute(sql.SQL("DROP DATABASE {} WITH (FORCE)").format(sql.Identifier(tag)))
        for role in roles:
            postgres_admin.execute(sql.SQL("DROP ROLE IF EXISTS {}").format(sql.Identifier(role)))


@pytest.fixture(scope="module")
def migrated_database(
    postgres_database: PostgresDatabase, tmp_path_factory: pytest.TempPathFactory
) -> PostgresDatabase:
    """The module's database at this release's schema version, as the migrate job leaves it."""
    files = postgres_database.migration_files(tmp_path_factory.mktemp("migrations"))
    run_migrations(postgres_database.settings(postgres_database.owner), directory=files)
    return postgres_database


@pytest.fixture
def fresh_database(
    postgres_database: PostgresDatabase, postgres_admin: psycopg.Connection
) -> Iterator[PostgresDatabase]:
    """An empty database of its own, owned by the module's roles, for one test."""
    database = dataclasses.replace(
        postgres_database, name=f"{postgres_database.name}_{secrets.token_hex(4)}"
    )
    postgres_admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(database.name)))
    try:
        result = database.run_role_script()
        assert result.returncode == 0, result.stderr
        yield database
    finally:
        postgres_admin.execute(
            sql.SQL("DROP DATABASE {} WITH (FORCE)").format(sql.Identifier(database.name))
        )


# The tables the migrations create, emptied between tests that share a module's database.
_V1_TABLES = (
    "filings",
    "task_history",
    "provider_credentials",
    "users",
    "password_credentials",
    "pending_accounts",
    "sessions",
    "rate_counters",
    "machine_tokens",
    "chat_turns",
    "former_data_keys",
    "column_data_keys",
)


@pytest.fixture(scope="module")
def app_pool(migrated_database: PostgresDatabase) -> Iterator[PostgresPool]:
    """A pool on the module's migrated database, as the app role: what the API opens."""
    pool = open_pool(migrated_database.settings(), application_name="sec-gs-test", max_size=4)
    try:
        yield pool
    finally:
        pool.close()


@pytest.fixture
def empty_tables(migrated_database: PostgresDatabase) -> PostgresDatabase:
    """Every v1 table empty for this test (the owner truncates them)."""
    with migrated_database.connect(migrated_database.owner) as conn:
        conn.execute(
            sql.SQL("TRUNCATE {} RESTART IDENTITY").format(
                sql.SQL(", ").join(sql.Identifier(name) for name in _V1_TABLES)
            )
        )
    return migrated_database


class MemorySessions:
    """``SessionStore`` without PostgreSQL, for tests of what a route does with a session.

    The real store is tested in ``tests/database/test_sessions.py``.
    """

    def __init__(self) -> None:
        self._rows: dict[str, Session] = {}

    def create(
        self,
        user_id: int,
        *,
        replaces: str | None = None,
        role: AccountRole = AccountRole.USER,
    ) -> str:
        self.end(replaces)
        raw = secrets.token_urlsafe(32)
        key = session_key(raw)
        self._rows[key] = Session(key=key, user_id=user_id, username=f"user{user_id}", role=role)
        return raw

    def resolve(self, raw: str | None) -> Session | None:
        return self._rows.get(session_key(raw or ""))

    def end(self, raw: str | None) -> bool:
        return self._rows.pop(session_key(raw or ""), None) is not None

    def end_all(self, user_id: int) -> int:
        keys = [key for key, row in self._rows.items() if row.user_id == user_id]
        for key in keys:
            del self._rows[key]
        return len(keys)


class MemoryMachineTokens:
    """``MachineTokenStore`` without PostgreSQL, for tests of what a token opens.

    The real store is tested in ``tests/database/test_machine_tokens.py``.
    """

    def __init__(self) -> None:
        self._rows: dict[str, MachineToken] = {}

    def plant(self, permission: TokenPermission = TokenPermission.METRICS_READ) -> str:
        value = TOKEN_PREFIX + secrets.token_urlsafe(32)
        self._rows[value] = MachineToken(id=len(self._rows) + 1, permission=permission)
        return value

    def resolve(self, value: str) -> MachineToken | None:
        return self._rows.get(value)


class MemoryRateCounters:
    """``RateCounterStore`` without PostgreSQL or a clock: every request is in one minute.

    The real store is tested in ``tests/database/test_rate_counters.py``.
    """

    def __init__(self) -> None:
        self.counts: Counter[tuple[str, str, str | int]] = Counter()

    def hit(self, bucket: str, subject: str, value: str | int, limit: int) -> int:
        if self.counts[bucket, str(subject), value] >= limit:
            return 30
        self.counts[bucket, str(subject), value] += 1
        return 0

    def give_back(self, bucket: str, subject: str, value: str | int) -> None:
        self.counts[bucket, str(subject), value] -= 1


def sign_in(client: TestClient, user_id: int = 1, role: AccountRole = AccountRole.USER) -> Session:
    """Give *client* the cookie of a new session in its app's :class:`MemorySessions`."""
    store = client.app.state.session_store  # type: ignore[attr-defined]
    raw = store.create(user_id, role=role)
    client.cookies.set(SESSION_COOKIE_NAME, raw)
    return store.resolve(raw)


def signed_in(app: FastAPI, role: AccountRole = AccountRole.USER, user_id: int = 1) -> TestClient:
    """A client of *app* that has an account's session: most routes need one (rule A)."""
    client = TestClient(app, base_url="https://testserver")
    sign_in(client, user_id=user_id, role=role)
    return client


_KEY = FileMasterKey(secrets.token_bytes(32))
#: A column key ring that needs no database, for stores built in a test.
KEY_RING = ColumnKeyRing(_KEY, {1: new_data_key(_KEY, 1)})

#: What a password copy of a data key looks like to the server: a version and 60 bytes.
LOCKED_KEY = b"\x01" + b"k" * 60


def vault_blob(content: bytes, nonce: bytes = b"i" * 12) -> bytes:
    """What an encrypted vault looks like to the server: a version, a nonce, the rest."""
    return b"\x01" + nonce + content + b"t" * 16


def enrol_account(
    store: UserStore,
    *,
    username: str = "alice",
    role: AccountRole = AccountRole.USER,
    auth_proof: bytes = b"a" * 32,
    ciphertext_vault: bytes = vault_blob(b"ct-initial"),
) -> int:
    """Make an account the one way the product does: invite, then use the link."""
    link = store.invite(username, role)
    return use_link(store, link, auth_proof=auth_proof, ciphertext_vault=ciphertext_vault)


def use_link(
    store: UserStore,
    link: EnrolmentLink,
    *,
    auth_proof: bytes = b"a" * 32,
    ciphertext_vault: bytes = vault_blob(b"ct-initial"),
    salt_m: bytes = b"s" * SALT_BYTES,
) -> int:
    """Complete the enrolment *link* starts, as ``POST /api/auth/enrol`` does."""
    return store.complete_enrolment(
        verify_enrolment_token(link.token, store._pepper()),
        salt_m=salt_m,
        auth_proof=auth_proof,
        ciphertext_vault=ciphertext_vault,
        locked_data_key=LOCKED_KEY,
        kdf_algo="pbkdf2-sha256",
        pbkdf2_iterations=600_000,
    )


@pytest.fixture
def master_key() -> FileMasterKey:
    """A random column master key for one test."""
    return FileMasterKey(secrets.token_bytes(32))


@pytest.fixture
def key_ring(
    app_pool: PostgresPool, empty_tables: PostgresDatabase, master_key: FileMasterKey
) -> ColumnKeyRing:
    """The test's key ring: data key version 1, stored in the emptied ``column_data_keys``."""
    return open_key_ring(app_pool, master_key)
