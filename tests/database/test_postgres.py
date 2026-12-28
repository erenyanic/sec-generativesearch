"""The three database roles and the process pool (D69, D55; WI-1.1).

The tests that use ``postgres_database`` need a throwaway PostgreSQL server and
skip without one. CI's ``postgres`` job runs them on 18 and 19, where a missing
server fails.
"""

from __future__ import annotations

import ast
import asyncio
import importlib
import inspect
import logging
import secrets
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path

import psycopg
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.hazmat.primitives.serialization import (
    Encoding,
    NoEncryption,
    PrivateFormat,
    PublicFormat,
)
from fastapi import FastAPI
from psycopg import errors, sql

from sec_generative_search.config.settings import DatabaseSettings, reload_settings
from sec_generative_search.core.exceptions import (
    ColumnEncryptionError,
    ConfigurationError,
    DatabaseError,
    DatabaseUnavailableError,
)
from sec_generative_search.core.logging import LOGGER_NAME
from sec_generative_search.core.security import ChatHistoryMode
from sec_generative_search.core.vault_formats import RecoveryPublicKey
from sec_generative_search.database import postgres
from sec_generative_search.database.rate_counters import RateCounterStore, Subject
from tests.conftest import PostgresDatabase

pytestmark = [pytest.mark.security, pytest.mark.decision("D69")]

_SRC = Path(postgres.__file__).resolve().parents[1]


@pytest.fixture
def notes(postgres_database: PostgresDatabase) -> str:
    """A table the owner made and granted after the role script ran, as a migration will."""
    app, maintenance = (
        sql.Identifier(postgres_database.app),
        sql.Identifier(postgres_database.maintenance),
    )
    with postgres_database.connect(postgres_database.owner) as conn:
        conn.execute("DROP TABLE IF EXISTS notes")
        conn.execute(
            "CREATE TABLE notes (id bigint GENERATED ALWAYS AS IDENTITY, tag serial, body text)"
        )
        conn.execute("INSERT INTO notes (body) VALUES ('first')")
        rows = sql.SQL("GRANT SELECT, INSERT, UPDATE, DELETE ON notes TO {}")
        conn.execute(rows.format(app))
        conn.execute(sql.SQL("GRANT USAGE ON SEQUENCE notes_tag_seq TO {}").format(app))
        conn.execute(sql.SQL("GRANT SELECT, DELETE ON notes TO {}").format(maintenance))
    return "notes"


@contextmanager
def _with_extra(admin: psycopg.Connection, role: str, extra: str) -> Iterator[None]:
    """Give *role* an attribute, or a membership when *extra* names a role; then take it back."""
    name, what = sql.Identifier(role), sql.SQL(extra)
    if extra.isupper():
        give, take = sql.SQL("ALTER ROLE {} {}"), sql.SQL("ALTER ROLE {} NO{}")
    else:
        give, take = sql.SQL("GRANT {1} TO {0}"), sql.SQL("REVOKE {1} FROM {0}")
    admin.execute(give.format(name, what))
    try:
        yield
    finally:
        admin.execute(take.format(name, what))


def _refused(database: PostgresDatabase, role: str, statement: str) -> bool:
    with database.connect(role) as conn:
        try:
            conn.execute(statement)
        except errors.InsufficientPrivilege:
            conn.rollback()
            return True
        conn.rollback()
        return False


@pytest.mark.decision("D55")
class TestRoles:
    def test_the_server_is_a_supported_major(self, postgres_admin: psycopg.Connection) -> None:
        assert postgres_admin.info.server_version // 10000 in (18, 19)

    def test_no_role_holds_a_server_wide_right(
        self, postgres_database: PostgresDatabase, postgres_admin: psycopg.Connection
    ) -> None:
        rows = postgres_admin.execute(
            "SELECT rolsuper, rolcreaterole, rolcreatedb, rolreplication, rolbypassrls,"
            " rolcanlogin FROM pg_roles WHERE rolname = ANY(%s)",
            [[postgres_database.owner, postgres_database.app, postgres_database.maintenance]],
        ).fetchall()
        assert rows == [(False, False, False, False, False, True)] * 3

    @pytest.mark.parametrize("extra", ["SUPERUSER", "CREATEROLE", "pg_execute_server_program"])
    @pytest.mark.parametrize("role", ["owner", "app", "maintenance"])
    def test_the_script_refuses_a_role_somebody_gave_more(
        self,
        postgres_database: PostgresDatabase,
        postgres_admin: psycopg.Connection,
        role: str,
        extra: str,
    ) -> None:
        name = getattr(postgres_database, role)
        with _with_extra(postgres_admin, name, extra):
            result = postgres_database.run_role_script()
            assert result.returncode != 0
            assert name in result.stderr and "ALTER ROLE or REVOKE" in result.stderr
        assert postgres_database.run_role_script().returncode == 0, "and nothing else is wrong"

    def test_running_the_script_again_takes_back_a_right_granted_by_hand(
        self, postgres_database: PostgresDatabase, postgres_admin: psycopg.Connection
    ) -> None:
        app = sql.Identifier(postgres_database.app)
        with postgres_database.connect(postgres_database.owner) as conn:
            conn.execute(sql.SQL("GRANT CREATE ON SCHEMA public TO {}").format(app))
        assert not _refused(postgres_database, postgres_database.app, "CREATE TABLE other (i int)")
        assert postgres_database.run_role_script().returncode == 0
        assert _refused(postgres_database, postgres_database.app, "CREATE TABLE other (i int)")

    @pytest.mark.parametrize("role", ["app", "maintenance"])
    def test_a_new_table_is_closed_until_its_migration_grants(
        self, postgres_database: PostgresDatabase, role: str
    ) -> None:
        """No default privileges: a forgotten restriction cannot open a table."""
        with postgres_database.connect(postgres_database.owner) as conn:
            conn.execute("CREATE TABLE IF NOT EXISTS ungranted (id int)")
        name = getattr(postgres_database, role)
        for statement in (
            "SELECT * FROM ungranted",
            "INSERT INTO ungranted VALUES (1)",
            "UPDATE ungranted SET id = 1",
            "DELETE FROM ungranted",
        ):
            assert _refused(postgres_database, name, statement), statement

    def test_the_app_reads_and_writes_rows(
        self, postgres_database: PostgresDatabase, notes: str
    ) -> None:
        with postgres_database.connect(postgres_database.app) as conn:
            conn.execute("INSERT INTO notes (body) VALUES ('second')")
            conn.execute("UPDATE notes SET body = 'changed' WHERE body = 'first'")
            conn.execute("DELETE FROM notes WHERE body = 'second'")
            assert conn.execute("SELECT body FROM notes").fetchall() == [("changed",)]

    @pytest.mark.parametrize(
        "statement",
        [
            "CREATE TABLE other (id int)",
            "CREATE TEMP TABLE other (id int)",
            "CREATE SCHEMA other",
            "ALTER TABLE notes ADD COLUMN more text",
            "CREATE INDEX ON notes (body)",
            "DROP TABLE notes",
            "TRUNCATE notes",
            "GRANT SELECT ON notes TO PUBLIC",
            "CREATE ROLE other",
            "CREATE DATABASE other",
            # Nothing outside the database either: files, programs, server code.
            "CREATE EXTENSION file_fdw",
            "SELECT pg_read_file('/etc/passwd')",
            "COPY notes TO '/tmp/notes'",
            "COPY notes TO PROGRAM 'id'",
        ],
    )
    @pytest.mark.parametrize("role", ["app", "maintenance"])
    def test_the_app_and_maintenance_do_nothing_but_rows(
        self, postgres_database: PostgresDatabase, notes: str, role: str, statement: str
    ) -> None:
        name = getattr(postgres_database, role)
        if statement.startswith("CREATE DATABASE"):
            with postgres_database.connect(name) as conn:
                conn.autocommit = True
                with pytest.raises(errors.InsufficientPrivilege):
                    conn.execute(statement)
            return
        if statement.startswith("GRANT"):
            # PostgreSQL answers a grant without the right to give it with a warning.
            with postgres_database.connect(name) as conn:
                conn.execute(statement)
                assert conn.execute(
                    "SELECT count(*) FROM information_schema.role_table_grants"
                    " WHERE grantee = 'PUBLIC' AND table_name = 'notes'"
                ).fetchone() == (0,)
            return
        assert _refused(postgres_database, name, statement)

    @pytest.mark.parametrize("role", ["app", "maintenance"])
    def test_no_role_becomes_the_owner(
        self, postgres_database: PostgresDatabase, role: str
    ) -> None:
        become = f'SET ROLE "{postgres_database.owner}"'
        assert _refused(postgres_database, getattr(postgres_database, role), become)

    def test_maintenance_reads_and_deletes_only(
        self, postgres_database: PostgresDatabase, notes: str
    ) -> None:
        role = postgres_database.maintenance
        assert _refused(postgres_database, role, "INSERT INTO notes (body) VALUES ('x')")
        assert _refused(postgres_database, role, "UPDATE notes SET body = 'x'")
        with postgres_database.connect(role) as conn:
            assert conn.execute("DELETE FROM notes RETURNING body").fetchall() == [("first",)]

    def test_the_owner_is_no_superuser(self, postgres_database: PostgresDatabase) -> None:
        assert _refused(postgres_database, postgres_database.owner, "CREATE ROLE other")
        assert _refused(postgres_database, postgres_database.owner, "SELECT * FROM pg_authid")

    def test_any_other_role_is_kept_out(
        self, postgres_database: PostgresDatabase, postgres_admin: psycopg.Connection
    ) -> None:
        """Nothing is granted to PUBLIC: not the database, not its schema."""
        stranger = f"{postgres_database.name}_stranger"
        postgres_admin.execute(
            sql.SQL("CREATE ROLE {} LOGIN PASSWORD {}").format(
                sql.Identifier(stranger), sql.Literal(postgres_database.password)
            )
        )
        try:
            with pytest.raises(psycopg.OperationalError, match="permission denied for database"):
                postgres_database.connect(stranger)
            with postgres_database.connect(postgres_database.owner) as conn:
                row = conn.execute(
                    "SELECT has_schema_privilege(%s, 'public', 'USAGE')", [stranger]
                ).fetchone()
            assert row == (False,)
        finally:
            postgres_admin.execute(sql.SQL("DROP ROLE {}").format(sql.Identifier(stranger)))


class TestOpenPool:
    @pytest.mark.usefixtures("migrated_database")
    def test_it_connects_as_the_app_role(self, postgres_database: PostgresDatabase) -> None:
        pool = postgres.open_pool(
            postgres_database.settings(), application_name="pool-test", max_size=2
        )
        with pool, pool.connection() as conn:
            assert conn.execute(
                "SELECT current_user, current_setting('application_name')"
            ).fetchone() == (postgres_database.app, "pool-test")

    @pytest.mark.parametrize(
        "extra",
        [
            *("SUPERUSER", "CREATEROLE", "CREATEDB", "BYPASSRLS", "REPLICATION"),
            *("pg_execute_server_program", "pg_read_all_data", "pg_monitor"),
        ],
    )
    def test_it_refuses_an_attribute_or_a_membership(
        self,
        postgres_database: PostgresDatabase,
        postgres_admin: psycopg.Connection,
        extra: str,
    ) -> None:
        with (
            _with_extra(postgres_admin, postgres_database.app, extra),
            pytest.raises(ConfigurationError, match="more than the app role's rights"),
        ):
            postgres.open_pool(postgres_database.settings(), application_name="t", max_size=1)

    def test_it_refuses_the_owner(self, postgres_database: PostgresDatabase) -> None:
        settings = postgres_database.settings(postgres_database.owner)
        with pytest.raises(ConfigurationError, match="more than the app role's rights"):
            postgres.open_pool(settings, application_name="t", max_size=1)

    def test_it_refuses_a_member_of_the_owner(
        self, postgres_database: PostgresDatabase, postgres_admin: psycopg.Connection
    ) -> None:
        with (
            _with_extra(postgres_admin, postgres_database.app, postgres_database.owner),
            pytest.raises(ConfigurationError, match="more than the app role's rights"),
        ):
            postgres.open_pool(postgres_database.settings(), application_name="t", max_size=1)

    @pytest.mark.parametrize("place", ["SCHEMA public", "SCHEMA elsewhere", "DATABASE"])
    def test_it_refuses_a_right_to_create_objects(
        self, postgres_database: PostgresDatabase, place: str
    ) -> None:
        where = f"DATABASE {postgres_database.name}" if place == "DATABASE" else place
        grant = f"CREATE ON {where}"
        with postgres_database.connect(postgres_database.owner) as conn:
            conn.execute("CREATE SCHEMA IF NOT EXISTS elsewhere")
            conn.execute(f"GRANT {grant} TO {postgres_database.app}")
            conn.commit()
            try:
                with pytest.raises(ConfigurationError, match="more than the app role's rights"):
                    postgres.open_pool(
                        postgres_database.settings(), application_name="t", max_size=1
                    )
            finally:
                conn.execute(f"REVOKE {grant} FROM {postgres_database.app}")

    @pytest.mark.usefixtures("migrated_database")
    def test_a_wrong_password_refuses_and_is_not_shown(
        self,
        postgres_database: PostgresDatabase,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        monkeypatch.setattr(postgres, "_OPEN_TIMEOUT_SECONDS", 1.0)
        # The package logger does not propagate, so caplog would miss our own records.
        monkeypatch.setattr(logging.getLogger(LOGGER_NAME), "propagate", True)
        wrong = "a-wrong-password-nobody-may-see"  # pragma: allowlist secret
        (tmp_path / "wrong").write_text(wrong, encoding="utf-8")
        settings = postgres_database.settings().model_copy(
            update={"password_file": str(tmp_path / "wrong")}
        )
        with caplog.at_level(logging.DEBUG), caplog.at_level(logging.DEBUG, logger=LOGGER_NAME):
            postgres.open_pool(
                postgres_database.settings(), application_name="right", max_size=1
            ).close()
            assert "PostgreSQL pool open: right" in caplog.text, "our own records are seen"
            with pytest.raises(DatabaseError) as refusal:
                postgres.open_pool(settings, application_name="t", max_size=1)
        assert postgres_database.password not in caplog.text
        assert "password authentication failed" in caplog.text, "the operator sees the cause"
        assert wrong not in caplog.text
        assert wrong not in f"{refusal.value!r} {refusal.value}"
        assert refusal.value.__cause__ is None

    def test_an_unreachable_server_refuses(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(postgres, "_OPEN_TIMEOUT_SECONDS", 0.5)
        (tmp_path / "password").write_text("unused", encoding="utf-8")
        settings = DatabaseSettings(
            host=str(tmp_path / "no-socket-here"), password_file=str(tmp_path / "password")
        )
        with pytest.raises(DatabaseError, match="Could not connect to PostgreSQL"):
            postgres.open_pool(settings, application_name="t", max_size=1)

    def test_an_unreadable_password_file_refuses_naming_the_variable_only(
        self, tmp_path: Path
    ) -> None:
        missing = tmp_path / "missing-password-file"
        settings = DatabaseSettings(host="db", password_file=str(missing))
        with pytest.raises(ConfigurationError, match="DB_PASSWORD_FILE") as refusal:
            postgres.open_pool(settings, application_name="t", max_size=1)
        assert str(missing) not in str(refusal.value)

    def test_no_host_refuses(self, clean_env: pytest.MonkeyPatch) -> None:
        with pytest.raises(ConfigurationError, match="DB_HOST"):
            postgres.open_pool(DatabaseSettings(), application_name="t", max_size=1)


def _synchronous_commit(conn: psycopg.Connection) -> str:
    row = conn.execute("SHOW synchronous_commit").fetchone()
    assert row is not None
    return str(row[0])


class TestAsynchronousCommitIsForIngestOnly:
    @pytest.mark.usefixtures("migrated_database")
    def test_it_is_off_inside_and_on_again_after(
        self, postgres_database: PostgresDatabase, notes: str
    ) -> None:
        # One connection, so every step below reuses the same session.
        with postgres.open_pool(
            postgres_database.settings(), application_name="t", max_size=1
        ) as pool:
            with pool.connection() as conn:
                backend = conn.info.backend_pid
                assert _synchronous_commit(conn) == "on"
            with postgres.ingest_transaction(pool) as conn:
                assert conn.info.backend_pid == backend
                assert _synchronous_commit(conn) == "off"
                conn.execute("INSERT INTO notes (body) VALUES ('ingested')")
            with pool.connection() as conn:
                assert conn.info.backend_pid == backend
                assert _synchronous_commit(conn) == "on"
                assert conn.execute("SELECT count(*) FROM notes").fetchone() == (2,)

    @pytest.mark.usefixtures("migrated_database")
    def test_a_failed_ingest_rolls_back_and_leaves_it_on(
        self, postgres_database: PostgresDatabase, notes: str
    ) -> None:
        with postgres.open_pool(
            postgres_database.settings(), application_name="t", max_size=1
        ) as pool:
            with (
                pytest.raises(RuntimeError, match="halfway"),
                postgres.ingest_transaction(pool) as conn,
            ):
                conn.execute("INSERT INTO notes (body) VALUES ('half')")
                raise RuntimeError("halfway")
            with pool.connection() as conn:
                assert _synchronous_commit(conn) == "on"
                assert conn.execute("SELECT count(*) FROM notes").fetchone() == (1,)

    def test_only_the_ingest_transaction_relaxes_it(self) -> None:
        """No other module names the setting, and here only ``ingest_transaction`` does."""
        named = [p.name for p in _SRC.rglob("*.py") if "synchronous_commit" in p.read_text("utf-8")]
        assert named == ["postgres.py"]
        relaxing = inspect.getsource(postgres.ingest_transaction)
        assert "SET LOCAL synchronous_commit = off" in relaxing
        assert "synchronous_commit" not in inspect.getsource(postgres).replace(relaxing, "")


class TestConnectionsComeFromThePool:
    @pytest.mark.decision("D54")
    def test_no_module_opens_a_connection_of_its_own(self) -> None:
        """A direct connection would skip the pool's refusal of a privileged role.

        The one exception is the migrate job's runner, which connects as the owner
        the pool refuses, and does so once (D54).
        """
        connects = [
            f"{path.relative_to(_SRC).as_posix()}:{node.lineno}"
            for path in sorted(_SRC.rglob("*.py"))
            if "psycopg" in (text := path.read_text(encoding="utf-8"))
            for node in ast.walk(ast.parse(text))
            if (
                isinstance(node, ast.Attribute)
                and node.attr == "connect"
                and ast.unparse(node.value).split(".")[-1]
                in {"psycopg", "Connection", "AsyncConnection"}
            )
            or (
                isinstance(node, ast.ImportFrom)
                and node.module == "psycopg"
                and any(alias.name == "connect" for alias in node.names)
            )
        ]
        assert [c.split(":")[0] for c in connects] == ["database/migrate.py"], connects


def _point_at(env: pytest.MonkeyPatch, database: PostgresDatabase, master_key: Path | None) -> None:
    env.setenv("DB_HOST", database.host)
    env.setenv("DB_PORT", str(database.port))
    env.setenv("DB_NAME", database.name)
    env.setenv("DB_ROLE", database.app)
    env.setenv("DB_PASSWORD_FILE", str(database.password_file))
    if master_key is not None:
        env.setenv("DB_COLUMN_MASTER_KEY_FILE", str(master_key))


@pytest.fixture
def master_key_file(tmp_path: Path) -> Path:
    """A column master key file as deploy/create-secrets.sh writes one."""
    path = tmp_path / "db_column_master_key"
    path.write_text(secrets.token_hex(32) + "\n", encoding="utf-8")
    return path


@pytest.mark.decision("D55")
class TestApiLifespan:
    """The API opens the pool and the column key ring at start, refuses to start
    without either, and closes the pool at shutdown."""

    @staticmethod
    def _run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple[object, object]:
        app_module = importlib.import_module("sec_generative_search.api.app")
        monkeypatch.chdir(tmp_path)  # DB_CHROMA_PATH must lie inside the working directory
        # Absolute: ChromaDB shares one open store per path string in a process, so the
        # default relative path would hand this boot an earlier test's store, whose files
        # SQLite can no longer open from here ("unable to open database file").
        monkeypatch.setenv("DB_CHROMA_PATH", str(tmp_path / "chroma"))
        monkeypatch.setattr(app_module, "build_embedder", lambda _settings: object())
        reload_settings()

        async def boot() -> tuple[object, object]:
            app = FastAPI()
            async with app_module.lifespan(app):
                pool = app.state.postgres
                with pool.connection() as conn:
                    user = conn.execute("SELECT current_user").fetchone()[0]
            return pool, user

        try:
            return asyncio.run(boot())
        finally:
            files = list(tmp_path.rglob("chroma.sqlite3"))
            assert len(files) == 1, "this boot opened another test's ChromaDB"

    @pytest.mark.usefixtures("empty_tables")
    def test_it_connects_as_the_app_role(
        self,
        migrated_database: PostgresDatabase,
        clean_env: pytest.MonkeyPatch,
        tmp_path: Path,
        master_key_file: Path,
    ) -> None:
        _point_at(clean_env, migrated_database, master_key_file)
        pool, user = self._run(clean_env, tmp_path)
        assert user == migrated_database.app
        assert pool.closed
        with migrated_database.connect(migrated_database.owner) as conn:
            assert conn.execute("SELECT version FROM column_data_keys").fetchall() == [(1,)]

    @pytest.mark.usefixtures("empty_tables")
    @pytest.mark.decision("D61", "D134")
    def test_it_takes_the_public_recovery_key_and_never_the_private_one(
        self,
        migrated_database: PostgresDatabase,
        clean_env: pytest.MonkeyPatch,
        tmp_path: Path,
        master_key_file: Path,
    ) -> None:
        _point_at(clean_env, migrated_database, master_key_file)
        app_module = importlib.import_module("sec_generative_search.api.app")
        embedders: list[object] = []
        clean_env.setattr(app_module, "build_embedder", lambda s: embedders.append(s) or object())
        clean_env.chdir(tmp_path)
        clean_env.setenv("DB_CHROMA_PATH", str(tmp_path / "chroma"))
        private = rsa.generate_private_key(65537, 3072)
        path = tmp_path / "recovery.pem"
        clean_env.setenv("API_RECOVERY_PUBLIC_KEY_FILE", str(path))
        reload_settings()

        async def boot() -> tuple[object, ChatHistoryMode]:
            app = FastAPI()
            async with app_module.lifespan(app):
                return app.state.recovery_public_key, app.state.chat_history_mode

        path.write_bytes(private.private_bytes(Encoding.PEM, PrivateFormat.PKCS8, NoEncryption()))
        with pytest.raises(ConfigurationError, match="holds a private key"):
            asyncio.run(boot())
        assert embedders == [], "refused before anything else started"

        path.write_bytes(
            private.public_key().public_bytes(Encoding.PEM, PublicFormat.SubjectPublicKeyInfo)
        )
        key, mode = asyncio.run(boot())
        assert isinstance(key, RecoveryPublicKey)
        # Private is the mode until an admin can choose another (step 3).
        assert mode is ChatHistoryMode.PRIVATE

    @pytest.mark.decision("D25", "D8")
    @pytest.mark.usefixtures("empty_tables")
    def test_it_deletes_old_rate_counters_and_an_outage_only_skips_a_turn(
        self,
        migrated_database: PostgresDatabase,
        clean_env: pytest.MonkeyPatch,
        tmp_path: Path,
        master_key_file: Path,
    ) -> None:
        """Expired sessions as well: the vault's unlocking piece goes with them (D8)."""
        _point_at(clean_env, migrated_database, master_key_file)
        app_module = importlib.import_module("sec_generative_search.api.app")
        clean_env.setattr(app_module, "_CLEAN_UP_SECONDS", 0.01)
        clean_env.setattr(app_module, "build_embedder", lambda _settings: object())
        clean_env.chdir(tmp_path)
        clean_env.setenv("DB_CHROMA_PATH", str(tmp_path / "chroma"))
        clean_up, turns = RateCounterStore.clean_up, []

        def first_turn_fails(store: RateCounterStore) -> int:
            turns.append(1)
            if len(turns) == 1:
                raise DatabaseUnavailableError("down")
            return clean_up(store)

        clean_env.setattr(RateCounterStore, "clean_up", first_turn_fails)
        reload_settings()

        async def rows_left() -> int:
            app = FastAPI()
            async with app_module.lifespan(app):
                counters = app.state.rate_counters
                yesterday = datetime.now(UTC) - timedelta(days=1)
                counters.hit("general", Subject.ACCOUNT, 1, 1, now=yesterday)
                with app.state.postgres.connection() as conn:
                    conn.execute(
                        "WITH ada AS (INSERT INTO users (username, role) VALUES ('ada', 'user') "
                        "RETURNING id) INSERT INTO sessions (id_hash, user_id, created_at, "
                        "last_seen_at, idle_expires_at, vault_unlock) "
                        "SELECT %s, id, %s, %s, %s, %s FROM ada",
                        (b"h" * 32, yesterday, yesterday, yesterday, b"p" * 32),
                    )
                rows = 2
                deadline = time.monotonic() + 10
                while rows and time.monotonic() < deadline:
                    await asyncio.sleep(0.02)
                    with app.state.postgres.connection() as conn:
                        rows = conn.execute(
                            "SELECT (SELECT count(*) FROM rate_counters) "
                            "+ (SELECT count(*) FROM sessions)"
                        ).fetchone()[0]
            return rows

        assert asyncio.run(rows_left()) == 0
        assert len(turns) > 1

    @pytest.mark.decision("D54")
    def test_an_unmigrated_database_refuses_start(
        self,
        fresh_database: PostgresDatabase,
        clean_env: pytest.MonkeyPatch,
        tmp_path: Path,
        master_key_file: Path,
    ) -> None:
        _point_at(clean_env, fresh_database, master_key_file)
        with pytest.raises(DatabaseError, match="at version none; this release expects"):
            self._run(clean_env, tmp_path)

    @pytest.mark.decision("D126")
    def test_without_a_host_the_api_refuses_to_start(
        self, clean_env: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """PostgreSQL is required from WI-1.4: there is no SQLite to fall back to."""
        with pytest.raises(ConfigurationError, match="set DB_HOST"):
            self._run(clean_env, tmp_path)

    @pytest.mark.decision("D006", "D061", "D126")
    @pytest.mark.usefixtures("empty_tables")
    def test_without_the_column_master_key_the_api_refuses_to_start(
        self,
        migrated_database: PostgresDatabase,
        clean_env: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        _point_at(clean_env, migrated_database, None)
        with pytest.raises(ConfigurationError, match="DB_COLUMN_MASTER_KEY_FILE"):
            self._run(clean_env, tmp_path)
        assert postgres._process_pool is None, "the pool closed with the refusal"
        with migrated_database.connect(migrated_database.owner) as conn:
            assert conn.execute("SELECT count(*) FROM column_data_keys").fetchone() == (0,)

    @pytest.mark.decision("D006", "D061", "D126")
    @pytest.mark.usefixtures("empty_tables")
    def test_another_master_key_refuses_to_start(
        self,
        migrated_database: PostgresDatabase,
        clean_env: pytest.MonkeyPatch,
        tmp_path: Path,
        master_key_file: Path,
    ) -> None:
        """A master key file swapped after the first start cannot open the data key."""
        _point_at(clean_env, migrated_database, master_key_file)
        self._run(clean_env, tmp_path)
        master_key_file.write_text(secrets.token_hex(32) + "\n", encoding="utf-8")
        with pytest.raises(ColumnEncryptionError, match="data key"):
            self._run(clean_env, tmp_path)
