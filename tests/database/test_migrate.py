"""The migration runner and the app's version check (D54; WI-1.2).

The runner tests need a throwaway PostgreSQL server (``fresh_database``) and
skip without one; CI's ``postgres`` job runs them on 18 and 19.
"""

from __future__ import annotations

import ast
import logging
import re
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

import psycopg
import pytest
from psycopg import errors, sql

from sec_generative_search.core.exceptions import ConfigurationError, DatabaseError
from sec_generative_search.core.logging import LOGGER_NAME
from sec_generative_search.database import migrate, postgres
from sec_generative_search.database.migrate import MIGRATION_LOCK_KEY, MigrationRun, run_migrations
from sec_generative_search.database.schema import (
    NO_TRANSACTION_MARK,
    expected_version,
    load_migrations,
)
from tests.conftest import PostgresDatabase

pytestmark = [pytest.mark.security, pytest.mark.decision("D54")]

_SRC = Path(migrate.__file__).resolve().parents[1]


@pytest.fixture
def files(fresh_database: PostgresDatabase, tmp_path: Path) -> Path:
    """The shipped migration files, with the test database's role names."""
    return fresh_database.migration_files(tmp_path / "migrations")


def _run(database: PostgresDatabase, directory: Path) -> MigrationRun:
    return run_migrations(database.settings(database.owner), directory=directory)


def _recorded(database: PostgresDatabase) -> list[tuple[int, str, str]]:
    with database.connect(database.owner) as conn:
        if conn.execute("SELECT to_regclass('public.schema_migrations')").fetchone() == (None,):
            return []
        return conn.execute(
            "SELECT version, name, checksum FROM schema_migrations ORDER BY version"
        ).fetchall()


def _locks_held(admin: psycopg.Connection, database: PostgresDatabase) -> int:
    """Advisory locks still granted in *database*: a finished run holds none.

    The runner's connection is closed when it returns, but its server process
    lets go a moment later, so a count above zero is read again for up to 5 s.
    """
    deadline = time.monotonic() + 5
    while True:
        row = admin.execute(
            "SELECT count(*) FROM pg_locks l JOIN pg_database d ON d.oid = l.database "
            "WHERE l.locktype = 'advisory' AND l.granted AND d.datname = %s",
            (database.name,),
        ).fetchone()
        assert row is not None
        if int(row[0]) == 0 or time.monotonic() > deadline:
            return int(row[0])
        time.sleep(0.05)


def _exists(database: PostgresDatabase, relation: str) -> bool:
    with database.connect(database.owner) as conn:
        row = conn.execute("SELECT to_regclass(%s)", (relation,)).fetchone()
        return row is not None and row[0] is not None


@contextmanager
def _captured(caplog: pytest.LogCaptureFixture) -> Iterator[None]:
    """Let ``caplog`` see the package's own records: its logger does not propagate."""
    package = logging.getLogger(LOGGER_NAME)
    before = package.propagate
    package.propagate = True
    try:
        with caplog.at_level(logging.DEBUG, logger=LOGGER_NAME):
            yield
    finally:
        package.propagate = before


def _in_thread(target: Callable[[], object], seconds: float) -> list[object]:
    """Run *target* in a thread; its result or exception, or nothing if it is still running."""
    results: list[object] = []

    def run() -> None:
        try:
            results.append(target())
        except BaseException as exc:  # reported by the caller's assertion
            results.append(exc)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(timeout=seconds)
    return results


@contextmanager
def _superuser(admin: psycopg.Connection, role: str) -> Iterator[None]:
    name = sql.Identifier(role)
    admin.execute(sql.SQL("ALTER ROLE {} SUPERUSER").format(name))
    try:
        yield
    finally:
        admin.execute(sql.SQL("ALTER ROLE {} NOSUPERUSER").format(name))


class TestApplying:
    def test_it_applies_v1_on_an_empty_database(
        self, fresh_database: PostgresDatabase, files: Path
    ) -> None:
        shipped = load_migrations(files)
        run = _run(fresh_database, files)
        assert run == MigrationRun(applied=tuple(m.name for m in shipped), version=len(shipped))
        assert run.version == expected_version() >= 1
        assert _recorded(fresh_database) == [(m.version, m.name, m.checksum) for m in shipped]
        with fresh_database.connect(fresh_database.owner) as conn:
            owner = conn.execute(
                "SELECT tableowner FROM pg_tables WHERE tablename = 'schema_migrations'"
            ).fetchone()
        assert owner == (fresh_database.owner,)

    def test_a_second_run_changes_nothing(
        self, fresh_database: PostgresDatabase, files: Path
    ) -> None:
        _run(fresh_database, files)
        before = _recorded(fresh_database)
        assert _run(fresh_database, files) == MigrationRun(applied=(), version=len(before))
        assert _recorded(fresh_database) == before

    def test_the_app_and_maintenance_only_read_the_runners_table(
        self, fresh_database: PostgresDatabase, files: Path
    ) -> None:
        _run(fresh_database, files)
        for role in (fresh_database.app, fresh_database.maintenance):
            with fresh_database.connect(role) as conn:
                assert conn.execute("SELECT max(version) FROM schema_migrations").fetchone() == (
                    expected_version(),
                )
            for statement in (
                "INSERT INTO schema_migrations (version, name, checksum) "
                "VALUES (99, 'x', repeat('0', 64))",
                "UPDATE schema_migrations SET version = 99",
                "DELETE FROM schema_migrations",
                "TRUNCATE schema_migrations",
            ):
                with (
                    fresh_database.connect(role) as conn,
                    pytest.raises(errors.InsufficientPrivilege),
                ):
                    conn.execute(statement)

    def test_write_rights_granted_by_hand_are_taken_back(
        self, fresh_database: PostgresDatabase, files: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        _run(fresh_database, files)
        app, maintenance = (
            sql.Identifier(fresh_database.app),
            sql.Identifier(fresh_database.maintenance),
        )
        with fresh_database.connect(fresh_database.owner) as conn:
            conn.execute(sql.SQL("GRANT INSERT, UPDATE ON schema_migrations TO {}").format(app))
            conn.execute(sql.SQL("GRANT ALL ON schema_migrations TO {}").format(maintenance))
            conn.execute("GRANT DELETE, TRUNCATE ON schema_migrations TO PUBLIC")
        with _captured(caplog):
            _run(fresh_database, files)
        assert "Took back a right on schema_migrations" in caplog.text
        with fresh_database.connect(fresh_database.owner) as conn:
            left = conn.execute(
                "SELECT a.grantee::regrole::text, a.privilege_type "
                "FROM pg_class c CROSS JOIN LATERAL aclexplode(c.relacl) a "
                "WHERE c.oid = 'schema_migrations'::regclass AND a.grantee <> c.relowner "
                "ORDER BY 1"
            ).fetchall()
        assert sorted(left) == sorted(
            [(fresh_database.app, "SELECT"), (fresh_database.maintenance, "SELECT")]
        )
        with (
            fresh_database.connect(fresh_database.app) as conn,
            pytest.raises(errors.InsufficientPrivilege),
        ):
            conn.execute("DELETE FROM schema_migrations")

    def test_every_object_goes_into_public(
        self, fresh_database: PostgresDatabase, files: Path
    ) -> None:
        # The owner may create a schema named after itself, first on the default path.
        with fresh_database.connect(fresh_database.owner) as conn:
            conn.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(fresh_database.owner)))
        version = len(load_migrations(files)) + 1
        (files / f"{version:04d}_placed.sql").write_text("CREATE TABLE placed (i int);", "utf-8")
        _run(fresh_database, files)
        assert _exists(fresh_database, "public.placed")
        assert _exists(fresh_database, "public.schema_migrations")
        with fresh_database.connect(fresh_database.owner) as conn:
            assert conn.execute(
                "SELECT count(*) FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace "
                "WHERE n.nspname = current_user"
            ).fetchone() == (0,)

    def test_each_file_runs_in_one_transaction_with_its_record(
        self, fresh_database: PostgresDatabase, files: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        _run(fresh_database, files)
        before = _recorded(fresh_database)
        value = "a-row-value-nobody-may-see"
        (files / f"{len(before) + 1:04d}_half.sql").write_text(
            f"CREATE TABLE half (i int);\nSELECT '{value}'::int;\n", encoding="utf-8"
        )
        with _captured(caplog), pytest.raises(DatabaseError) as refusal:
            _run(fresh_database, files)
        assert "Applying migration" in caplog.text, "the runner's own records are seen"
        assert "was not recorded" in str(refusal.value)
        assert "SQLSTATE 22P02" in str(refusal.value)
        # The server's error text quotes values; the message and the log never do.
        assert value not in f"{refusal.value!r} {refusal.value} {caplog.text}"
        assert not _exists(fresh_database, "half"), "the file's first statement rolled back"
        assert _recorded(fresh_database) == before

    def test_a_file_and_its_record_commit_together(
        self,
        fresh_database: PostgresDatabase,
        postgres_admin: psycopg.Connection,
        files: Path,
    ) -> None:
        """The file succeeds and its record fails: neither remains, and the lock is freed."""
        _run(fresh_database, files)
        assert _locks_held(postgres_admin, fresh_database) == 0, "a finished run lets go"
        before = _recorded(fresh_database)
        pending = files / f"{len(before) + 1:04d}_together.sql"
        pending.write_text(
            "CREATE TABLE together (i int);\n"
            "CREATE FUNCTION refuse_record() RETURNS trigger LANGUAGE plpgsql AS\n"
            "$$ BEGIN RAISE EXCEPTION 'no record'; END $$;\n"
            "CREATE TRIGGER refuse_record BEFORE INSERT ON schema_migrations\n"
            "    FOR EACH ROW EXECUTE FUNCTION refuse_record();\n",
            encoding="utf-8",
        )
        with pytest.raises(DatabaseError, match="SQLSTATE P0001"):
            _run(fresh_database, files)
        assert _locks_held(postgres_admin, fresh_database) == 0, "a failed run lets go"
        assert not _exists(fresh_database, "together"), "the file rolled back with its record"
        assert _recorded(fresh_database) == before
        # So the next run does not wait.
        pending.write_text("CREATE TABLE together (i int);", encoding="utf-8")
        results = _in_thread(lambda: _run(fresh_database, files), seconds=15)
        assert len(results) == 1 and isinstance(results[0], MigrationRun), results
        assert results[0].applied == (pending.name,)

    def test_a_file_that_ends_its_own_transaction_refuses(
        self, fresh_database: PostgresDatabase, files: Path
    ) -> None:
        _run(fresh_database, files)
        before = _recorded(fresh_database)
        (files / f"{len(before) + 1:04d}_commits.sql").write_text(
            "CREATE TABLE early (i int);\nCOMMIT;\n", encoding="utf-8"
        )
        with pytest.raises(DatabaseError, match="controls its own transaction") as refusal:
            _run(fresh_database, files)
        assert "line 2" in str(refusal.value) and "COMMIT" in str(refusal.value)
        assert not _exists(fresh_database, "early"), "refused before any of it ran"
        assert _recorded(fresh_database) == before

    def test_a_no_transaction_file_runs_outside_a_transaction(
        self, fresh_database: PostgresDatabase, files: Path
    ) -> None:
        version = len(load_migrations(files)) + 1
        (files / f"{version:04d}_table.sql").write_text("CREATE TABLE t (i int);", "utf-8")
        index = f"{version + 1:04d}_index.sql"
        concurrently = "CREATE INDEX CONCURRENTLY t_i ON t (i);\n"
        (files / index).write_text(concurrently, "utf-8")
        with pytest.raises(DatabaseError, match="SQLSTATE 25001"):
            _run(fresh_database, files)  # PostgreSQL refuses it inside a transaction
        assert [row[0] for row in _recorded(fresh_database)][-1] == version
        (files / index).write_text(f"{NO_TRANSACTION_MARK}\n{concurrently}", "utf-8")
        # The changed file was never applied, so it is not "an applied file that changed".
        assert _run(fresh_database, files).applied == (index,)
        with fresh_database.connect(fresh_database.owner) as conn:
            assert conn.execute(
                "SELECT indisvalid FROM pg_index WHERE indexrelid = 't_i'::regclass"
            ).fetchone() == (True,)


class TestInvalidIndexes:
    """A failed ``CREATE INDEX CONCURRENTLY`` leaves an index that is never used, and
    whose name makes ``IF NOT EXISTS`` skip the build on the next run."""

    @pytest.fixture
    def failed(self, fresh_database: PostgresDatabase, files: Path) -> str:
        """A unique index whose build failed on duplicate rows, since removed."""
        version = len(load_migrations(files)) + 1
        (files / f"{version:04d}_table.sql").write_text(
            "CREATE TABLE t (i int, j int);\nINSERT INTO t VALUES (1, 1), (1, 1);\n"
            "CREATE INDEX t_j ON t (j);\n",
            "utf-8",
        )
        index = f"{version + 1:04d}_index.sql"
        (files / index).write_text(
            f"{NO_TRANSACTION_MARK}\n"
            "CREATE UNIQUE INDEX CONCURRENTLY IF NOT EXISTS t_i ON t (i);\n",
            "utf-8",
        )
        with pytest.raises(DatabaseError, match="SQLSTATE 23505"):
            _run(fresh_database, files)
        assert self._valid(fresh_database) == {"t_i": False, "t_j": True}
        with fresh_database.connect(fresh_database.owner) as conn:
            conn.execute("DELETE FROM t")
        return index

    @staticmethod
    def _valid(database: PostgresDatabase) -> dict[str, bool]:
        with database.connect(database.owner) as conn:
            return dict(
                conn.execute(
                    "SELECT indexrelid::regclass::text, indisvalid FROM pg_index "
                    "WHERE indrelid = 't'::regclass"
                ).fetchall()
            )

    def test_the_next_run_drops_it_and_builds_it_again(
        self, fresh_database: PostgresDatabase, files: Path, failed: str
    ) -> None:
        assert _run(fresh_database, files).applied == (failed,)
        assert self._valid(fresh_database) == {"t_i": True, "t_j": True}

    def test_a_file_that_leaves_one_is_not_recorded(
        self,
        fresh_database: PostgresDatabase,
        files: Path,
        failed: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(migrate, "_drop_invalid_indexes", lambda _conn: None)
        with pytest.raises(DatabaseError, match="left an invalid index"):
            _run(fresh_database, files)
        assert failed not in {name for _, name, _ in _recorded(fresh_database)}

    def test_a_build_still_running_elsewhere_is_left_alone(
        self,
        fresh_database: PostgresDatabase,
        files: Path,
        failed: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(migrate, "MAINTENANCE_LIMITS", postgres.TimeLimits(statement=0, lock=1))
        with fresh_database.connect(fresh_database.owner) as builder:
            # The lock CREATE INDEX CONCURRENTLY holds on its table for the whole build.
            builder.execute("LOCK TABLE t IN SHARE UPDATE EXCLUSIVE MODE")
            with pytest.raises(DatabaseError, match="SQLSTATE 55P03"):
                _run(fresh_database, files)
        assert self._valid(fresh_database)["t_i"] is False
        assert failed not in {name for _, name, _ in _recorded(fresh_database)}

    def test_a_partitioned_index_waiting_for_its_parts_is_not_a_failed_build(
        self, fresh_database: PostgresDatabase, files: Path
    ) -> None:
        version = len(load_migrations(files)) + 1
        (files / f"{version:04d}_parted.sql").write_text(
            "CREATE TABLE p (i int) PARTITION BY RANGE (i);\n"
            "CREATE TABLE p1 PARTITION OF p FOR VALUES FROM (0) TO (9);\n"
            "CREATE INDEX p_i ON ONLY p (i);\n",
            "utf-8",
        )
        index = f"{version + 1:04d}_part.sql"
        (files / index).write_text(
            f"{NO_TRANSACTION_MARK}\nCREATE INDEX CONCURRENTLY IF NOT EXISTS p1_i ON p1 (i);\n",
            "utf-8",
        )
        assert index in _run(fresh_database, files).applied
        assert _exists(fresh_database, "p_i")


# Files that end their own transaction, by the case WI-1.4's build note names.
_OWN_TXN: dict[str, str] = {
    "a trailing commit": "CREATE TABLE a (i int);\nCOMMIT;\n",
    "commit then a failure": "CREATE TABLE a (i int);\nCOMMIT;\nSELECT 'x'::int;\n",
    "commit and chain then success": "CREATE TABLE a (i int);\nCOMMIT AND CHAIN;\n"
    "CREATE TABLE b (i int);\n",
    "rollback and chain then success": "CREATE TABLE a (i int);\nROLLBACK AND CHAIN;\n"
    "CREATE TABLE b (i int);\n",
    "commit and chain then a failure": "CREATE TABLE a (i int);\nCOMMIT AND CHAIN;\n"
    "SELECT 'x'::int;\n",
    "rollback and chain, a change, commit and chain, a failure": (
        "CREATE TABLE a (i int);\nROLLBACK AND CHAIN;\nCREATE TABLE b (i int);\n"
        "COMMIT AND CHAIN;\nSELECT 'x'::int;\n"
    ),
}


class TestFilesThatEndTheirOwnTransaction:
    """WI-1.4's build note: the text scan refuses before a file runs, and the server's
    transaction ID catches what the scan misses (here the scan is switched off)."""

    @pytest.fixture
    def pending(self, fresh_database: PostgresDatabase, files: Path) -> Path:
        _run(fresh_database, files)
        return files / f"{len(_recorded(fresh_database)) + 1:04d}_pending.sql"

    @pytest.fixture
    def no_scan(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(migrate, "find_transaction_control", lambda _text: None)

    @pytest.mark.parametrize("body", _OWN_TXN.values(), ids=_OWN_TXN.keys())
    def test_the_scan_refuses_every_case_before_it_runs(
        self, fresh_database: PostgresDatabase, files: Path, pending: Path, body: str
    ) -> None:
        before = _recorded(fresh_database)
        pending.write_text(body, encoding="utf-8")
        with pytest.raises(DatabaseError, match="controls its own transaction; nothing"):
            _run(fresh_database, files)
        assert not _exists(fresh_database, "a") and not _exists(fresh_database, "b")
        assert _recorded(fresh_database) == before

    @pytest.mark.parametrize(
        ("case", "message", "committed"),
        [
            ("a trailing commit", "ended its own transaction; part of it may be committed", "a"),
            ("commit then a failure", "failed and was not recorded; part of it may be", "a"),
            ("commit and chain then success", "ended its own transaction; part of it may", "a"),
            ("rollback and chain then success", r"ended its own transaction\.", None),
            ("commit and chain then a failure", "failed and was not recorded; part of it", "a"),
        ],
    )
    def test_the_server_proves_the_rest_and_says_what_may_be_committed(
        self,
        fresh_database: PostgresDatabase,
        files: Path,
        pending: Path,
        no_scan: None,
        case: str,
        message: str,
        committed: str | None,
    ) -> None:
        before = _recorded(fresh_database)
        pending.write_text(_OWN_TXN[case], encoding="utf-8")
        with pytest.raises(DatabaseError, match=message):
            _run(fresh_database, files)
        assert _recorded(fresh_database) == before, "never recorded"
        assert not _exists(fresh_database, "b"), "the part after the chain rolled back"
        assert _exists(fresh_database, "a") == (committed == "a")

    def test_only_the_scan_sees_a_rollback_chain_before_a_commit_chain(
        self, fresh_database: PostgresDatabase, files: Path, pending: Path, no_scan: None
    ) -> None:
        """The first transaction rolled back, so the server cannot tell that the second
        committed: the reason the scan runs first."""
        before = _recorded(fresh_database)
        pending.write_text(
            _OWN_TXN["rollback and chain, a change, commit and chain, a failure"], "utf-8"
        )
        with pytest.raises(DatabaseError, match=r"failed and was not recorded\. "):
            _run(fresh_database, files)
        assert _recorded(fresh_database) == before
        assert _exists(fresh_database, "b"), "committed, and not provable by the server"

    @pytest.mark.parametrize(
        "body",
        [
            "-- COMMIT;\n/* END; */\nCREATE TABLE a (i int);\n",
            "CREATE TABLE a (i int);\nDO $$ BEGIN PERFORM 1; END $$;\n",
            "CREATE FUNCTION f() RETURNS int LANGUAGE sql BEGIN ATOMIC SELECT 1; END;\n"
            "CREATE TABLE a (i int);\n",
            "SAVEPOINT s;\nCREATE TABLE b (i int);\nROLLBACK TO SAVEPOINT s;\n"
            "CREATE TABLE a (i int);\nRELEASE SAVEPOINT s;\n",
        ],
        ids=["comments", "a do body", "a begin atomic body", "savepoints"],
    )
    def test_comments_bodies_and_savepoints_apply(
        self, fresh_database: PostgresDatabase, files: Path, pending: Path, body: str
    ) -> None:
        pending.write_text(body, encoding="utf-8")
        assert _run(fresh_database, files).applied == (pending.name,)
        assert _exists(fresh_database, "a") and not _exists(fresh_database, "b")

    def test_a_commit_inside_a_do_body_is_refused_by_postgresql(
        self, fresh_database: PostgresDatabase, files: Path, pending: Path
    ) -> None:
        before = _recorded(fresh_database)
        pending.write_text(
            "CREATE TABLE a (i int);\nDO $$ BEGIN COMMIT; END $$;\n", encoding="utf-8"
        )
        with pytest.raises(DatabaseError, match=r"SQLSTATE 2D000") as refusal:
            _run(fresh_database, files)
        assert "part of it may be committed" not in str(refusal.value)
        assert not _exists(fresh_database, "a")
        assert _recorded(fresh_database) == before


class TestTwoRunners:
    def test_a_runner_waits_while_another_holds_the_lock(
        self,
        fresh_database: PostgresDatabase,
        postgres_admin: psycopg.Connection,
        files: Path,
    ) -> None:
        results: list[MigrationRun | BaseException] = []

        def second() -> None:
            try:
                results.append(_run(fresh_database, files))
            except BaseException as exc:  # reported by the assertion below
                results.append(exc)

        with fresh_database.connect(fresh_database.owner) as holder:
            holder.execute("SELECT pg_advisory_lock(%s)", (MIGRATION_LOCK_KEY,))
            thread = threading.Thread(target=second)
            thread.start()
            deadline = time.monotonic() + 15
            waiting = False
            while not waiting and time.monotonic() < deadline:
                waiting = postgres_admin.execute(
                    "SELECT count(*) = 1 FROM pg_stat_activity WHERE datname = %s "
                    "AND application_name = 'sec-gs-migrate' AND wait_event = 'advisory'",
                    (fresh_database.name,),
                ).fetchone() == (True,)
                time.sleep(0.05)
            assert waiting, "the second runner waits on the lock"
            assert thread.is_alive()
            assert not _exists(fresh_database, "schema_migrations"), "and has changed nothing"
            holder.execute("SELECT pg_advisory_unlock(%s)", (MIGRATION_LOCK_KEY,))
        thread.join(timeout=30)
        assert len(results) == 1 and isinstance(results[0], MigrationRun), results
        assert results[0].version == len(load_migrations(files))

    @pytest.mark.decision("D074")
    def test_the_lock_limit_spares_the_wait_for_the_other_run_only(
        self, fresh_database: PostgresDatabase, tmp_path: Path
    ) -> None:
        """No limit while it waits for another run; then ten seconds for a table's lock."""
        (tmp_path / "0001_limits.sql").write_text(
            "CREATE TABLE limits AS SELECT name, setting FROM pg_settings WHERE name IN "
            "('lock_timeout', 'statement_timeout', 'idle_in_transaction_session_timeout');\n",
            encoding="utf-8",
        )
        _run(fresh_database, tmp_path)
        with fresh_database.connect(fresh_database.owner) as conn:
            shown = dict(conn.execute("SELECT name, setting FROM limits").fetchall())
        assert shown == {
            "lock_timeout": "10000",
            "statement_timeout": "0",
            "idle_in_transaction_session_timeout": "60000",
        }
        assert migrate._WAITING_LIMITS.lock == 0

    def test_the_role_script_waits_for_a_running_migrate_job(
        self,
        fresh_database: PostgresDatabase,
        postgres_admin: psycopg.Connection,
    ) -> None:
        with fresh_database.connect(fresh_database.owner) as holder:
            holder.execute("SELECT pg_advisory_lock(%s)", (MIGRATION_LOCK_KEY,))
            results = _in_thread(fresh_database.run_role_script, seconds=2)
            assert results == [], "it waits while a run holds the lock"
            waiting = postgres_admin.execute(
                "SELECT count(*) FROM pg_stat_activity WHERE datname = %s "
                "AND application_name = 'psql' AND wait_event = 'advisory'",
                (fresh_database.name,),
            ).fetchone()
            assert waiting == (1,)
            holder.execute("SELECT pg_advisory_unlock(%s)", (MIGRATION_LOCK_KEY,))
        deadline = time.monotonic() + 15
        while not results and time.monotonic() < deadline:
            time.sleep(0.05)
        assert len(results) == 1 and getattr(results[0], "returncode", None) == 0, results

    def test_two_runners_started_at_once_apply_each_file_once(
        self, fresh_database: PostgresDatabase, files: Path
    ) -> None:
        # Without the lock both would run this file: the second CREATE TABLE fails.
        version = len(load_migrations(files)) + 1
        (files / f"{version:04d}_slow.sql").write_text(
            "SELECT pg_sleep(0.5);\nCREATE TABLE once (i int);\n", encoding="utf-8"
        )
        start = threading.Barrier(2)
        results: list[MigrationRun | BaseException] = []

        def runner() -> None:
            start.wait()
            try:
                results.append(_run(fresh_database, files))
            except BaseException as exc:  # reported by the assertion below
                results.append(exc)

        threads = [threading.Thread(target=runner) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)
        assert all(isinstance(result, MigrationRun) for result in results), results
        applied = sorted(len(r.applied) for r in results if isinstance(r, MigrationRun))
        assert applied == [0, version]
        assert [row[0] for row in _recorded(fresh_database)] == list(range(1, version + 1))


class TestRefusingBeforeAnyChange:
    @pytest.fixture
    def migrated(self, fresh_database: PostgresDatabase, files: Path) -> list[tuple[int, str, str]]:
        """Applied up to v1, with a pending file that must never run after a refusal."""
        _run(fresh_database, files)
        before = _recorded(fresh_database)
        (files / f"{len(before) + 1:04d}_pending.sql").write_text(
            "CREATE TABLE pending (i int);", encoding="utf-8"
        )
        return before

    def _refused(self, database: PostgresDatabase, files: Path, match: str) -> None:
        with pytest.raises(DatabaseError, match=match):
            _run(database, files)
        assert not _exists(database, "pending")

    def test_an_applied_file_that_changed(
        self, fresh_database: PostgresDatabase, files: Path, migrated: list[tuple[int, str, str]]
    ) -> None:
        first = files / migrated[0][1]
        first.write_text(first.read_text("utf-8") + "-- edited\n", "utf-8")
        self._refused(fresh_database, files, "An applied migration file has changed")
        assert _recorded(fresh_database) == migrated

    def test_an_applied_file_that_was_renamed(
        self, fresh_database: PostgresDatabase, files: Path, migrated: list[tuple[int, str, str]]
    ) -> None:
        first = files / migrated[0][1]
        first.rename(files / "0001_renamed.sql")
        self._refused(fresh_database, files, "An applied migration file has changed")

    def test_a_database_newer_than_the_release(
        self, fresh_database: PostgresDatabase, files: Path, migrated: list[tuple[int, str, str]]
    ) -> None:
        newer = f"{len(migrated) + 1:04d}_newer.sql"
        with fresh_database.connect(fresh_database.owner) as conn:
            conn.execute(
                "INSERT INTO schema_migrations (version, name, checksum) "
                "VALUES (%s, %s, repeat('0', 64))",
                (len(migrated) + 1, newer),
            )
        (files / f"{len(migrated) + 1:04d}_pending.sql").unlink()
        self._refused(fresh_database, files, "newer than this release|has migrations up to")

    def test_a_gap_in_the_record(
        self, fresh_database: PostgresDatabase, files: Path, migrated: list[tuple[int, str, str]]
    ) -> None:
        later = load_migrations(files)[len(migrated)]
        with fresh_database.connect(fresh_database.owner) as conn:
            conn.execute(
                "INSERT INTO schema_migrations (version, name, checksum) VALUES (%s, %s, %s)",
                (later.version, "0000_recorded_only.sql", later.checksum),
            )
            conn.execute("DELETE FROM schema_migrations WHERE version = 1")
        self._refused(fresh_database, files, "has a gap")

    @pytest.mark.parametrize("role", ["app", "maintenance"])
    def test_a_role_that_does_not_own_the_database(
        self, fresh_database: PostgresDatabase, files: Path, role: str
    ) -> None:
        settings = fresh_database.settings(getattr(fresh_database, role))
        with pytest.raises(ConfigurationError, match="owner role"):
            run_migrations(settings, directory=files)
        assert not _exists(fresh_database, "schema_migrations")

    def test_a_superuser(
        self,
        fresh_database: PostgresDatabase,
        postgres_admin: psycopg.Connection,
        files: Path,
    ) -> None:
        with (
            _superuser(postgres_admin, fresh_database.owner),
            pytest.raises(ConfigurationError, match="never as a superuser"),
        ):
            _run(fresh_database, files)
        assert not _exists(fresh_database, "schema_migrations")

    def test_a_wrong_password_refuses_and_is_not_shown(
        self,
        fresh_database: PostgresDatabase,
        files: Path,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        wrong = "a-wrong-owner-password-nobody-may-see"  # pragma: allowlist secret
        (tmp_path / "wrong").write_text(wrong, encoding="utf-8")
        settings = fresh_database.settings(fresh_database.owner).model_copy(
            update={"password_file": str(tmp_path / "wrong")}
        )
        with _captured(caplog), pytest.raises(DatabaseError) as refusal:
            run_migrations(settings, directory=files)
        assert "Could not connect to PostgreSQL" in str(refusal.value)
        assert wrong not in f"{refusal.value!r} {refusal.value} {caplog.text}"
        assert refusal.value.__cause__ is None


class TestTheAppRefusesAnotherVersion:
    def test_an_unmigrated_database_refuses_the_pool(
        self, fresh_database: PostgresDatabase
    ) -> None:
        with pytest.raises(DatabaseError) as refusal:
            postgres.open_pool(fresh_database.settings(), application_name="t", max_size=1)
        assert str(refusal.value).startswith(
            f"The database schema is at version none; this release expects version "
            f"{expected_version()}."
        )
        assert "sec-rag migrate" in str(refusal.value)

    @pytest.mark.parametrize(
        ("offset", "hint"),
        [(1, "Run the migrate job"), (-1, "newer than this release")],
        ids=["behind", "ahead"],
    )
    def test_a_database_behind_or_ahead_refuses_naming_both_versions(
        self, fresh_database: PostgresDatabase, files: Path, offset: int, hint: str
    ) -> None:
        found = _run(fresh_database, files).version
        with fresh_database.connect(fresh_database.app) as conn:
            postgres.check_schema_version(conn, expected=found)  # the same version passes
            with pytest.raises(DatabaseError, match=hint) as refusal:
                postgres.check_schema_version(conn, expected=found + offset)
        assert str(refusal.value).startswith(
            f"The database schema is at version {found}; "
            f"this release expects version {found + offset}."
        )

    def test_the_pool_opens_on_the_expected_version(
        self, fresh_database: PostgresDatabase, files: Path
    ) -> None:
        _run(fresh_database, files)
        with (
            postgres.open_pool(fresh_database.settings(), application_name="t", max_size=1) as pool,
            pool.connection() as conn,
        ):
            assert conn.execute("SELECT current_user").fetchone() == (fresh_database.app,)

    def test_an_unreadable_version_refuses(
        self, fresh_database: PostgresDatabase, files: Path
    ) -> None:
        _run(fresh_database, files)
        with fresh_database.connect(fresh_database.owner) as conn:
            conn.execute(
                sql.SQL("REVOKE SELECT ON schema_migrations FROM {}").format(
                    sql.Identifier(fresh_database.app)
                )
            )
        with pytest.raises(DatabaseError, match="schema version could not be read"):
            postgres.open_pool(fresh_database.settings(), application_name="t", max_size=1)


class TestOnlyTheMigrateJobChangesTheSchema:
    def test_only_the_migrate_command_imports_the_runner(self) -> None:
        importers = sorted(
            path.relative_to(_SRC).as_posix()
            for path in _SRC.rglob("*.py")
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
            if (
                isinstance(node, ast.ImportFrom)
                and node.module is not None
                and (
                    node.module == "sec_generative_search.database.migrate"
                    or (
                        node.module == "sec_generative_search.database"
                        and any(alias.name == "migrate" for alias in node.names)
                    )
                )
            )
            or (
                isinstance(node, ast.Import)
                and any(a.name == "sec_generative_search.database.migrate" for a in node.names)
            )
        )
        assert importers == ["cli/migrate.py"]

    def test_the_role_script_takes_the_runners_lock(self) -> None:
        roles = (_SRC.parents[1] / "deploy" / "postgres" / "roles.sql").read_text("utf-8")
        code = re.sub(r"--[^\n]*", "", roles)
        assert re.findall(r"pg_advisory_xact_lock\((-?[0-9]+)\)", code) == [str(MIGRATION_LOCK_KEY)]
        # Its first statement, so it holds nothing a running migrate job could wait on.
        assert "pg_advisory_xact_lock" in code.split(";")[0]
