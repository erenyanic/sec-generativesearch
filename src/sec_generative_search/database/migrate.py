"""The migration runner: the one path that changes the schema (D54).

Run only by the ``migrate`` job (``sec-rag migrate``), as the database's owner
role, never by the app.  One run:

1. refuses a role that is a superuser or does not own the database, so every
   object belongs to the owner role (D69);
2. takes a PostgreSQL advisory lock for the whole run, so a second runner
   waits for the first to finish;
3. creates its own table, ``schema_migrations``, if it is missing, and takes
   back every right on it but reading from every role except the owner, as
   ``roles.sql`` restates the database's rights on every run;
4. refuses, before it changes anything, an applied file that changed or is
   gone, and a database newer than this release;
5. runs each pending file in one transaction together with its record
   (version, name, SHA-256), or, for a file marked "no transaction", on its
   own and records it after it succeeds.  Before such a file the runner drops
   the invalid indexes a failed ``CREATE INDEX CONCURRENTLY`` left behind, and
   it never records one that leaves any.  A file that ends or starts a
   transaction itself is refused before it runs (a text scan), and again
   after it, when the server's transaction ID changed; a failure then says
   whether part of the file may be committed.

It opens one direct connection instead of the pool: the pool refuses the
owner role by design.  Messages never carry the password, a statement or the
server's error text (which can quote row values); the server's log has those.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib.resources.abc import Traversable

import psycopg
from psycopg import Connection, sql
from psycopg.pq import TransactionStatus
from psycopg.rows import TupleRow

from sec_generative_search.config.settings import DatabaseSettings
from sec_generative_search.core.exceptions import ConfigurationError, DatabaseError
from sec_generative_search.core.logging import get_logger
from sec_generative_search.database.postgres import (
    MAINTENANCE_LIMITS,
    TimeLimits,
    connection_kwargs,
    session_options,
)
from sec_generative_search.database.schema import (
    NO_TRANSACTION_MARK,
    Migration,
    find_transaction_control,
    load_migrations,
)

__all__ = ["MIGRATION_LOCK_KEY", "MigrationRun", "run_migrations"]

logger = get_logger(__name__)

# Any fixed number, the same in every release: b"sec_gsmg" as a signed 64-bit integer.
# deploy/postgres/roles.sql takes the same key for its transaction, so it waits for a run.
MIGRATION_LOCK_KEY = int.from_bytes(b"sec_gsmg", "big", signed=True)

_CONNECT_TIMEOUT_SECONDS = 10

_RUNNER_TABLE = b"""
CREATE TABLE IF NOT EXISTS public.schema_migrations (
    version integer PRIMARY KEY CHECK (version > 0),
    name text NOT NULL,
    checksum text NOT NULL CHECK (checksum ~ '^[0-9a-f]{64}$'),
    applied_at timestamptz NOT NULL DEFAULT now()
)
"""


_WAITING_LIMITS = TimeLimits(statement=MAINTENANCE_LIMITS.statement, lock=0)


@dataclass(frozen=True)
class MigrationRun:
    """What one run did: the files it applied, in order, and the version after it."""

    applied: tuple[str, ...]
    version: int


def run_migrations(
    settings: DatabaseSettings, *, directory: Traversable | None = None
) -> MigrationRun:
    """Bring the schema to this release's version, or refuse without changing it.

    *directory* is the folder of migration files; the default is the one
    shipped in the package.
    """
    migrations = load_migrations(directory)
    try:
        conn = psycopg.connect(
            **connection_kwargs(settings, application_name="sec-gs-migrate"),
            autocommit=True,
            connect_timeout=_CONNECT_TIMEOUT_SECONDS,
            # Every object goes into public, whatever schemas the role can see.  No lock
            # limit yet: a second run waits for the first one's advisory lock (D54).
            options=f"-c search_path=public {session_options(_WAITING_LIMITS)}",
        )
    except psycopg.OperationalError:
        raise DatabaseError(
            "Could not connect to PostgreSQL.",
            details="Check DB_HOST, DB_PORT, DB_NAME, DB_ROLE and DB_PASSWORD_FILE.",
        ) from None
    with conn:
        _refuse_wrong_role(conn)
        _lock(conn)
        # From here a migration never queues behind a long transaction for ever (D74).
        conn.execute(f"SET lock_timeout = '{MAINTENANCE_LIMITS.lock}s'")
        conn.execute(_RUNNER_TABLE)
        _take_back_write_rights(conn)
        applied = conn.execute(
            "SELECT version, name, checksum FROM public.schema_migrations ORDER BY version"
        ).fetchall()
        _refuse_changed(applied, migrations)
        done: list[str] = []
        for migration in migrations[len(applied) :]:
            _apply(conn, migration)
            done.append(migration.name)
    version = migrations[-1].version if migrations else 0
    logger.info("Schema at version %d; %d migration(s) applied", version, len(done))
    return MigrationRun(applied=tuple(done), version=version)


def _refuse_wrong_role(conn: Connection[TupleRow]) -> None:
    """Only the database's owner migrates, and never as a superuser (D69)."""
    row = conn.execute(
        """
        SELECT r.rolsuper, d.datdba = r.oid
        FROM pg_roles r JOIN pg_database d ON d.datname = current_database()
        WHERE r.rolname = current_user
        """
    ).fetchone()
    if row is None or row[0] is not False or row[1] is not True:
        raise ConfigurationError(
            "The migrate job must run as the database's owner role, never as a superuser.",
            details=(
                "Set DB_ROLE to the owner role that deploy/postgres/roles.sql creates "
                "(sec_gs_owner) and DB_PASSWORD_FILE to its password file."
            ),
        )


def _lock(conn: Connection[TupleRow]) -> None:
    """Hold the advisory lock until the connection closes; wait while another run has it."""
    row = conn.execute("SELECT pg_try_advisory_lock(%s)", (MIGRATION_LOCK_KEY,)).fetchone()
    if row is not None and row[0] is True:
        return
    logger.info("Another migrate run holds the lock; waiting for it to finish")
    conn.execute("SELECT pg_advisory_lock(%s)", (MIGRATION_LOCK_KEY,))


def _take_back_write_rights(conn: Connection[TupleRow]) -> None:
    """Only the owner writes the record: revoke every other right but ``SELECT``.

    Rights granted by hand (to ``PUBLIC`` or any role) are taken back on every
    run, whoever holds them; reading stays as ``0001`` grants it.
    """
    held = conn.execute(
        """
        SELECT a.grantee = 0, coalesce(r.rolname, ''), a.privilege_type
        FROM pg_class c
        CROSS JOIN LATERAL aclexplode(c.relacl) a
        LEFT JOIN pg_roles r ON r.oid = a.grantee
        WHERE c.oid = 'public.schema_migrations'::regclass
          AND a.grantee <> c.relowner AND a.privilege_type <> 'SELECT'
        """
    ).fetchall()
    for public, role, right in held:
        who = sql.SQL("PUBLIC") if public else sql.Identifier(role)
        conn.execute(
            sql.SQL("REVOKE {} ON public.schema_migrations FROM {}").format(sql.SQL(right), who)
        )
        logger.info("Took back a right on schema_migrations that only the owner holds")


def _refuse_changed(applied: list[tuple[int, str, str]], migrations: tuple[Migration, ...]) -> None:
    """Refuse before any change: applied files are fixed, and the database is not ahead."""
    newest = migrations[-1].version if migrations else 0
    for position, (version, name, checksum) in enumerate(applied, start=1):
        if version > newest:
            raise DatabaseError(
                f"The database schema is at version {applied[-1][0]}; "
                f"this release has migrations up to version {newest}.",
                details=(
                    "The database is newer than this release. Run the release that migrated "
                    "it, or restore the backup taken before the upgrade."
                ),
            )
        if version != position:
            raise DatabaseError(
                "The record of applied migrations has a gap.",
                details=f"Version {position} is missing from schema_migrations.",
            )
        migration = migrations[version - 1]
        if (name, checksum) != (migration.name, migration.checksum):
            raise DatabaseError(
                "An applied migration file has changed.",
                details=(
                    f"Version {version} was applied as {name}; {migration.name} is not that "
                    "file any more. Applied files are never edited: restore it and add a new "
                    "numbered file instead."
                ),
            )


def _apply(conn: Connection[TupleRow], migration: Migration) -> None:
    logger.info("Applying migration %s", migration.name)
    if not migration.transactional:
        try:
            _drop_invalid_indexes(conn)
            conn.execute(migration.body)
            if _invalid_indexes(conn):
                raise DatabaseError(
                    "A migration file left an invalid index and was not recorded.",
                    details=f"{migration.name}: run the migrate job again to rebuild it.",
                )
            _record(conn, migration)
        except psycopg.Error as exc:
            raise _failed(migration, exc, partly_committed=False) from None
        return
    control = find_transaction_control(migration.body.decode("utf-8"))
    if control is not None:
        raise DatabaseError(
            "A migration file controls its own transaction; nothing of it was run.",
            details=(
                f"{migration.name}, line {control.line}: remove its {control.statement}, "
                f"or mark the file '{NO_TRANSACTION_MARK}'."
            ),
        )
    started: str | None = None
    try:
        with conn.transaction():
            started = _transaction_id(conn, "pg_current_xact_id")
            conn.execute(migration.body)
            if (
                conn.info.transaction_status != TransactionStatus.INTRANS
                or _transaction_id(conn, "pg_current_xact_id_if_assigned") != started
            ):
                raise _ended_its_own(migration)
            _record(conn, migration)
    except DatabaseError as exc:
        if started is not None and _committed(conn, started):
            raise _ended_its_own(migration, partly_committed=True) from None
        raise exc from None
    except psycopg.Error as exc:
        partly = started is not None and _committed(conn, started)
        raise _failed(migration, exc, partly_committed=partly) from None


def _invalid_indexes(conn: Connection[TupleRow]) -> list[str]:
    """The indexes in ``public`` whose build did not finish.

    A partitioned table's own index (``relkind`` ``I``) is left out: it is invalid
    by design until every partition has its part.
    """
    rows = conn.execute(
        """
        SELECT c.relname
        FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid
        WHERE c.relnamespace = 'public'::regnamespace AND c.relkind = 'i' AND NOT i.indisvalid
        ORDER BY c.relname
        """
    ).fetchall()
    return [str(row[0]) for row in rows]


def _drop_invalid_indexes(conn: Connection[TupleRow]) -> None:
    """Remove what a failed ``CREATE INDEX CONCURRENTLY`` left, so the file can run again.

    PostgreSQL never reads such an index, but ``IF NOT EXISTS`` finds its name and
    skips the build.  The file itself cannot drop it (it holds one statement), and
    an earlier file is already recorded.  A build still running in another session
    holds a lock on the table: the drop then ends at the lock limit and the file is
    not run.
    """
    for name in _invalid_indexes(conn):
        conn.execute(sql.SQL("DROP INDEX public.{}").format(sql.Identifier(name)))
        logger.info("Dropped the invalid index %s, left by a build that failed", name)


def _transaction_id(conn: Connection[TupleRow], function: str) -> str | None:
    """The server's ID of the current transaction (``pg_current_xact_id`` or ``…_if_assigned``)."""
    row = conn.execute(sql.SQL("SELECT {}()::text").format(sql.Identifier(function))).fetchone()
    return None if row is None or row[0] is None else str(row[0])


def _committed(conn: Connection[TupleRow], transaction: str) -> bool:
    """Whether the file's first transaction committed, after its own rollback.

    A ``COMMIT`` (``… AND CHAIN``) inside the file commits its first part; the
    runner's rollback then undoes only the rest.
    """
    try:
        row = conn.execute("SELECT pg_xact_status(%s::xid8)", (transaction,)).fetchone()
    except psycopg.Error:
        return True  # unknown: say that part of it may be committed
    return row is None or row[0] != "aborted"


def _ended_its_own(migration: Migration, *, partly_committed: bool = False) -> DatabaseError:
    return DatabaseError(
        "A migration file ended its own transaction"
        + ("; part of it may be committed." if partly_committed else "."),
        details=(
            f"{migration.name}: remove its COMMIT or ROLLBACK, or mark it "
            f"'{NO_TRANSACTION_MARK}'. The record was not written."
        ),
    )


def _failed(migration: Migration, exc: psycopg.Error, *, partly_committed: bool) -> DatabaseError:
    return DatabaseError(
        "A migration failed and was not recorded"
        + ("; part of it may be committed." if partly_committed else "."),
        details=(
            f"{migration.name}: SQLSTATE {exc.sqlstate or 'none'} ({type(exc).__name__}). "
            "The PostgreSQL server's log has the error."
        ),
    )


def _record(conn: Connection[TupleRow], migration: Migration) -> None:
    conn.execute(
        "INSERT INTO public.schema_migrations (version, name, checksum) VALUES (%s, %s, %s)",
        (migration.version, migration.name, migration.checksum),
    )
