"""PostgreSQL: the connection pool inside each process (D69).

Each process holds its own pool of direct connections.  There is no
transaction-mode pooler in between: LISTEN and per-session settings need a
connection that stays the same one (D32).

Commits are synchronous: accounts, settings, the audit trail and the ledger
survive a power loss.  :func:`ingest_transaction` is the one exception, for a
filing that can be ingested again.

The app never changes the schema.  The pool opens only on the schema version
this release expects; the ``migrate`` job moves it (D54).
"""

from __future__ import annotations

import atexit
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from psycopg import Connection
from psycopg import Error as PsycopgError
from psycopg.errors import InsufficientPrivilege
from psycopg.rows import TupleRow
from psycopg_pool import ConnectionPool, PoolTimeout

from sec_generative_search.config.settings import (
    DatabaseSettings,
    get_settings,
    resolve_secret_from_value_or_file,
)
from sec_generative_search.core.exceptions import ConfigurationError, DatabaseError
from sec_generative_search.core.logging import get_logger
from sec_generative_search.database.schema import expected_version

__all__ = [
    "API_POOL_SIZE",
    "CLI_POOL_SIZE",
    "PostgresPool",
    "check_schema_version",
    "close_process_pool",
    "connection_kwargs",
    "database_error",
    "ingest_transaction",
    "open_pool",
    "process_pool",
]

logger = get_logger(__name__)

type PostgresPool = ConnectionPool[Connection[TupleRow]]

# The API process's largest number of connections.  Initial value: the installer
# adds up what every process may open (D74, WI-7.1).
API_POOL_SIZE = 10
# A ``sec-rag`` command's: it runs one thing at a time.
CLI_POOL_SIZE = 2

_OPEN_TIMEOUT_SECONDS = 10.0


def database_error(message: str, exc: PsycopgError) -> DatabaseError:
    """A :class:`DatabaseError` for a failed query that names its SQLSTATE and class only.

    PostgreSQL's error text quotes row values (``Key (username)=(…) already
    exists``), so it never goes into a message or a log (rule C); the server's
    log has it.
    """
    return DatabaseError(
        message, details=f"SQLSTATE {exc.sqlstate or 'none'} ({type(exc).__name__})."
    )


def connection_kwargs(settings: DatabaseSettings, *, application_name: str) -> dict[str, Any]:
    """libpq's connection parameters from the ``DB_*`` settings, or refuse.

    The password is read from ``DB_PASSWORD_FILE``; no message carries it.
    """
    if not settings.host:
        raise ConfigurationError("PostgreSQL is not configured: set DB_HOST.")
    try:
        password = resolve_secret_from_value_or_file(
            None,
            settings.password_file,
            value_env_name="DB_PASSWORD",
            file_env_name="DB_PASSWORD_FILE",
        )
    except (ValueError, OSError) as exc:
        raise ConfigurationError(
            "The PostgreSQL password could not be read.",
            details=str(exc) if isinstance(exc, ValueError) else "DB_PASSWORD_FILE is unreadable.",
        ) from None
    if password is None:
        raise ConfigurationError("PostgreSQL has no password: set DB_PASSWORD_FILE.")
    return {
        "host": settings.host,
        "port": settings.port,
        "dbname": settings.name,
        "user": settings.role,
        "password": password,
        "application_name": application_name,
    }


def open_pool(settings: DatabaseSettings, *, application_name: str, max_size: int) -> PostgresPool:
    """Open this process's pool, or refuse to start.

    Refuses when the server cannot be reached or rejects the role, when the
    role holds more than the app's rights (:func:`_refuse_privileged_role`),
    and when the schema is not at the version this release expects
    (:func:`check_schema_version`).  No message carries the password.
    """
    pool: PostgresPool = ConnectionPool(
        kwargs=connection_kwargs(settings, application_name=application_name),
        min_size=1,
        max_size=max_size,
        open=False,
        name=application_name,
    )
    try:
        pool.open(wait=True, timeout=_OPEN_TIMEOUT_SECONDS)
        with pool.connection() as conn:
            _refuse_privileged_role(conn)
            check_schema_version(conn)
    except PoolTimeout:
        pool.close()
        raise DatabaseError(
            "Could not connect to PostgreSQL.",
            details="Check DB_HOST, DB_PORT, DB_NAME, DB_ROLE and DB_PASSWORD_FILE.",
        ) from None
    except BaseException:
        pool.close()
        raise
    logger.info("PostgreSQL pool open: %s, up to %d connections", application_name, max_size)
    return pool


def _refuse_privileged_role(conn: Connection[TupleRow]) -> None:
    """No superuser at run time, and only rights on rows (D69).

    Refuses an administrative attribute, a membership in any role (the
    owner's, or a built-in one such as ``pg_execute_server_program``) and the
    right to create anything in the database or in one of its schemas, which
    the owner always has.
    """
    row = conn.execute(
        """
        SELECT r.rolsuper OR r.rolcreaterole OR r.rolcreatedb
               OR r.rolreplication OR r.rolbypassrls
               OR EXISTS (SELECT FROM pg_auth_members m WHERE m.member = r.oid)
               OR has_database_privilege(r.oid, current_database(), 'CREATE')
               OR EXISTS (
                   SELECT FROM pg_namespace n WHERE has_schema_privilege(r.oid, n.oid, 'CREATE')
               )
        FROM pg_roles r
        WHERE r.rolname = current_user
        """
    ).fetchone()
    if row is None or row[0] is not False:
        raise ConfigurationError(
            "DB_ROLE holds more than the app role's rights.",
            details=(
                "Connect as the app role that deploy/postgres/roles.sql creates: no "
                "administrative attribute, no membership in another role, no right to "
                "create objects, never a superuser or the database's owner."
            ),
        )


def check_schema_version(conn: Connection[TupleRow], expected: int | None = None) -> None:
    """Refuse to run unless the schema is at the version this release expects (D54).

    *expected* defaults to the highest migration file shipped with this
    release.  The app only reads the ``migrate`` job's table; a database behind
    or ahead of the release is refused, and the message names both versions.
    """
    want = expected_version() if expected is None else expected
    table = conn.execute("SELECT to_regclass('public.schema_migrations')").fetchone()
    found: int | None = None
    if table is not None and table[0] is not None:
        try:
            row = conn.execute("SELECT max(version) FROM public.schema_migrations").fetchone()
        except InsufficientPrivilege:
            raise DatabaseError(
                "The schema version could not be read.",
                details="The app role may not read schema_migrations: run the migrate job.",
            ) from None
        found = None if row is None else row[0]
    if found == want:
        return
    if found is None or found < want:
        raise DatabaseError(
            f"The database schema is at version {found or 'none'}; "
            f"this release expects version {want}.",
            details="Run the migrate job (sec-rag migrate, as the owner role) first.",
        )
    raise DatabaseError(
        f"The database schema is at version {found}; this release expects version {want}.",
        details=(
            "The database is newer than this release. Run the release that migrated it, "
            "or restore the backup taken before the upgrade."
        ),
    )


_process_pool: PostgresPool | None = None
_process_pool_lock = threading.Lock()


def process_pool(
    settings: DatabaseSettings | None = None,
    *,
    application_name: str = "sec-gs-cli",
    max_size: int = CLI_POOL_SIZE,
) -> PostgresPool:
    """This process's one pool, opened on first use and kept until the process ends.

    The API opens it in its lifespan (``sec-gs-api``); a ``sec-rag`` command
    opens it with its first store.  Later calls return the same pool, whatever
    they pass.  Refuses as :func:`open_pool` does; there is no SQLite fallback.
    """
    global _process_pool
    with _process_pool_lock:
        if _process_pool is None:
            if settings is None:
                settings = get_settings().database
            _process_pool = open_pool(
                settings, application_name=application_name, max_size=max_size
            )
        return _process_pool


def close_process_pool() -> None:
    """Close this process's pool, if it is open (the API's shutdown; process exit)."""
    global _process_pool
    with _process_pool_lock:
        pool, _process_pool = _process_pool, None
    if pool is not None:
        pool.close()


atexit.register(close_process_pool)


@contextmanager
def ingest_transaction(pool: PostgresPool) -> Iterator[Connection[TupleRow]]:
    """One transaction for a filing's writes, committed asynchronously.

    The only place that relaxes ``synchronous_commit``.  ``SET LOCAL`` ends
    with the transaction, so the next user of the connection commits
    synchronously again.  A server crash can lose the last fraction of a
    second of finished filings, never part of one.
    """
    with pool.connection() as conn, conn.transaction():
        conn.execute("SET LOCAL synchronous_commit = off")
        yield conn
