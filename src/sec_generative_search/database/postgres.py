"""PostgreSQL: the connection pool inside each process (D69).

Each process holds its own pool of direct connections.  There is no
transaction-mode pooler in between: LISTEN and per-session settings need a
connection that stays the same one (D32).

Commits are synchronous: accounts, settings, the audit trail and the ledger
survive a power loss.  :func:`ingest_transaction` is the one exception, for a
filing that can be ingested again.

A slow or missing server fails fast (D74): a request waits at most
:data:`POOL_WAIT_SECONDS` for a connection, every connection carries its time
limits and keepalives, and the pool tests a connection before handing it out.

The app never changes the schema.  The pool opens only on the schema version
this release expects; the ``migrate`` job moves it (D54).
"""

from __future__ import annotations

import atexit
import select
import socket
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from typing import Any

from psycopg import Connection, OperationalError
from psycopg import Error as PsycopgError
from psycopg.errors import InsufficientPrivilege
from psycopg.rows import TupleRow
from psycopg_pool import ConnectionPool, PoolTimeout

from sec_generative_search.config.settings import (
    DatabaseSettings,
    get_settings,
    resolve_secret_from_value_or_file,
)
from sec_generative_search.core.exceptions import (
    ConfigurationError,
    DatabaseError,
    DatabaseUnavailableError,
)
from sec_generative_search.core.logging import get_logger
from sec_generative_search.database.schema import expected_version

__all__ = [
    "API_POOL_SIZE",
    "CLI_POOL_SIZE",
    "MAINTENANCE_LIMITS",
    "POOL_WAIT_SECONDS",
    "REQUEST_LIMITS",
    "PostgresPool",
    "TimeLimits",
    "check_schema_version",
    "close_process_pool",
    "connection_kwargs",
    "database_error",
    "ingest_transaction",
    "open_pool",
    "process_pool",
    "session_options",
]

logger = get_logger(__name__)

type PostgresPool = ConnectionPool[Connection[TupleRow]]

# The API process's largest number of connections.  Initial value: the installer
# adds up what every process may open (D74, WI-7.1).
API_POOL_SIZE = 10
# A ``sec-rag`` command's: it runs one thing at a time.
CLI_POOL_SIZE = 2

# The longest a caller waits for a connection; then DatabaseUnavailableError (D74).
POOL_WAIT_SECONDS = 2.0

_OPEN_TIMEOUT_SECONDS = 10.0
# How long one attempt to connect may take, and how long the pool repeats it with
# growing pauses.  After that the next caller starts afresh, so the pauses never
# outgrow about a second (psycopg's 300 s left the pool down for minutes after the
# server was back, 10 s for up to three seconds).
_CONNECT_TIMEOUT_SECONDS = 5
_LOOKUP_SECONDS = 2.0
_RECONNECT_SECONDS = 2.0
# How long the test of a pooled connection may take: a frozen server or a cut
# network answers nothing at all.
_CHECK_SECONDS = 1.0

# A dead peer is noticed after 60 s of silence and three probes 10 s apart.  The
# last line gives up after 10 s on data that is sent and never acknowledged, which
# keepalives do not cover: the request would hold its thread meanwhile.
_CLIENT_KEEPALIVES = {
    "keepalives": 1,
    "keepalives_idle": 60,
    "keepalives_interval": 10,
    "keepalives_count": 3,
    "tcp_user_timeout": 10_000,
}
_SERVER_KEEPALIVES = {
    "tcp_keepalives_idle": "60s",
    "tcp_keepalives_interval": "10s",
    "tcp_keepalives_count": "3",
}


@dataclass(frozen=True)
class TimeLimits:
    """The server's time limits for one kind of connection, in seconds; 0 is none."""

    statement: int
    lock: int


# Initial values (D74); E1 and E5 confirm them.  Step 4 adds the worker's.
REQUEST_LIMITS = TimeLimits(statement=5, lock=2)
MAINTENANCE_LIMITS = TimeLimits(statement=0, lock=10)


def session_options(limits: TimeLimits) -> str:
    """libpq's ``options``: the limits and the server's keepalives, set as it connects.

    A transaction left open for 60 s is ended on every connection, so a dead
    process cannot hold locks.
    """
    values = {
        "statement_timeout": f"{limits.statement}s",
        "lock_timeout": f"{limits.lock}s",
        "idle_in_transaction_session_timeout": "60s",
        **_SERVER_KEEPALIVES,
    }
    return " ".join(f"-c {name}={value}" for name, value in values.items())


# The server is shutting down, crashed, starting, or out of connections.  Class 08
# is a connection failure; an OperationalError without a SQLSTATE never got an
# answer from the server (a lost connection, the pool's own timeout).
_UNAVAILABLE_SQLSTATES = frozenset({"57P01", "57P02", "57P03", "53300"})


def _is_unavailable(exc: PsycopgError) -> bool:
    if exc.sqlstate is None:
        return isinstance(exc, OperationalError)
    return exc.sqlstate in _UNAVAILABLE_SQLSTATES or exc.sqlstate.startswith("08")


def database_error(message: str, exc: PsycopgError) -> DatabaseError:
    """A :class:`DatabaseError` for a failed query that names its SQLSTATE and class only.

    PostgreSQL's error text quotes row values (``Key (username)=(…) already
    exists``), so it never goes into a message or a log (rule C); the server's
    log has it.  A server that cannot be reached gives the subclass
    :class:`DatabaseUnavailableError` (D74).
    """
    kind = DatabaseUnavailableError if _is_unavailable(exc) else DatabaseError
    return kind(message, details=f"SQLSTATE {exc.sqlstate or 'none'} ({type(exc).__name__}).")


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
        **_CLIENT_KEEPALIVES,
    }


def _await_lookup(host: str) -> None:
    """Refuse an attempt to connect when *host* does not resolve within two seconds.

    libpq's ``connect_timeout`` does not cover the lookup.  The name of a stopped
    container can take 40 s to fail, and the pool makes one attempt at a time, so
    it would still be waiting for that answer long after the server is back.  The
    lookup left behind ends by itself.
    """
    if host.startswith("/"):
        return  # a local socket

    done = threading.Event()

    def look_up() -> None:
        # Whether the name exists is the connection's own answer to give.
        with suppress(OSError):
            socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
        done.set()

    threading.Thread(target=look_up, name="postgres-lookup", daemon=True).start()
    if not done.wait(_LOOKUP_SECONDS):
        raise OperationalError("the database's host name did not resolve in time")


def _check_connection(conn: Connection[TupleRow]) -> None:
    """Refuse a connection that does not answer an empty query within a second.

    psycopg's own check waits for the answer without a limit, so a frozen server
    would hold the request for as long as it stays frozen.
    """
    pgconn = conn.pgconn
    deadline = time.monotonic() + _CHECK_SECONDS
    try:
        pgconn.send_query(b"")
        poller = select.poll()
        while True:
            unsent = pgconn.flush()
            if not unsent and not pgconn.is_busy():
                if pgconn.get_result() is None:
                    return
                continue
            poller.register(pgconn.socket, select.POLLIN | (select.POLLOUT if unsent else 0))
            left = deadline - time.monotonic()
            if left <= 0 or not poller.poll(left * 1000):
                raise OperationalError("the server did not answer the connection check")
            pgconn.consume_input()
    except PsycopgError:
        conn.close()
        raise


def open_pool(
    settings: DatabaseSettings,
    *,
    application_name: str,
    max_size: int,
    limits: TimeLimits = REQUEST_LIMITS,
) -> PostgresPool:
    """Open this process's pool, or refuse to start.

    Refuses when the server cannot be reached or rejects the role, when the
    role holds more than the app's rights (:func:`_refuse_privileged_role`),
    and when the schema is not at the version this release expects
    (:func:`check_schema_version`).  No message carries the password.

    *limits* are the time limits of every connection in the pool.
    """

    def check(conn: Connection[TupleRow]) -> None:
        try:
            _check_connection(conn)
        except PsycopgError:
            # The others are as old: after a restart all of them are dead, and
            # testing them one by one would use up the caller's wait.
            pool.drain()
            raise

    parameters = {
        **connection_kwargs(settings, application_name=application_name),
        "connect_timeout": _CONNECT_TIMEOUT_SECONDS,
        "options": session_options(limits),
    }

    def for_this_attempt() -> dict[str, Any]:
        _await_lookup(parameters["host"])
        return parameters

    pool: PostgresPool = ConnectionPool(
        kwargs=for_this_attempt,
        min_size=1,
        max_size=max_size,
        open=False,
        name=application_name,
        timeout=POOL_WAIT_SECONDS,
        reconnect_timeout=_RECONNECT_SECONDS,
        check=check,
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
    limits: TimeLimits = MAINTENANCE_LIMITS,
) -> PostgresPool:
    """This process's one pool, opened on first use and kept until the process ends.

    The API opens it in its lifespan (``sec-gs-api``, with the request limits); a
    ``sec-rag`` command opens it with its first store (the maintenance limits).
    Later calls return the same pool, whatever they pass.  Refuses as
    :func:`open_pool` does; there is no SQLite fallback.
    """
    global _process_pool
    with _process_pool_lock:
        if _process_pool is None:
            if settings is None:
                settings = get_settings().database
            _process_pool = open_pool(
                settings, application_name=application_name, max_size=max_size, limits=limits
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
