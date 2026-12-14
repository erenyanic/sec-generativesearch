"""PostgreSQL: the connection pool inside each process (D69).

Each process holds its own pool of direct connections.  There is no
transaction-mode pooler in between: LISTEN and per-session settings need a
connection that stays the same one (D32).

Commits are synchronous: accounts, settings, the audit trail and the ledger
survive a power loss.  :func:`ingest_transaction` is the one exception, for a
filing that can be ingested again.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from psycopg import Connection
from psycopg.rows import TupleRow
from psycopg_pool import ConnectionPool, PoolTimeout

from sec_generative_search.config.settings import (
    DatabaseSettings,
    resolve_secret_from_value_or_file,
)
from sec_generative_search.core.exceptions import ConfigurationError, DatabaseError
from sec_generative_search.core.logging import get_logger

__all__ = ["API_POOL_SIZE", "PostgresPool", "ingest_transaction", "open_pool"]

logger = get_logger(__name__)

type PostgresPool = ConnectionPool[Connection[TupleRow]]

# The API process's largest number of connections.  Initial value: the installer
# adds up what every process may open (D74, WI-7.1).
API_POOL_SIZE = 10

_OPEN_TIMEOUT_SECONDS = 10.0


def open_pool(settings: DatabaseSettings, *, application_name: str, max_size: int) -> PostgresPool:
    """Open this process's pool, or refuse to start.

    Refuses when the server cannot be reached or rejects the role, and when
    the role holds more than the app's rights (:func:`_refuse_privileged_role`).
    No message carries the password.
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

    pool: PostgresPool = ConnectionPool(
        kwargs={
            "host": settings.host,
            "port": settings.port,
            "dbname": settings.name,
            "user": settings.role,
            "password": password,
            "application_name": application_name,
        },
        min_size=1,
        max_size=max_size,
        open=False,
        name=application_name,
    )
    try:
        pool.open(wait=True, timeout=_OPEN_TIMEOUT_SECONDS)
        with pool.connection() as conn:
            _refuse_privileged_role(conn)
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
