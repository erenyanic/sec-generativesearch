"""Rate-limit counters in PostgreSQL (D4, D25; WI-2.4).

One row per bucket, subject and minute, in an ``UNLOGGED`` table, so the limits
mean the same after a restart of the API and across several API processes.  A
crash of the database server empties the table; that is accepted (D78).

The window slides: a request is compared with this minute's count plus the part
of the last minute's that still lies within 60 seconds.  A refused request is not
counted, so a caller who keeps trying gets its limit, not a permanent refusal.

Every process uses the database's clock.
"""

from __future__ import annotations

import hashlib
from datetime import datetime
from enum import StrEnum
from typing import Any

import psycopg

from sec_generative_search.database.metadata import MetadataRegistry
from sec_generative_search.database.postgres import database_error

__all__ = ["LOGIN_BUCKET", "RateCounterStore", "Subject", "forget_failed_logins"]

_WINDOW_SECONDS = 60

#: The one bucket that counts failures only (D4).
LOGIN_BUCKET = "login"

#: Transaction-level advisory lock of the clean-up, distinct from the other two
#: (``database/migrate.py``, ``database/users.py``).
_CLEAN_UP_LOCK_KEY: int = int.from_bytes(b"sec_gsrc", "big", signed=True)


class Subject(StrEnum):
    """Whose requests are counted."""

    #: A signed-in account, by its ID.
    ACCOUNT = "account"
    #: The username somebody tried to sign in with, whether it exists or not.
    USERNAME = "username"
    #: The caller's address, on routes used before sign-in.
    ADDRESS = "address"
    #: A machine's access token, by its ID.
    TOKEN = "token"


# One statement decides and counts, so requests at the same moment cannot all see
# the last free place.  ``old`` is NULL when the row is new.
_HIT = """
WITH clock AS (
    SELECT t AS now, date_bin('60 seconds', t, 'epoch') AS start
    FROM (SELECT coalesce(%(now)s::timestamptz, now()) AS t) AS c
), used AS (
    SELECT start, extract(epoch FROM now - start)::float8 AS elapsed,
           coalesce((
               SELECT p.count FROM rate_counters p
               WHERE p.bucket = %(bucket)s AND p.subject = %(subject)s
                 AND p.window_start = start - interval '60 seconds'
           ), 0) AS previous
    FROM clock
)
INSERT INTO rate_counters AS c (bucket, subject, window_start, count)
SELECT %(bucket)s, %(subject)s, start,
       (previous * (1 - elapsed / 60) + 1 <= %(limit)s::int)::int
FROM used
ON CONFLICT (bucket, subject, window_start) DO UPDATE SET count = c.count + (
    SELECT (c.count + previous * (1 - elapsed / 60) + 1 <= %(limit)s::int)::int FROM used
)
RETURNING new.count > coalesce(old.count, 0), new.count,
          (SELECT previous FROM used), (SELECT elapsed FROM used)
"""


def _digest(subject: Subject, value: str | int) -> bytes:
    return hashlib.sha256(f"{subject}:{value}".encode()).digest()


def _seconds_to_wait(current: int, previous: int, elapsed: float, limit: int) -> int:
    """How long a refused caller waits until one more request fits."""
    if current + 1 <= limit:
        # Enough of the previous minute has slid out before this one ends.
        wait = _WINDOW_SECONDS * (1 - (limit - 1 - current) / previous) - elapsed
    else:
        # This minute is full: it has to become the previous one and slide out in part.
        wait = _WINDOW_SECONDS - elapsed + _WINDOW_SECONDS * (1 - (limit - 1) / current)
    return int(wait) + 1


def forget_failed_logins(conn: psycopg.Connection[Any], username: str) -> None:
    """Drop a username's failed sign-ins of the last minutes, in the caller's transaction."""
    conn.execute(
        "DELETE FROM rate_counters WHERE bucket = %s AND subject = %s",
        (LOGIN_BUCKET, _digest(Subject.USERNAME, username)),
    )


class RateCounterStore:
    """Counts requests.  Every method queries PostgreSQL and waits for it."""

    def __init__(self, registry: MetadataRegistry) -> None:
        self._pool = registry.pool

    def hit(
        self,
        bucket: str,
        subject: Subject,
        value: str | int,
        limit: int,
        *,
        now: datetime | None = None,
    ) -> int:
        """Count one request: ``0`` if it fits the limit, else the seconds to wait.

        *limit* is requests per minute, at least 1.  *now* is for tests.
        """
        try:
            with self._pool.connection() as conn:
                row = conn.execute(
                    _HIT,
                    {
                        "bucket": bucket,
                        "subject": _digest(subject, value),
                        "limit": limit,
                        "now": now,
                    },
                ).fetchone()
        except psycopg.Error as exc:
            raise database_error("Failed to count the request", exc) from None
        assert row is not None  # an upsert that never skips always returns its row
        counted, current, previous, elapsed = row
        return 0 if counted else _seconds_to_wait(current, previous, elapsed, limit)

    def give_back(self, bucket: str, subject: Subject, value: str | int) -> None:
        """Take back one :meth:`hit` that turned out not to count (a sign-in that worked)."""
        key = {"bucket": bucket, "subject": _digest(subject, value)}
        try:
            with self._pool.connection() as conn:
                conn.execute(
                    "UPDATE rate_counters SET count = count - 1 "
                    "WHERE bucket = %(bucket)s AND subject = %(subject)s AND count > 0 "
                    "AND window_start = (SELECT max(window_start) FROM rate_counters "
                    "WHERE bucket = %(bucket)s AND subject = %(subject)s AND count > 0)",
                    key,
                )
        except psycopg.Error as exc:
            raise database_error("Failed to correct the request count", exc) from None

    def clean_up(self) -> int:
        """Delete the windows nothing reads any more.  Returns how many.

        Every API process calls this once a minute; an advisory lock lets one of
        them work and the others go on.
        """
        try:
            with self._pool.connection() as conn:
                lock = conn.execute(
                    "SELECT pg_try_advisory_xact_lock(%s)", (_CLEAN_UP_LOCK_KEY,)
                ).fetchone()
                if lock is None or not lock[0]:
                    return 0
                return conn.execute(
                    "DELETE FROM rate_counters WHERE window_start < now() - interval '2 minutes'"
                ).rowcount
        except psycopg.Error as exc:
            raise database_error("Failed to clean up the request counts", exc) from None

    def __repr__(self) -> str:
        return "RateCounterStore()"
