"""Server-side sessions, one row per signed-in browser (D2; WI-2.2).

The browser holds a random ID in one cookie; the ``sessions`` table holds only
its SHA-256, so reading the table does not let anyone sign in.  A plain hash is
enough: the ID has 256 random bits, so there is nothing to guess.

A session has no time limit by default (D130).  ``API_SESSION_IDLE_SECONDS`` and
``API_SESSION_ABSOLUTE_SECONDS`` set one.  Each use renews the limits from the
current settings, at most once a minute, so a changed limit reaches a session
the next time it is used.

An outage raises :class:`DatabaseUnavailableError`: never "no such session",
which would sign somebody out (D74).

``UserStore`` ends an account's sessions itself when it changes the password, or
disables or deletes the account, in the same transaction (:func:`end_sessions_of`).
A disabled account gets no new one (D65).

Each session also holds the random piece that opens the browser's locked copy of
the person's data key (D8).  It is made with the session and goes with its row, so
whatever ends a session makes that copy useless.  It opens nothing by itself: the
copy never leaves the browser.
"""

from __future__ import annotations

import secrets
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

import psycopg

from sec_generative_search.config.settings import ApiSettings, get_settings
from sec_generative_search.core.exceptions import AccountDisabledError
from sec_generative_search.core.logging import audit_log
from sec_generative_search.core.security import session_key, session_reference
from sec_generative_search.core.user_auth import AccountRole
from sec_generative_search.core.vault_formats import UNLOCK_PIECE_BYTES
from sec_generative_search.database.metadata import MetadataRegistry
from sec_generative_search.database.postgres import database_error

__all__ = ["SESSION_ID_BYTES", "Session", "SessionStore", "VaultUnlock", "end_sessions_of"]

#: Random bytes in a session ID: 256 bits.  This is the floor; never weaken it.
SESSION_ID_BYTES: int = 32

#: A longer cookie was not made here; it is not worth a query.
_MAX_ID_LENGTH: int = 256

#: ``last_seen_at`` is written at most this often, not on every request.
_RENEW_EVERY = timedelta(minutes=1)


@dataclass(frozen=True)
class Session:
    """A live session.  Never the ID itself: only the browser has it."""

    #: The hash that names the session inside the server.
    key: str
    user_id: int
    username: str
    #: The account's role as PostgreSQL had it when this request asked (rule A).
    role: AccountRole

    @property
    def is_admin(self) -> bool:
        return self.role is AccountRole.ADMIN

    @property
    def reference(self) -> str:
        """What a log line may carry about this session."""
        return session_reference(self.key)


@dataclass(frozen=True)
class VaultUnlock:
    """What a signed-in browser needs to open its copy of the data key again."""

    piece: bytes = field(repr=False)
    #: When the session ends whatever happens, or ``None`` for never (D130).
    ends_at: datetime | None


def end_sessions_of(conn: psycopg.Connection[Any], user_id: int) -> int:
    """Delete every session of an account, in the caller's transaction."""
    return conn.execute("DELETE FROM sessions WHERE user_id = %s", (user_id,)).rowcount


def _usable(raw: str | None) -> bool:
    return bool(raw) and len(raw or "") <= _MAX_ID_LENGTH


class SessionStore:
    """The one authority on who is signed in."""

    def __init__(
        self, registry: MetadataRegistry, *, api_settings: ApiSettings | None = None
    ) -> None:
        self._pool = registry.pool
        self._api_settings = api_settings or get_settings().api

    def _limits(self, created: datetime, now: datetime) -> tuple[datetime | None, datetime | None]:
        """When this session ends by idleness and by age, or ``None`` for never."""
        idle = self._api_settings.session_idle_seconds
        absolute = self._api_settings.session_absolute_seconds
        return (
            now + timedelta(seconds=idle) if idle else None,
            created + timedelta(seconds=absolute) if absolute else None,
        )

    def create(
        self, user_id: int, *, replaces: str | None = None, now: datetime | None = None
    ) -> str:
        """Open a session for an account and return its new ID, for the cookie only.

        *replaces* is the ID the browser sent, if any: that session ends, so an
        ID from before the sign-in is never worth anything after it.

        Raises :class:`AccountDisabledError` for a disabled account. The row lock
        makes this and an admin's Disable wait for each other, so a sign-in at the
        same moment either is refused here or has its session deleted there.
        """
        current = now or datetime.now(UTC)
        raw = secrets.token_urlsafe(SESSION_ID_BYTES)
        idle, absolute = self._limits(current, current)
        try:
            with self._pool.connection() as conn:
                account = conn.execute(
                    "SELECT disabled_at IS NOT NULL FROM users WHERE id = %s FOR SHARE",
                    (user_id,),
                ).fetchone()
                if account is not None and account[0]:
                    raise AccountDisabledError("The account is disabled.")
                self._delete_expired(conn, current)
                if replaces is not None and _usable(replaces):
                    conn.execute(
                        "DELETE FROM sessions WHERE id_hash = %s",
                        (bytes.fromhex(session_key(replaces)),),
                    )
                conn.execute(
                    "INSERT INTO sessions (id_hash, user_id, created_at, last_seen_at, "
                    "idle_expires_at, absolute_expires_at, vault_unlock) "
                    "VALUES (%s, %s, %s, %s, %s, %s, %s)",
                    (
                        bytes.fromhex(session_key(raw)),
                        user_id,
                        current,
                        current,
                        idle,
                        absolute,
                        secrets.token_bytes(UNLOCK_PIECE_BYTES),
                    ),
                )
        except psycopg.Error as exc:
            raise database_error("Failed to create the session", exc) from None
        audit_log(
            "session_create",
            detail=f"user_id={user_id} session={session_reference(session_key(raw))}",
        )
        return raw

    def resolve(self, raw: str | None, *, now: datetime | None = None) -> Session | None:
        """The live session behind a cookie's value, or ``None``.  Renews its limits."""
        if raw is None or not _usable(raw):
            return None
        current = now or datetime.now(UTC)
        key = session_key(raw)
        try:
            with self._pool.connection() as conn:
                row = conn.execute(
                    "SELECT s.user_id, u.username, s.created_at, s.last_seen_at, u.role "
                    "FROM sessions s JOIN users u ON u.id = s.user_id WHERE s.id_hash = %s "
                    "AND u.disabled_at IS NULL "
                    "AND (s.idle_expires_at IS NULL OR s.idle_expires_at > %s) "
                    "AND (s.absolute_expires_at IS NULL OR s.absolute_expires_at > %s)",
                    (bytes.fromhex(key), current, current),
                ).fetchone()
                if row is None:
                    return None
                if current - row[3] >= self._renew_every():
                    idle, absolute = self._limits(row[2], current)
                    conn.execute(
                        "UPDATE sessions SET last_seen_at = %s, idle_expires_at = %s, "
                        "absolute_expires_at = %s WHERE id_hash = %s",
                        (current, idle, absolute, bytes.fromhex(key)),
                    )
        except psycopg.Error as exc:
            raise database_error("Failed to read the session", exc) from None
        return Session(key=key, user_id=int(row[0]), username=str(row[1]), role=AccountRole(row[4]))

    def vault_unlock(self, key: str, *, now: datetime | None = None) -> VaultUnlock | None:
        """The unlocking piece of the live session named *key*, or ``None`` if it has ended."""
        current = now or datetime.now(UTC)
        try:
            with self._pool.connection() as conn:
                row = conn.execute(
                    "SELECT vault_unlock, absolute_expires_at FROM sessions WHERE id_hash = %s "
                    "AND (idle_expires_at IS NULL OR idle_expires_at > %s) "
                    "AND (absolute_expires_at IS NULL OR absolute_expires_at > %s)",
                    (bytes.fromhex(key), current, current),
                ).fetchone()
        except psycopg.Error as exc:
            raise database_error("Failed to read the session", exc) from None
        return None if row is None else VaultUnlock(piece=bytes(row[0]), ends_at=row[1])

    def delete_expired(self, *, now: datetime | None = None) -> int:
        """Delete the sessions past a limit, unlocking pieces included.  Returns how many.

        They are refused from the moment they expire; the API calls this once a
        minute so that the piece does not outlive its session for long.
        """
        try:
            with self._pool.connection() as conn:
                return self._delete_expired(conn, now or datetime.now(UTC))
        except psycopg.Error as exc:
            raise database_error("Failed to delete the expired sessions", exc) from None

    @staticmethod
    def _delete_expired(conn: psycopg.Connection[Any], current: datetime) -> int:
        return conn.execute(
            "DELETE FROM sessions WHERE idle_expires_at <= %s OR absolute_expires_at <= %s",
            (current, current),
        ).rowcount

    def _renew_every(self) -> timedelta:
        """A minute, or less when the idle limit is so short that a minute matters."""
        idle = self._api_settings.session_idle_seconds
        return min(_RENEW_EVERY, timedelta(seconds=idle / 2)) if idle else _RENEW_EVERY

    def end(self, raw: str | None) -> bool:
        """End one session (sign-out).  ``True`` if it existed."""
        if raw is None or not _usable(raw):
            return False
        key = session_key(raw)
        try:
            with self._pool.connection() as conn:
                ended = (
                    conn.execute(
                        "DELETE FROM sessions WHERE id_hash = %s", (bytes.fromhex(key),)
                    ).rowcount
                    > 0
                )
        except psycopg.Error as exc:
            raise database_error("Failed to end the session", exc) from None
        if ended:
            audit_log("session_end", detail=f"session={session_reference(key)}")
        return ended

    def end_all(self, user_id: int) -> int:
        """End every session of an account ("sign out everywhere").  Returns how many."""
        try:
            with self._pool.connection() as conn:
                ended = end_sessions_of(conn, user_id)
        except psycopg.Error as exc:
            raise database_error("Failed to end the sessions", exc) from None
        audit_log("session_end_all", detail=f"user_id={user_id} ended={ended}")
        return ended

    def __repr__(self) -> str:
        return "SessionStore()"
