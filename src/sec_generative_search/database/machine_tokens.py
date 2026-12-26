"""Access tokens for programs that call the API, such as a monitoring server (D45; WI-2.5).

A token has a name and exactly one permission.  It is not a session: it signs nobody
in and opens only the routes whose entry in the route policy table names its
permission.  It is shown once, when it is made; the ``machine_tokens`` table holds only
its SHA-256.  A plain hash is enough: a token has 256 random bits, so there is nothing
to guess.

A revoked or expired token is refused from the next request on.  An outage raises
:class:`DatabaseUnavailableError`: never "no such token" (D74).

A log line names a token by its ID, never by its value, its hash or the name an admin
gave it (rule C).
"""

from __future__ import annotations

import hashlib
import secrets
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import psycopg

from sec_generative_search.core.exceptions import TokenNameTakenError
from sec_generative_search.core.logging import audit_log
from sec_generative_search.core.security import TokenPermission
from sec_generative_search.database.metadata import MetadataRegistry
from sec_generative_search.database.postgres import database_error

__all__ = [
    "TOKEN_BYTES",
    "TOKEN_PREFIX",
    "MachineToken",
    "MachineTokenStore",
    "NewToken",
    "TokenRecord",
]

#: Random bytes in a token: 256 bits.  This is the floor; never weaken it.
TOKEN_BYTES: int = 32

#: Marks the value as one of ours, for people and for tools that look for leaked secrets.
TOKEN_PREFIX: str = "secgs_"

#: A longer value was not made here; it is not worth a query.
_MAX_TOKEN_LENGTH: int = 128

#: ``last_used_at`` is written at most this often, not on every request.
_NOTE_USE_EVERY = timedelta(minutes=1)


@dataclass(frozen=True)
class MachineToken:
    """The token behind a request.  Never its value."""

    id: int
    permission: TokenPermission


@dataclass(frozen=True)
class NewToken:
    """A token just made.  *value* exists here once and is stored nowhere."""

    id: int
    value: str
    created_at: datetime

    def __repr__(self) -> str:
        return f"NewToken(id={self.id})"


@dataclass(frozen=True)
class TokenRecord:
    """What an admin sees of a token."""

    id: int
    name: str
    permission: TokenPermission
    #: The username of the admin who made it, or ``None`` once that account is deleted.
    created_by: str | None
    created_at: datetime
    last_used_at: datetime | None
    expires_at: datetime | None
    revoked_at: datetime | None


def _hash(value: str) -> bytes:
    return hashlib.sha256(value.encode("utf-8")).digest()


class MachineTokenStore:
    """Makes, lists, checks and revokes tokens."""

    def __init__(self, registry: MetadataRegistry) -> None:
        self._pool = registry.pool

    def create(
        self,
        name: str,
        permission: TokenPermission,
        *,
        created_by: int,
        expires_at: datetime | None = None,
        now: datetime | None = None,
    ) -> NewToken:
        """Make a token and return its value, the only time anyone sees it.

        Raises :class:`TokenNameTakenError` while another token in force has the name.
        """
        current = now or datetime.now(UTC)
        value = TOKEN_PREFIX + secrets.token_urlsafe(TOKEN_BYTES)
        try:
            with self._pool.connection() as conn:
                row = conn.execute(
                    "INSERT INTO machine_tokens "
                    "(name, permission, token_hash, created_by, created_at, expires_at) "
                    "VALUES (%s, %s, %s, %s, %s, %s) "
                    "ON CONFLICT (name) WHERE revoked_at IS NULL DO NOTHING RETURNING id",
                    (name, permission.value, _hash(value), created_by, current, expires_at),
                ).fetchone()
        except psycopg.Error as exc:
            raise database_error("Failed to create the token", exc) from None
        if row is None:
            raise TokenNameTakenError("A token with this name is in force.")
        token_id = int(row[0])
        audit_log(
            "machine_token_create",
            detail=f"token_id={token_id} permission={permission.value} user_id={created_by}",
        )
        return NewToken(id=token_id, value=value, created_at=current)

    def resolve(self, value: str, *, now: datetime | None = None) -> MachineToken | None:
        """The token in force with this value, or ``None``.  Notes its use."""
        if not value.startswith(TOKEN_PREFIX) or len(value) > _MAX_TOKEN_LENGTH:
            return None
        current = now or datetime.now(UTC)
        try:
            with self._pool.connection() as conn:
                row = conn.execute(
                    "SELECT id, permission, last_used_at FROM machine_tokens "
                    "WHERE token_hash = %s AND revoked_at IS NULL "
                    "AND (expires_at IS NULL OR expires_at > %s)",
                    (_hash(value), current),
                ).fetchone()
                if row is None:
                    return None
                if row[2] is None or current - row[2] >= _NOTE_USE_EVERY:
                    conn.execute(
                        "UPDATE machine_tokens SET last_used_at = %s WHERE id = %s",
                        (current, row[0]),
                    )
        except psycopg.Error as exc:
            raise database_error("Failed to read the token", exc) from None
        return MachineToken(id=int(row[0]), permission=TokenPermission(row[1]))

    def list_all(self) -> list[TokenRecord]:
        """Every token ever made, newest first, revoked and expired ones included."""
        try:
            with self._pool.connection() as conn:
                rows = conn.execute(
                    "SELECT t.id, t.name, t.permission, u.username, t.created_at, "
                    "t.last_used_at, t.expires_at, t.revoked_at "
                    "FROM machine_tokens t LEFT JOIN users u ON u.id = t.created_by "
                    "ORDER BY t.id DESC"
                ).fetchall()
        except psycopg.Error as exc:
            raise database_error("Failed to list the tokens", exc) from None
        return [TokenRecord(row[0], row[1], TokenPermission(row[2]), *row[3:]) for row in rows]

    def revoke(self, token_id: int, *, revoked_by: int, now: datetime | None = None) -> bool:
        """Refuse a token from now on.  ``False`` if there is none with this ID.

        Revoking it again changes nothing: the first time stays recorded.
        """
        try:
            with self._pool.connection() as conn:
                found = (
                    conn.execute(
                        "UPDATE machine_tokens SET revoked_at = coalesce(revoked_at, %s) "
                        "WHERE id = %s",
                        (now or datetime.now(UTC), token_id),
                    ).rowcount
                    > 0
                )
        except psycopg.Error as exc:
            raise database_error("Failed to revoke the token", exc) from None
        if found:
            audit_log("machine_token_revoke", detail=f"token_id={token_id} user_id={revoked_by}")
        return found

    def __repr__(self) -> str:
        return "MachineTokenStore()"
