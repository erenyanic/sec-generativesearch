"""The stored provider credentials, column-encrypted (D6, D61, D126; WI-1.4).

The store layers a small CRUD surface over the ``provider_credentials``
table that migration ``0002`` creates in PostgreSQL.  It honours the
:class:`~sec_generative_search.core.credentials.CredentialStore`
protocol so the resolver chain treats it identically to the in-memory
session store.

Design notes:

- **Every stored key is ciphertext.**  ``api_key`` holds AES-256-GCM
  ciphertext under the installation's active data key
  (:mod:`~sec_generative_search.core.envelope`), bound to this table, its
  column and the row's ``(user_id, provider)``: a value copied into
  another row does not decrypt.  The data keys are locked by the column
  master key, a secret file outside the database; every process that
  opens the database refuses to start without it, so there is no
  plaintext fallback.

- **A value that does not decrypt fails closed.**  :meth:`get` raises
  :class:`~sec_generative_search.core.exceptions.ColumnEncryptionError`;
  it never answers "no key" and lets the resolver chain fall through to
  another credential.

- **Uses the registry's pool.**  The registry is the process's handle on
  the database; the store takes a connection from its pool per call.

- **Refuses construction with persistence off.**  The constructor reads
  the live ``DB_PERSIST_PROVIDER_CREDENTIALS``.  If persistence is off,
  the store raises :class:`ConfigurationError` rather than silently
  swallowing writes — a no-op store would be an exfiltration trap
  ("set worked, but get returns nothing — where did my key go?").

- **No raw key in any read API except ``get``.**  ``list_providers``
  returns provider names; ``count`` returns an integer; ``__repr__``
  carries no value.  Audit-log entries on ``set`` / ``delete`` /
  ``clear`` mask the credential tail via :func:`mask_secret`.

- **No background pruning.**  Persistent credentials are intentionally
  retained until the user removes them.
"""

from __future__ import annotations

import builtins
from dataclasses import dataclass

import psycopg

from sec_generative_search.config.settings import (
    DatabaseSettings,
    get_settings,
)
from sec_generative_search.core.envelope import ColumnKeyRing
from sec_generative_search.core.exceptions import ConfigurationError
from sec_generative_search.core.logging import audit_log, get_logger
from sec_generative_search.core.security import mask_secret
from sec_generative_search.database.column_keys import process_key_ring
from sec_generative_search.database.metadata import MetadataRegistry
from sec_generative_search.database.postgres import database_error

__all__ = [
    "CredentialRecord",
    "EncryptedCredentialStore",
]

logger = get_logger(__name__)

_TABLE = "provider_credentials"
_COLUMN = "api_key"


@dataclass(frozen=True)
class CredentialRecord:
    """One row from the ``provider_credentials`` table.

    Used only by introspection paths (``count`` / future admin
    listings).  The ``api_key`` is intentionally **not** carried on
    this dataclass — a record returned to a listing context must never
    expose the secret.  The :meth:`EncryptedCredentialStore.get` path
    is the single sanctioned read site for the raw value.
    """

    user_id: str
    provider: str
    created_at: str
    updated_at: str


class EncryptedCredentialStore:
    """Persistent provider-credential store, each value column-encrypted.

    Conforms to
    :class:`~sec_generative_search.core.credentials.CredentialStore`.
    See module docstring for design rationale.

    Construction contract:

    - ``DB_PERSIST_PROVIDER_CREDENTIALS`` MUST be ``True``; otherwise
      :class:`ConfigurationError` — silent no-op writes are an operator
      footgun and refused by design.
    - *key_ring* defaults to the process's key ring
      (:func:`~sec_generative_search.database.column_keys.process_key_ring`),
      which refuses without the column master key.
    """

    def __init__(
        self,
        registry: MetadataRegistry,
        *,
        key_ring: ColumnKeyRing | None = None,
        settings: DatabaseSettings | None = None,
    ) -> None:
        db_settings = settings or get_settings().database

        if not db_settings.persist_provider_credentials:
            raise ConfigurationError(
                "EncryptedCredentialStore requires "
                "DB_PERSIST_PROVIDER_CREDENTIALS=true.  Either enable "
                "the toggle or use the in-memory session store via "
                "`InMemorySessionCredentialStore` instead."
            )
        self._pool = registry.pool
        self._ring = key_ring if key_ring is not None else process_key_ring(self._pool)

    def _seal(self, key_id: str, provider: str, api_key: str) -> bytes:
        return self._ring.encrypt(
            api_key.encode("utf-8"), table=_TABLE, column=_COLUMN, row_id=(key_id, provider)
        )

    def _open(self, key_id: str, provider: str, value: bytes) -> str:
        return self._ring.decrypt(
            value, table=_TABLE, column=_COLUMN, row_id=(key_id, provider)
        ).decode("utf-8")

    # ------------------------------------------------------------------
    # CredentialStore protocol
    # ------------------------------------------------------------------

    def get(self, key_id: str, provider: str) -> str | None:
        """Return the stored credential, or ``None`` if absent.

        Raises :class:`ColumnEncryptionError` when the stored value does
        not decrypt (altered, copied from another row, or a data key this
        master key cannot open): never ``None`` for a row that exists.

        Does not emit an audit log per call — that would flood under
        request rate.  The resolver-level audit
        (:func:`~sec_generative_search.core.credentials.encrypted_user_resolver`)
        logs each successful resolution exactly once.
        """
        try:
            with self._pool.connection() as conn:
                row = conn.execute(
                    "SELECT api_key FROM provider_credentials WHERE user_id = %s AND provider = %s",
                    (key_id, provider),
                ).fetchone()
        except psycopg.Error as exc:
            raise database_error("Failed to read provider credential", exc) from None
        if row is None:
            return None
        return self._open(key_id, provider, bytes(row[0]))

    def set(self, key_id: str, provider: str, api_key: str) -> None:
        """Upsert the credential for ``(key_id, provider)``.

        Updates ``updated_at`` on conflict; preserves the original
        ``created_at`` so rotation history stays observable.
        """
        if not api_key:
            # Same rationale as the in-memory store: an empty string
            # would silently shadow downstream resolvers.
            raise ValueError(
                "api_key must be a non-empty string. Use delete() to remove a stored credential."
            )
        sealed = self._seal(key_id, provider, api_key)
        try:
            with self._pool.connection() as conn:
                conn.execute(
                    "INSERT INTO provider_credentials (user_id, provider, api_key) "
                    "VALUES (%s, %s, %s) ON CONFLICT (user_id, provider) "
                    "DO UPDATE SET api_key = EXCLUDED.api_key, updated_at = now()",
                    (key_id, provider, sealed),
                )
        except psycopg.Error as exc:
            raise database_error("Failed to upsert provider credential", exc) from None

        audit_log(
            "credential_set",
            detail=(
                f"store=encrypted_persistent "
                f"user_id_tail={mask_secret(key_id)} "
                f"provider={provider} "
                f"key_tail={mask_secret(api_key)}"
            ),
        )

    def delete(self, key_id: str, provider: str) -> bool:
        try:
            with self._pool.connection() as conn:
                removed: bool = (
                    conn.execute(
                        "DELETE FROM provider_credentials WHERE user_id = %s AND provider = %s",
                        (key_id, provider),
                    ).rowcount
                    > 0
                )
        except psycopg.Error as exc:
            raise database_error("Failed to delete provider credential", exc) from None

        if removed:
            audit_log(
                "credential_delete",
                detail=(
                    f"store=encrypted_persistent "
                    f"user_id_tail={mask_secret(key_id)} "
                    f"provider={provider}"
                ),
            )
        return removed

    def list_providers(self, key_id: str) -> builtins.set[str]:
        try:
            with self._pool.connection() as conn:
                rows = conn.execute(
                    "SELECT provider FROM provider_credentials WHERE user_id = %s", (key_id,)
                ).fetchall()
        except psycopg.Error as exc:
            raise database_error("Failed to list stored providers", exc) from None
        return {str(row[0]) for row in rows}

    def clear(self, key_id: str) -> int:
        try:
            with self._pool.connection() as conn:
                removed: int = conn.execute(
                    "DELETE FROM provider_credentials WHERE user_id = %s", (key_id,)
                ).rowcount
        except psycopg.Error as exc:
            raise database_error("Failed to clear stored credentials", exc) from None

        if removed:
            audit_log(
                "credential_clear",
                detail=(
                    f"store=encrypted_persistent "
                    f"user_id_tail={mask_secret(key_id)} "
                    f"removed={removed}"
                ),
            )
        return removed

    # ------------------------------------------------------------------
    # Introspection (admin / metrics)
    # ------------------------------------------------------------------

    def count(self) -> int:
        """Return the total number of stored credential rows.

        Does not return the rows themselves and does not group by
        ``user_id`` — the value is for operational metrics only and
        carries no per-tenant detail that could leak via aggregation.
        """
        try:
            with self._pool.connection() as conn:
                row = conn.execute("SELECT count(*) FROM provider_credentials").fetchone()
        except psycopg.Error as exc:
            raise database_error("Failed to count provider credentials", exc) from None
        return 0 if row is None else int(row[0])

    def __repr__(self) -> str:
        # Never echo the pool, a key or any user id.
        return f"EncryptedCredentialStore(data_key_version={self._ring.active_version})"
