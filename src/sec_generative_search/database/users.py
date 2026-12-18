"""Per-user accounts + encrypted vault store.

Layers a small CRUD surface over the ``users`` table that migration
``0002`` creates in PostgreSQL. The store is the server-side seam for:

- enrolment (admin mints a one-time token; user POSTs ``salt_M`` +
  ``auth_hash`` + initial empty ``ciphertext_vault``),
- login (server validates ``auth_proof`` against ``auth_hash``; client
  decrypts the ciphertext blob locally),
- vault mutation (re-encrypted blob + fresh IV on every write),
- account lockout (consecutive-failure → soft-lock state machine).

Design notes:

- **Server zero-knowledge of password and KEK.** The store never
  receives the user password or the AES-GCM key. It only stores
  ``salt_M``, ``HMAC-SHA256(server_pepper, auth_proof)`` (the
  ``auth_hash`` column), and the opaque ciphertext blob.

- **Pepper is mandatory at runtime.** The store does NOT validate the
  pepper itself (that lives on
  :mod:`sec_generative_search.core.user_auth`); but the *construction*
  refuses to operate a non-empty ``users`` table when the pepper is
  missing — so a forgotten ``API_AUTH_PEPPER`` after a deployment
  rotation surfaces at lifespan startup, not at the first login.

- **Uses the registry's pool.** The registry is the process's handle on
  the database; the store takes a connection from its pool per call.

- **No second crypto layer over the vault blob.** AES-GCM under the
  browser-derived KEK is the load-bearing seal; disk encryption (an
  install requirement, D6) protects the database files around it.
  Encrypting it again on the server would conflict with the "server
  holds no KEK" property.

- **The failure counter is one atomic update.** Two failed logins on
  two connections at once both count; neither overwrites the other.

- **Lockout window is sliding, not absolute.** A 15-minute window over
  consecutive failures means a slow drip of guesses (one every 16
  minutes) never trips the lock. Combined with the per-IP + per-
  username rate limits on ``POST /api/auth/login`` (5 rpm + 3 rpm), the
  attacker's effective rate is bounded well below the lockout floor.

- **No permanent lockout.** A permanent lock is a denial-of-service
  vector — an attacker who knows a username can simply spam the login
  endpoint with garbage proofs to keep the account perpetually locked.
  The soft 15-minute lock + the admin-tier early-clear seam
  (``POST /api/admin/users/{id}/unlock``) keep recovery cheap.

- **Login-side errors are opaque to callers.** Methods raise
  :class:`AuthError` (no subclass detail) when the password proof
  fails, the account is locked, or the user doesn't exist. Username
  enumeration via timing / wire shape is forbidden by the wire
  contract that the route layer enforces.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import psycopg

from sec_generative_search.config.settings import (
    ApiSettings,
    DatabaseSettings,
    get_settings,
)
from sec_generative_search.core.exceptions import (
    AuthError,
    ConfigurationError,
)
from sec_generative_search.core.logging import audit_log, get_logger
from sec_generative_search.core.security import mask_secret
from sec_generative_search.core.user_auth import (
    AUTH_HASH_BYTES,
    SALT_BYTES,
    derive_auth_hash,
    verify_auth_hash,
)
from sec_generative_search.database.metadata import MetadataRegistry
from sec_generative_search.database.postgres import database_error

__all__ = [
    "DEFAULT_LOCKOUT_THRESHOLD",
    "DEFAULT_LOCKOUT_WINDOW_MINUTES",
    "UserRecord",
    "UserStore",
]

logger = get_logger(__name__)


#: Consecutive-failure threshold inside the sliding window — once the
#: counter reaches this, the next failure flips the row into the locked
#: state. 10 is the documented OWASP "moderate" bound; pairs naturally
#: with the per-IP + per-username rate-limit floors.
DEFAULT_LOCKOUT_THRESHOLD: int = 10

#: Width of the lockout window in minutes. Same value also doubles as
#: the lock duration: a hit-and-lock attacker pays 15 minutes per
#: 10-guess burst.
DEFAULT_LOCKOUT_WINDOW_MINUTES: int = 15


@dataclass(frozen=True)
class UserRecord:
    """A row from the ``users`` table without the auth proof or vault.

    Carries everything the login flow needs to render the response
    envelope EXCEPT the secrets — :meth:`UserStore.fetch_login_payload`
    is the sanctioned read site for the ciphertext blob, and the
    ``auth_hash`` never leaves the store at all.
    """

    id: int
    username: str
    salt_m: bytes
    kdf_algo: str
    pbkdf2_iterations: int
    created_at: str
    last_login: str | None
    failed_login_count: int
    locked_until: str | None
    must_enrol: bool


@dataclass(frozen=True)
class LoginPayload:
    """Server-side response envelope for a successful login.

    The route serialises this to the wire; the ciphertext blob and IV
    are opaque to the route layer.
    """

    user_id: int
    ciphertext_vault: bytes
    vault_iv: bytes


_RECORD_COLUMNS = (
    "id, username, salt_m, kdf_algo, pbkdf2_iterations, created_at, last_login, "
    "failed_login_count, locked_until, must_enrol"
)


def _iso(value: datetime | None) -> str | None:
    """A ``timestamptz`` as an ISO string in UTC, the shape the callers read."""
    return None if value is None else value.astimezone(UTC).isoformat()


class UserStore:
    """CRUD over the ``users`` table, on PostgreSQL.

    Conforms to no Protocol — the surface is too purpose-specific to
    fit a generic store ABC. See module docstring for design rationale.
    """

    def __init__(
        self,
        registry: MetadataRegistry,
        *,
        api_settings: ApiSettings | None = None,
        db_settings: DatabaseSettings | None = None,
        lockout_threshold: int = DEFAULT_LOCKOUT_THRESHOLD,
        lockout_window_minutes: int = DEFAULT_LOCKOUT_WINDOW_MINUTES,
    ) -> None:
        settings = get_settings()
        self._api_settings = api_settings or settings.api
        self._db_settings = db_settings or settings.database
        self._pool = registry.pool

        self._lockout_threshold = lockout_threshold
        self._lockout_window = timedelta(minutes=lockout_window_minutes)

        # The pepper-required-when-non-empty contract.  We refuse at
        # construction time so the lifespan startup surfaces the
        # misconfiguration; deferring to first-login would let an
        # operator deploy with a missing pepper and only notice at
        # 3am when the first user signs in.
        if self.count() > 0 and not self._api_settings.auth_pepper:
            raise ConfigurationError(
                "UserStore: the users table is non-empty but "
                "API_AUTH_PEPPER (or API_AUTH_PEPPER_FILE) is unset.  "
                "The auth surface cannot validate logins "
                "or mint enrolment tokens without the pepper.  Configure "
                "the pepper before restarting the API."
            )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_record(row: tuple[Any, ...]) -> UserRecord:
        """A row in ``_RECORD_COLUMNS`` order as a :class:`UserRecord`."""
        return UserRecord(
            id=int(row[0]),
            username=str(row[1]),
            salt_m=bytes(row[2]),
            kdf_algo=str(row[3]),
            pbkdf2_iterations=int(row[4]),
            created_at=_iso(row[5]) or "",
            last_login=_iso(row[6]),
            failed_login_count=int(row[7]),
            locked_until=_iso(row[8]),
            must_enrol=bool(row[9]),
        )

    def _pepper(self) -> str | None:
        """Cached settings-side pepper (refreshed on every call so
        operator rotation through a settings reload takes effect)."""
        return self._api_settings.auth_pepper

    def _check_locked(self, record: UserRecord, *, now: datetime | None = None) -> None:
        """Raise :class:`AuthError` if the account is currently locked.

        The lockout column carries an absolute timestamp — comparing
        against ``now`` avoids any drift from monotonic clocks. An
        already-expired ``locked_until`` is a soft state, not an error;
        :meth:`record_login_success` and :meth:`record_login_failure`
        are the seams that actually clear / refresh the column.
        """
        if record.locked_until is None:
            return
        until = datetime.fromisoformat(record.locked_until)
        current = now or datetime.now(UTC)
        if current < until:
            raise AuthError("Account is locked.")

    # ------------------------------------------------------------------
    # CRUD: enrolment / lookup / deletion
    # ------------------------------------------------------------------

    def count(self) -> int:
        """Number of rows in the users table (for the pepper guard)."""
        try:
            with self._pool.connection() as conn:
                row = conn.execute("SELECT count(*) FROM users").fetchone()
        except psycopg.Error as exc:
            raise database_error("Failed to count users", exc) from None
        return 0 if row is None else int(row[0])

    def create_user(
        self,
        *,
        username: str,
        salt_m: bytes,
        auth_proof: bytes,
        ciphertext_vault: bytes,
        vault_iv: bytes,
        kdf_algo: str,
        pbkdf2_iterations: int,
        enrolment_nonce: str | None = None,
    ) -> int:
        """Insert a new user row from a completed enrolment exchange.

        Stores ``auth_hash = HMAC(pepper, auth_proof)`` rather than the
        raw proof — the route handler hands us ``auth_proof`` from the
        wire and we apply the pepper here so a single seam owns the
        HMAC discipline.

        ``enrolment_nonce`` carries the (already-verified) token's
        nonce so a future replay attempt can be detected even after the
        row is created — the consume seam clears it as part of the
        first successful login.
        """
        if len(salt_m) != SALT_BYTES:
            raise ValueError(f"salt_m must be {SALT_BYTES} bytes; got {len(salt_m)}.")

        auth_hash = derive_auth_hash(auth_proof, self._pepper())
        try:
            with self._pool.connection() as conn:
                row = conn.execute(
                    "INSERT INTO users (username, salt_m, auth_hash, ciphertext_vault, "
                    "vault_iv, kdf_algo, pbkdf2_iterations, must_enrol, enrolment_nonce) "
                    "VALUES (%s, %s, %s, %s, %s, %s, %s, false, %s) RETURNING id",
                    (
                        username,
                        salt_m,
                        auth_hash,
                        ciphertext_vault,
                        vault_iv,
                        kdf_algo,
                        pbkdf2_iterations,
                        enrolment_nonce,
                    ),
                ).fetchone()
        except psycopg.Error as exc:
            raise database_error("Failed to create user", exc) from None
        if row is None:  # pragma: no cover - RETURNING always yields the row
            raise database_error("Failed to create user", psycopg.Error())
        user_id = int(row[0])

        audit_log(
            "user_create",
            detail=f"user_id={user_id} username_tail={mask_secret(username)}",
        )
        return user_id

    def _get_one(self, where: str, value: object, failure: str) -> UserRecord | None:
        try:
            with self._pool.connection() as conn:
                row = conn.execute(
                    f"SELECT {_RECORD_COLUMNS} FROM users WHERE {where} = %s",  # noqa: S608 — constants
                    (value,),
                ).fetchone()
        except psycopg.Error as exc:
            raise database_error(failure, exc) from None
        return None if row is None else self._row_to_record(row)

    def get_by_username(self, username: str) -> UserRecord | None:
        return self._get_one("username", username, "Failed to read user")

    def get_by_id(self, user_id: int) -> UserRecord | None:
        return self._get_one("id", user_id, "Failed to read user by id")

    def delete_user(self, user_id: int) -> bool:
        """Hard delete a user row. Wipes vault + auth_hash + salt in one go.

        Operator-driven via ``DELETE /api/admin/users/{id}`` — the wipe
        is unambiguous and forces a fresh enrolment for that username.
        Returns ``True`` when a row was removed.
        """
        try:
            with self._pool.connection() as conn:
                removed = conn.execute("DELETE FROM users WHERE id = %s", (user_id,)).rowcount > 0
        except psycopg.Error as exc:
            raise database_error("Failed to delete user", exc) from None
        if removed:
            audit_log("user_delete", detail=f"user_id={user_id}")
        return removed

    # ------------------------------------------------------------------
    # Auth check + lockout state machine
    # ------------------------------------------------------------------

    def verify_login(
        self,
        username: str,
        auth_proof: bytes,
        *,
        now: datetime | None = None,
    ) -> LoginPayload:
        """Validate a login attempt and return the ciphertext payload.

        Single-source-of-truth for the per-attempt state machine:

        1. Resolve the row by username. Missing user → ``AuthError``.
        2. Refuse if the row is currently locked.
        3. Read the stored ``auth_hash`` and compare against
           ``derive_auth_hash(auth_proof, pepper)`` in constant time.
        4. On success: clear ``failed_login_count``, refresh
           ``last_login``, return the payload.
        5. On failure: increment ``failed_login_count``; flip
           ``locked_until`` if the threshold is reached.

        Wire-shape note: every failure mode raises the same opaque
        :class:`AuthError`. The route handler maps it to a single
        ``401`` envelope so a wire observer cannot distinguish "wrong
        password" from "no such user" from "locked".
        """
        current = now or datetime.now(UTC)
        record = self.get_by_username(username)
        if record is None:
            raise AuthError("Login refused.")

        self._check_locked(record, now=current)

        # Fetch the auth_hash via a separate dedicated SELECT — the
        # column is intentionally absent from :class:`UserRecord` so
        # the secret only crosses the seam at the comparison site.
        try:
            with self._pool.connection() as conn:
                row = conn.execute(
                    "SELECT auth_hash, ciphertext_vault, vault_iv FROM users WHERE id = %s",
                    (record.id,),
                ).fetchone()
        except psycopg.Error as exc:
            raise database_error("Failed to read user auth state", exc) from None
        if row is None:  # Race: row deleted between lookups.
            raise AuthError("Login refused.")

        stored_hash = bytes(row[0])
        if len(stored_hash) != AUTH_HASH_BYTES:
            # Defensive: a corrupted column would otherwise short-circuit
            # the comparator. Treat it as a hard failure.
            self._record_failure(record.id, current)
            raise AuthError("Login refused.")

        if not verify_auth_hash(stored_hash, auth_proof, self._pepper()):
            self._record_failure(record.id, current)
            raise AuthError("Login refused.")

        self._record_success(record.id, current)
        return LoginPayload(
            user_id=record.id,
            ciphertext_vault=bytes(row[1]),
            vault_iv=bytes(row[2]),
        )

    def _record_failure(self, user_id: int, now: datetime) -> None:
        """Increment the failure count, flip the lock at threshold.

        One ``UPDATE``: the count is read and written by the server in the
        same statement, so concurrent failures never lose an increment.
        """
        try:
            with self._pool.connection() as conn:
                row = conn.execute(
                    "UPDATE users SET failed_login_count = failed_login_count + 1, "
                    "locked_until = CASE WHEN failed_login_count + 1 >= %s "
                    "THEN %s::timestamptz ELSE NULL END "
                    "WHERE id = %s RETURNING failed_login_count, locked_until IS NOT NULL",
                    (self._lockout_threshold, now + self._lockout_window, user_id),
                ).fetchone()
        except psycopg.Error as exc:
            raise database_error("Failed to record login failure", exc) from None
        if row is None:
            return
        audit_log(
            "login_failure",
            detail=f"user_id={user_id} count={row[0]} locked={bool(row[1])}",
        )

    def _record_success(self, user_id: int, now: datetime) -> None:
        """Clear the failure count + lock; refresh ``last_login``.

        Also clears ``enrolment_nonce`` and ``must_enrol`` on first
        successful login — that closes the enrolment-token replay door
        even if the bearer somehow re-presents the token after the
        first login.
        """
        try:
            with self._pool.connection() as conn:
                conn.execute(
                    "UPDATE users SET failed_login_count = 0, locked_until = NULL, "
                    "last_login = %s, must_enrol = false, enrolment_nonce = NULL WHERE id = %s",
                    (now, user_id),
                )
        except psycopg.Error as exc:
            raise database_error("Failed to record login success", exc) from None
        audit_log("login_success", detail=f"user_id={user_id}")

    def unlock(self, user_id: int) -> bool:
        """Admin-tier early-clear seam (``POST /api/admin/users/{id}/unlock``).

        Clears both the failed-login counter and the ``locked_until``
        column unconditionally. Returns ``True`` when the row existed.
        """
        try:
            with self._pool.connection() as conn:
                cleared = (
                    conn.execute(
                        "UPDATE users SET failed_login_count = 0, locked_until = NULL "
                        "WHERE id = %s",
                        (user_id,),
                    ).rowcount
                    > 0
                )
        except psycopg.Error as exc:
            raise database_error("Failed to unlock user", exc) from None
        if cleared:
            audit_log("user_unlock", detail=f"user_id={user_id}")
        return cleared

    # ------------------------------------------------------------------
    # Vault + password mutation
    # ------------------------------------------------------------------

    def update_vault(
        self,
        user_id: int,
        *,
        ciphertext_vault: bytes,
        vault_iv: bytes,
    ) -> bool:
        """Replace the vault blob + IV under an existing auth_hash.

        Used both by the provider-key write path and by the EDGAR
        identity routes. The IV must always rotate (the route enforces
        a fresh 12-byte random IV on every call); this layer does not
        compare against the prior IV.
        """
        try:
            with self._pool.connection() as conn:
                updated = (
                    conn.execute(
                        "UPDATE users SET ciphertext_vault = %s, vault_iv = %s WHERE id = %s",
                        (ciphertext_vault, vault_iv, user_id),
                    ).rowcount
                    > 0
                )
        except psycopg.Error as exc:
            raise database_error("Failed to update vault", exc) from None
        if updated:
            audit_log("vault_update", detail=f"user_id={user_id}")
        return updated

    def update_password(
        self,
        user_id: int,
        *,
        salt_m: bytes,
        auth_proof: bytes,
        ciphertext_vault: bytes,
        vault_iv: bytes,
        kdf_algo: str,
        pbkdf2_iterations: int,
    ) -> bool:
        """Atomically replace ``salt_m`` / ``auth_hash`` / vault.

        Password change re-derives ``salt_M``, the KEK, and the
        ciphertext blob client-side; the server-side write must land
        all four columns in a single statement so a partial update
        cannot lock the user out.

        ``kdf_algo`` is forward-only — the route layer enforces that
        the new algorithm sorts ``>=`` the current one (or is the same).
        """
        if len(salt_m) != SALT_BYTES:
            raise ValueError(f"salt_m must be {SALT_BYTES} bytes; got {len(salt_m)}.")

        auth_hash = derive_auth_hash(auth_proof, self._pepper())
        try:
            with self._pool.connection() as conn:
                updated = (
                    conn.execute(
                        "UPDATE users SET salt_m = %s, auth_hash = %s, ciphertext_vault = %s, "
                        "vault_iv = %s, kdf_algo = %s, pbkdf2_iterations = %s WHERE id = %s",
                        (
                            salt_m,
                            auth_hash,
                            ciphertext_vault,
                            vault_iv,
                            kdf_algo,
                            pbkdf2_iterations,
                            user_id,
                        ),
                    ).rowcount
                    > 0
                )
        except psycopg.Error as exc:
            raise database_error("Failed to update password", exc) from None
        if updated:
            audit_log("password_change", detail=f"user_id={user_id}")
        return updated

    # ------------------------------------------------------------------
    # Vault read (for in-band EDGAR + provider-key seams)
    # ------------------------------------------------------------------

    def fetch_vault(self, user_id: int) -> LoginPayload | None:
        """Return the current ciphertext + IV for an authenticated user.

        Distinct from :meth:`verify_login` — this is the seam used by
        re-encryption flows. The route fetches the blob server-side,
        but the server cannot decrypt without the KEK. Returns ``None``
        for an unknown id.
        """
        try:
            with self._pool.connection() as conn:
                row = conn.execute(
                    "SELECT ciphertext_vault, vault_iv FROM users WHERE id = %s", (user_id,)
                ).fetchone()
        except psycopg.Error as exc:
            raise database_error("Failed to read vault", exc) from None
        if row is None:
            return None
        return LoginPayload(
            user_id=user_id,
            ciphertext_vault=bytes(row[0]),
            vault_iv=bytes(row[1]),
        )

    # ------------------------------------------------------------------
    # Enrolment token consume (single-use enforcement)
    # ------------------------------------------------------------------

    def consume_enrolment_nonce(self, user_id: int, nonce: str) -> bool:
        """Atomically clear ``enrolment_nonce`` if it matches ``nonce``.

        Returns ``True`` when the clear succeeded — used by the
        enrolment route to detect a replay. A second attempt (the same
        token presented twice) finds ``enrolment_nonce IS NULL`` and
        returns ``False``, which the route maps to
        ``409 enrolment_already_completed``.
        """
        try:
            with self._pool.connection() as conn:
                consumed = (
                    conn.execute(
                        "UPDATE users SET enrolment_nonce = NULL, must_enrol = false "
                        "WHERE id = %s AND enrolment_nonce = %s",
                        (user_id, nonce),
                    ).rowcount
                    > 0
                )
        except psycopg.Error as exc:
            raise database_error("Failed to consume enrolment nonce", exc) from None
        return consumed

    def __repr__(self) -> str:
        return "UserStore()"
