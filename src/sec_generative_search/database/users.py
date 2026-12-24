"""Per-user accounts + encrypted vault store.

Layers a small surface over the ``users``, ``password_credentials`` and
``pending_accounts`` tables (migration ``0003``). The store is the
server-side seam for:

- enrolment (an admin or a server command issues a one-time link; the
  user POSTs ``salt_M`` + ``auth_proof`` + initial empty
  ``ciphertext_vault``),
- roles (D1), and the rule that the last admin is never demoted or deleted,
- login (server validates ``auth_proof`` against ``auth_hash``; client
  decrypts the ciphertext blob locally),
- vault mutation (re-encrypted blob + fresh IV on every write),
- account lockout (consecutive-failure → soft-lock state machine).

Design notes:

- **The password is kept apart from the person (D11).** A ``users`` row
  says who somebody is and what they may do; ``password_credentials``
  says how they prove it. An account without a password is valid and
  cannot sign in with one.

- **A link works once, and only the newest one.** Every issued link has a
  ``pending_accounts`` row, one per username. Using the link deletes the
  row in the transaction that writes the account.

- **One lock for the set of admins.** Every write that may add the first
  admin or remove one takes ``_ADMIN_SET_LOCK_KEY`` first, so two
  requests at once cannot each remove "the other" admin.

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

- **A failed login is recorded by one atomic update.** Two of them on
  two connections at once both count; neither overwrites the other.

- **The lockout window slides.** The time of each failure is kept, and
  only those of the last 15 minutes count, so mistakes spread over days
  never lock an account (G-1.8). The failed-login limits per username
  and per address (``database/rate_counters.py``) slow a guesser down
  long before that.

- **No permanent lockout.** A permanent lock is a denial-of-service
  vector — an attacker who knows a username can simply spam the login
  endpoint with garbage proofs to keep the account perpetually locked.
  The soft 15-minute lock and two ways to end it early keep recovery
  cheap: an admin (``POST /api/admin/users/{id}/unlock``) and the
  server's command (``sec-rag account unlock``), the way back for a
  locked-out admin.

- **Login-side errors are opaque to callers.** Methods raise
  :class:`AuthError` (no subclass detail) when the password proof
  fails, the account is locked, or the user doesn't exist. Username
  enumeration via timing / wire shape is forbidden by the wire
  contract that the route layer enforces.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

import psycopg

from sec_generative_search.config.settings import (
    ApiSettings,
    DatabaseSettings,
    get_settings,
)
from sec_generative_search.core.exceptions import (
    AccountExistsError,
    AccountNotFoundError,
    AdminExistsError,
    AuthError,
    ConfigurationError,
    EnrolmentTokenError,
    LastAdminError,
)
from sec_generative_search.core.logging import audit_log, get_logger
from sec_generative_search.core.security import mask_secret
from sec_generative_search.core.user_auth import (
    AUTH_HASH_BYTES,
    DEFAULT_ENROLMENT_TTL_SECONDS,
    INVITATION_TTL_SECONDS,
    SALT_BYTES,
    AccountRole,
    EnrolmentTokenPayload,
    derive_auth_hash,
    mint_enrolment_token,
    verify_auth_hash,
    verify_enrolment_token,
)
from sec_generative_search.database.metadata import MetadataRegistry
from sec_generative_search.database.postgres import database_error
from sec_generative_search.database.rate_counters import forget_failed_logins
from sec_generative_search.database.sessions import end_sessions_of

__all__ = [
    "DEFAULT_LOCKOUT_THRESHOLD",
    "DEFAULT_LOCKOUT_WINDOW_MINUTES",
    "EnrolmentLink",
    "PasswordCredential",
    "UserRecord",
    "UserStore",
]

logger = get_logger(__name__)


#: This many failures inside the sliding window, without a success in
#: between, lock the account. 10 is the documented OWASP "moderate" bound.
DEFAULT_LOCKOUT_THRESHOLD: int = 10

#: Width of the lockout window in minutes. Same value also doubles as
#: the lock duration: a hit-and-lock attacker pays 15 minutes per
#: 10-guess burst.
DEFAULT_LOCKOUT_WINDOW_MINUTES: int = 15


#: Transaction-level advisory lock taken before the set of admins changes.
#: Distinct from ``database/migrate.py``'s key: the two share one key space.
_ADMIN_SET_LOCK_KEY: int = int.from_bytes(b"sec_gsad", "big", signed=True)


@dataclass(frozen=True)
class UserRecord:
    """Who an account belongs to and what it may do. Nothing about how it signs in."""

    id: int
    username: str
    role: AccountRole
    created_at: str
    last_login: str | None


@dataclass(frozen=True)
class PasswordCredential:
    """An account's password parameters and lockout state.

    Never the ``auth_hash``: that does not leave the store.
    """

    user_id: int
    salt_m: bytes
    kdf_algo: str
    pbkdf2_iterations: int
    failed_login_count: int
    locked_until: str | None


@dataclass(frozen=True)
class EnrolmentLink:
    """A freshly issued one-time link. The token is a secret until it is used."""

    username: str
    role: AccountRole
    token: str = field(repr=False)
    expires_at: int  # epoch seconds (UTC)

    @property
    def path(self) -> str:
        """The link without the installation's address, which the server does not know.

        The token is in the fragment: a browser never sends it, so it reaches no
        access log on the way (SV-F16).
        """
        return f"/enrol#token={self.token}"


@dataclass(frozen=True)
class LoginPayload:
    """Server-side response envelope for a successful login.

    The route serialises this to the wire; the ciphertext blob and IV
    are opaque to the route layer.
    """

    user_id: int
    ciphertext_vault: bytes
    vault_iv: bytes


_RECORD_COLUMNS = "id, username, role, created_at, last_login"


def _iso(value: datetime | None) -> str | None:
    """A ``timestamptz`` as an ISO string in UTC, the shape the callers read."""
    return None if value is None else value.astimezone(UTC).isoformat()


class UserStore:
    """Accounts, their password credentials and their pending links, on PostgreSQL.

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
            role=AccountRole(row[2]),
            created_at=_iso(row[3]) or "",
            last_login=_iso(row[4]),
        )

    def _pepper(self) -> str | None:
        """Cached settings-side pepper (refreshed on every call so
        operator rotation through a settings reload takes effect)."""
        return self._api_settings.auth_pepper

    @staticmethod
    def _lock_admin_set(conn: psycopg.Connection[Any]) -> None:
        """Hold the admin-set lock until this transaction ends."""
        conn.execute("SELECT pg_advisory_xact_lock(%s)", (_ADMIN_SET_LOCK_KEY,))

    @staticmethod
    def _admin_count(conn: psycopg.Connection[Any]) -> int:
        row = conn.execute("SELECT count(*) FROM users WHERE role = 'admin'").fetchone()
        return 0 if row is None else int(row[0])

    def _refuse_last_admin(self, conn: psycopg.Connection[Any], user_id: int) -> None:
        """Raise if *user_id* is the only admin. The caller holds the admin-set lock.

        Every change that takes an admin away calls this: demotion and deletion
        today, disabling an account from WI-2.8 (D1).
        """
        row = conn.execute(
            "SELECT 1 FROM users WHERE id = %s AND role = 'admin'", (user_id,)
        ).fetchone()
        if row is not None and self._admin_count(conn) <= 1:
            raise LastAdminError("The last admin cannot be demoted or removed.")

    # ------------------------------------------------------------------
    # Accounts: links, enrolment, lookup, roles, deletion
    # ------------------------------------------------------------------

    def count(self) -> int:
        """Number of rows in the users table (for the pepper guard)."""
        try:
            with self._pool.connection() as conn:
                row = conn.execute("SELECT count(*) FROM users").fetchone()
        except psycopg.Error as exc:
            raise database_error("Failed to count users", exc) from None
        return 0 if row is None else int(row[0])

    def _issue_link(
        self,
        conn: psycopg.Connection[Any],
        *,
        username: str,
        role: AccountRole,
        purpose: str,
    ) -> EnrolmentLink:
        """Sign a link and store its pending row, replacing any older link."""
        ttl = INVITATION_TTL_SECONDS if purpose == "invitation" else DEFAULT_ENROLMENT_TTL_SECONDS
        token = mint_enrolment_token(username, self._pepper(), role=role, ttl_seconds=ttl)
        payload = verify_enrolment_token(token, self._pepper())
        expires_at = datetime.fromtimestamp(payload.expires_at, UTC)
        # Links nobody used; a username should not outlive its invitation.
        conn.execute("DELETE FROM pending_accounts WHERE expires_at <= %s", (datetime.now(UTC),))
        conn.execute(
            "INSERT INTO pending_accounts (username, purpose, role, nonce, expires_at) "
            "VALUES (%s, %s, %s, %s, %s) ON CONFLICT (username) DO UPDATE SET "
            "purpose = EXCLUDED.purpose, role = EXCLUDED.role, nonce = EXCLUDED.nonce, "
            "created_at = now(), expires_at = EXCLUDED.expires_at",
            (username, purpose, role.value, payload.nonce, expires_at),
        )
        return EnrolmentLink(
            username=username, role=role, token=token, expires_at=payload.expires_at
        )

    @staticmethod
    def _refuse_existing(conn: psycopg.Connection[Any], username: str) -> None:
        if conn.execute("SELECT 1 FROM users WHERE username = %s", (username,)).fetchone():
            raise AccountExistsError("An account with this username already exists.")

    def invite(self, username: str, role: AccountRole) -> EnrolmentLink:
        """Issue a one-time link for a new account with *role*.

        Raises :class:`AccountExistsError` when the username is taken.
        """
        try:
            with self._pool.connection() as conn:
                self._refuse_existing(conn, username)
                link = self._issue_link(conn, username=username, role=role, purpose="invitation")
        except psycopg.Error as exc:
            raise database_error("Failed to store the invitation", exc) from None
        self._audit_link("user_enrol_token_minted", link)
        return link

    def invite_first_admin(self, username: str) -> EnrolmentLink:
        """Issue the first admin's link. Only for the server's command (D1).

        Refuses once any admin exists. A second call before the first link is
        used replaces that link, so at most one first-admin link ever works.
        """
        try:
            with self._pool.connection() as conn:
                self._lock_admin_set(conn)
                if self._admin_count(conn) > 0:
                    raise AdminExistsError("An admin account already exists.")
                self._refuse_existing(conn, username)
                conn.execute("DELETE FROM pending_accounts WHERE purpose = 'first_admin'")
                link = self._issue_link(
                    conn, username=username, role=AccountRole.ADMIN, purpose="first_admin"
                )
        except psycopg.Error as exc:
            raise database_error("Failed to store the first admin's invitation", exc) from None
        self._audit_link("first_admin_link_minted", link)
        return link

    def recover(self, username: str) -> EnrolmentLink:
        """Unlock one existing account and issue a link to set its password again.

        Only for the server's recovery command. Acts on the named account
        alone and never changes its role. Until the link is used the old
        password and the vault stay as they are; using it replaces both, since
        nobody can open a vault without the password that locked it.
        """
        try:
            with self._pool.connection() as conn:
                row = conn.execute(
                    "SELECT id, role FROM users WHERE username = %s", (username,)
                ).fetchone()
                if row is None:
                    raise AccountNotFoundError("No account has this username.")
                self._clear_failures(conn, int(row[0]))
                forget_failed_logins(conn, username)
                link = self._issue_link(
                    conn, username=username, role=AccountRole(row[1]), purpose="recovery"
                )
        except psycopg.Error as exc:
            raise database_error("Failed to recover the account", exc) from None
        self._audit_link("account_recovery_link_minted", link)
        return link

    @staticmethod
    def _audit_link(action: str, link: EnrolmentLink) -> None:
        """Record that a link was issued, never the link itself."""
        audit_log(
            action,
            detail=(
                f"username_tail={mask_secret(link.username)} role={link.role.value} "
                f"expires_at={link.expires_at}"
            ),
        )

    def complete_enrolment(
        self,
        invitation: EnrolmentTokenPayload,
        *,
        salt_m: bytes,
        auth_proof: bytes,
        ciphertext_vault: bytes,
        vault_iv: bytes,
        kdf_algo: str,
        pbkdf2_iterations: int,
    ) -> int:
        """Use a verified link: write the account and its password, return the id.

        *invitation* is what :func:`verify_enrolment_token` returned. The
        pending row must match it in username, nonce and role; it is deleted
        in the same transaction, so the link works once.

        Stores ``auth_hash = HMAC(pepper, auth_proof)`` rather than the raw
        proof, so a single seam owns the HMAC discipline.

        Raises:
            EnrolmentTokenError: the link was used, replaced or has expired,
                or it is a first-admin link and an admin exists.
            AccountExistsError: the username was taken in the meantime.
        """
        if len(salt_m) != SALT_BYTES:
            raise ValueError(f"salt_m must be {SALT_BYTES} bytes; got {len(salt_m)}.")

        auth_hash = derive_auth_hash(auth_proof, self._pepper())
        try:
            with self._pool.connection() as conn:
                if invitation.role is AccountRole.ADMIN:
                    self._lock_admin_set(conn)
                pending = conn.execute(
                    "DELETE FROM pending_accounts WHERE username = %s AND nonce = %s "
                    "AND role = %s AND expires_at > %s RETURNING purpose",
                    (
                        invitation.username,
                        invitation.nonce,
                        invitation.role.value,
                        datetime.now(UTC),
                    ),
                ).fetchone()
                if pending is None:
                    raise EnrolmentTokenError("Enrolment link is not pending.")
                purpose = str(pending[0])
                if purpose == "first_admin" and self._admin_count(conn) > 0:
                    raise EnrolmentTokenError("An admin account already exists.")

                if purpose == "recovery":
                    row = conn.execute(
                        "UPDATE users SET ciphertext_vault = %s, vault_iv = %s "
                        "WHERE username = %s RETURNING id",
                        (ciphertext_vault, vault_iv, invitation.username),
                    ).fetchone()
                    if row is None:
                        raise EnrolmentTokenError("The account no longer exists.")
                    # Whoever knew the old password is signed out everywhere.
                    end_sessions_of(conn, int(row[0]))
                else:
                    row = conn.execute(
                        "INSERT INTO users (username, role, ciphertext_vault, vault_iv) "
                        "VALUES (%s, %s, %s, %s) ON CONFLICT (username) DO NOTHING RETURNING id",
                        (
                            invitation.username,
                            invitation.role.value,
                            ciphertext_vault,
                            vault_iv,
                        ),
                    ).fetchone()
                    if row is None:
                        raise AccountExistsError("An account with this username already exists.")
                user_id = int(row[0])
                conn.execute(
                    "INSERT INTO password_credentials "
                    "(user_id, salt_m, auth_hash, kdf_algo, pbkdf2_iterations) "
                    "VALUES (%s, %s, %s, %s, %s) ON CONFLICT (user_id) DO UPDATE SET "
                    "salt_m = EXCLUDED.salt_m, auth_hash = EXCLUDED.auth_hash, "
                    "kdf_algo = EXCLUDED.kdf_algo, "
                    "pbkdf2_iterations = EXCLUDED.pbkdf2_iterations, "
                    "failed_logins = '{}', locked_until = NULL",
                    (user_id, salt_m, auth_hash, kdf_algo, pbkdf2_iterations),
                )
        except psycopg.Error as exc:
            raise database_error("Failed to complete the enrolment", exc) from None

        audit_log(
            "account_recovered" if purpose == "recovery" else "user_create",
            detail=(
                f"user_id={user_id} username_tail={mask_secret(invitation.username)} "
                f"purpose={purpose}"
            ),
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

    def get_password_credential(self, user_id: int) -> PasswordCredential | None:
        """The account's password parameters, or ``None`` if it has no password."""
        try:
            with self._pool.connection() as conn:
                row = conn.execute(
                    "SELECT user_id, salt_m, kdf_algo, pbkdf2_iterations, "
                    "cardinality(failed_logins), locked_until "
                    "FROM password_credentials WHERE user_id = %s",
                    (user_id,),
                ).fetchone()
        except psycopg.Error as exc:
            raise database_error("Failed to read the password parameters", exc) from None
        if row is None:
            return None
        return PasswordCredential(
            user_id=int(row[0]),
            salt_m=bytes(row[1]),
            kdf_algo=str(row[2]),
            pbkdf2_iterations=int(row[3]),
            failed_login_count=int(row[4]),
            locked_until=_iso(row[5]),
        )

    def set_role(self, user_id: int, role: AccountRole) -> bool:
        """Promote or demote an account. ``False`` when it does not exist.

        Raises :class:`LastAdminError` rather than demote the only admin.
        """
        try:
            with self._pool.connection() as conn:
                self._lock_admin_set(conn)
                if role is not AccountRole.ADMIN:
                    self._refuse_last_admin(conn, user_id)
                changed = (
                    conn.execute(
                        "UPDATE users SET role = %s WHERE id = %s", (role.value, user_id)
                    ).rowcount
                    > 0
                )
        except psycopg.Error as exc:
            raise database_error("Failed to change the role", exc) from None
        if changed:
            audit_log("user_role_change", detail=f"user_id={user_id} role={role.value}")
        return changed

    def delete_user(self, user_id: int) -> bool:
        """Hard delete an account: its password, vault, sessions and any
        pending link go too.

        Operator-driven via ``DELETE /api/admin/users/{id}`` — the wipe
        is unambiguous and forces a fresh enrolment for that username.
        Returns ``True`` when a row was removed; raises
        :class:`LastAdminError` rather than remove the only admin.
        """
        try:
            with self._pool.connection() as conn:
                self._lock_admin_set(conn)
                self._refuse_last_admin(conn, user_id)
                row = conn.execute(
                    "DELETE FROM users WHERE id = %s RETURNING username", (user_id,)
                ).fetchone()
                if row is not None:
                    conn.execute("DELETE FROM pending_accounts WHERE username = %s", (row[0],))
        except psycopg.Error as exc:
            raise database_error("Failed to delete user", exc) from None
        if row is not None:
            audit_log("user_delete", detail=f"user_id={user_id}")
        return row is not None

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
        """Prove who somebody is with a password, and return their ciphertext vault.

        Proof only: it creates no session. The route does that as a separate
        step, so another way to prove identity can come later (D11).

        Single-source-of-truth for the per-attempt state machine:

        1. Resolve the row by username. A missing user, or one without a
           password → ``AuthError``.
        2. Refuse if the row is currently locked.
        3. Read the stored ``auth_hash`` and compare against
           ``derive_auth_hash(auth_proof, pepper)`` in constant time.
        4. On success: forget the failures, refresh ``last_login``,
           return the payload.
        5. On failure: record it; set ``locked_until`` if the last 15
           minutes hold as many as the threshold.

        Wire-shape note: every failure mode raises the same opaque
        :class:`AuthError`. The route handler maps it to a single
        ``401`` envelope so a wire observer cannot distinguish "wrong
        password" from "no such user" from "locked".
        """
        current = now or datetime.now(UTC)
        # The auth_hash is read here and nowhere else: it is absent from every
        # record type, so the secret stays at the comparison site.
        try:
            with self._pool.connection() as conn:
                row = conn.execute(
                    "SELECT c.auth_hash, u.ciphertext_vault, u.vault_iv, u.id, c.locked_until "
                    "FROM users u JOIN password_credentials c ON c.user_id = u.id "
                    "WHERE u.username = %s",
                    (username,),
                ).fetchone()
        except psycopg.Error as exc:
            raise database_error("Failed to read user auth state", exc) from None
        if row is None or row[1] is None:
            raise AuthError("Login refused.")
        user_id = int(row[3])
        # An expired ``locked_until`` is a soft state; the next success or failure clears it.
        if row[4] is not None and current < row[4]:
            raise AuthError("Account is locked.")

        stored_hash = bytes(row[0])
        if len(stored_hash) != AUTH_HASH_BYTES:
            # Defensive: a corrupted column would otherwise short-circuit
            # the comparator. Treat it as a hard failure.
            self._record_failure(user_id, current)
            raise AuthError("Login refused.")

        if not verify_auth_hash(stored_hash, auth_proof, self._pepper()):
            self._record_failure(user_id, current)
            raise AuthError("Login refused.")

        self._record_success(user_id, current)
        return LoginPayload(
            user_id=user_id,
            ciphertext_vault=bytes(row[1]),
            vault_iv=bytes(row[2]),
        )

    def _record_failure(self, user_id: int, now: datetime) -> None:
        """Record a failure, drop those outside the window, lock at the threshold.

        One ``UPDATE``: the server reads and writes the list in the same
        statement, so concurrent failures never lose one.
        """
        try:
            with self._pool.connection() as conn:
                row = conn.execute(
                    "UPDATE password_credentials SET failed_logins = "
                    "ARRAY(SELECT t FROM unnest(failed_logins) t WHERE t > %(since)s) "
                    "|| %(now)s::timestamptz, "
                    "locked_until = CASE WHEN "
                    "(SELECT count(*) FROM unnest(failed_logins) t WHERE t > %(since)s) + 1 "
                    ">= %(threshold)s THEN %(until)s::timestamptz END "
                    "WHERE user_id = %(user_id)s "
                    "RETURNING cardinality(failed_logins), locked_until IS NOT NULL",
                    {
                        "since": now - self._lockout_window,
                        "now": now,
                        "threshold": self._lockout_threshold,
                        "until": now + self._lockout_window,
                        "user_id": user_id,
                    },
                ).fetchone()
        except psycopg.Error as exc:
            raise database_error("Failed to record login failure", exc) from None
        if row is None:
            return
        audit_log(
            "login_failure",
            detail=f"user_id={user_id} count={row[0]} locked={bool(row[1])}",
        )

    @staticmethod
    def _clear_failures(conn: psycopg.Connection[Any], user_id: int) -> bool:
        """Forget the failures and the lock. ``False`` for an account without a password."""
        return (
            conn.execute(
                "UPDATE password_credentials SET failed_logins = '{}', locked_until = NULL "
                "WHERE user_id = %s",
                (user_id,),
            ).rowcount
            > 0
        )

    def _record_success(self, user_id: int, now: datetime) -> None:
        """Forget the failures and the lock; refresh ``last_login``."""
        try:
            with self._pool.connection() as conn:
                self._clear_failures(conn, user_id)
                conn.execute("UPDATE users SET last_login = %s WHERE id = %s", (now, user_id))
        except psycopg.Error as exc:
            raise database_error("Failed to record login success", exc) from None
        audit_log("login_success", detail=f"user_id={user_id}")

    def unlock(self, user_id: int) -> bool:
        """End a lock early (an admin's route and ``sec-rag account unlock``).

        Forgets the failures behind the lock and those of the per-username
        limit, so the person can sign in at once. The password does not change.
        Returns ``True`` when the account has a password.
        """
        try:
            with self._pool.connection() as conn:
                cleared = self._clear_failures(conn, user_id)
                row = conn.execute(
                    "SELECT username FROM users WHERE id = %s", (user_id,)
                ).fetchone()
                if row is not None:
                    forget_failed_logins(conn, str(row[0]))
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
        all of them in one transaction so a partial update cannot lock
        the user out. Every session of the account ends in the same
        transaction (D2); the caller opens a new one for this browser.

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
                        "UPDATE password_credentials SET salt_m = %s, auth_hash = %s, "
                        "kdf_algo = %s, pbkdf2_iterations = %s WHERE user_id = %s",
                        (salt_m, auth_hash, kdf_algo, pbkdf2_iterations, user_id),
                    ).rowcount
                    > 0
                )
                if updated:
                    conn.execute(
                        "UPDATE users SET ciphertext_vault = %s, vault_iv = %s WHERE id = %s",
                        (ciphertext_vault, vault_iv, user_id),
                    )
                    end_sessions_of(conn, user_id)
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
        for an unknown id or an account without a vault.
        """
        try:
            with self._pool.connection() as conn:
                row = conn.execute(
                    "SELECT ciphertext_vault, vault_iv FROM users WHERE id = %s", (user_id,)
                ).fetchone()
        except psycopg.Error as exc:
            raise database_error("Failed to read vault", exc) from None
        if row is None or row[0] is None:
            return None
        return LoginPayload(
            user_id=user_id,
            ciphertext_vault=bytes(row[0]),
            vault_iv=bytes(row[1]),
        )

    def __repr__(self) -> str:
        return "UserStore()"
