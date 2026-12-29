"""Per-user accounts + encrypted vault store.

Layers a small surface over the ``users``, ``password_credentials`` and
``pending_accounts`` tables (migration ``0003``). The store is the
server-side seam for:

- enrolment (an admin or a server command issues a one-time link; the
  user POSTs ``salt_M`` + ``auth_proof`` + initial empty
  ``ciphertext_vault``),
- roles (D1), and the rule that the last admin is never demoted, disabled or deleted,
- offboarding (D65): disabling an account, which can be undone, and deleting it,
- login (server validates ``auth_proof`` against ``auth_hash``; client
  decrypts the ciphertext blob locally),
- vault mutation (a whole new blob with a fresh nonce on every write),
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
  receives the user password or an AES-GCM key. It only stores
  ``salt_M``, ``HMAC-SHA256(server_pepper, auth_proof)`` (the
  ``auth_hash`` column), the opaque vault, and locked copies of the data
  key that encrypts it (D11; the formats are in ``core/vault_formats.py``).

- **A password change touches no vault.** It replaces the copy of the data
  key that the old password locked, and nothing else.

- **The password's copy of the data key is column-encrypted.** Its salt is
  in the same row, so without that a copy of the table would let anybody
  test passwords against it, pepper or not. The column master key is a file
  outside the database (D6; ``core/envelope.py``). A copy that does not
  decrypt raises; it never reads as a wrong password.

- **A new pepper replaces the old one sign-in by sign-in (D61).** Each hash
  records its pepper's version. When somebody proves their password against
  an older one, the hash is made again with the newest in the same step.

- **Pepper is mandatory at runtime.** The store does NOT validate the
  pepper itself (that lives on
  :mod:`sec_generative_search.core.user_auth`); but the *construction*
  refuses to operate a non-empty ``users`` table when the pepper is
  missing — so a forgotten ``API_AUTH_PEPPER`` after a deployment
  rotation surfaces at lifespan startup, not at the first login.

- **Uses the registry's pool.** The registry is the process's handle on
  the database; the store takes a connection from its pool per call.

- **No second crypto layer over the vault blob.** AES-GCM under the data
  key, which only the browser can open, is the load-bearing seal; disk
  encryption (an install requirement, D6) protects the database files
  around it.

- **A failed login is recorded by one atomic update.** Two of them on
  two connections at once both count; neither overwrites the other.

- **The lockout window slides.** The time of each failure is kept, and
  only those of the last 15 minutes count, so mistakes spread over days
  never lock an account (G-1.8). The failed-login limits per username
  and per address (``database/rate_counters.py``) slow a guesser down
  long before that.

- **Disabled is not deleted (D65).** A disabled account keeps its password,
  vault and chats and cannot sign in; its sessions and open links go in the
  same transaction. It does not count as an admin.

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
from typing import Any, Final

import psycopg

from sec_generative_search.config.settings import (
    ApiSettings,
    DatabaseSettings,
    get_settings,
)
from sec_generative_search.core.envelope import ColumnKeyRing
from sec_generative_search.core.exceptions import (
    AccountDisabledError,
    AccountExistsError,
    AccountNotFoundError,
    AdminExistsError,
    AuthError,
    ConfigurationError,
    EnrolmentTokenError,
    FormerChatsGoneError,
    LastAdminError,
)
from sec_generative_search.core.logging import audit_log, get_logger
from sec_generative_search.core.security import mask_secret, secure_compare
from sec_generative_search.core.user_auth import (
    AUTH_HASH_BYTES,
    DEFAULT_ENROLMENT_TTL_SECONDS,
    INVITATION_TTL_SECONDS,
    SALT_BYTES,
    AccountRole,
    EnrolmentTokenPayload,
    Peppers,
    derive_auth_hash,
    mint_enrolment_token,
    verify_auth_hash,
    verify_enrolment_token,
)
from sec_generative_search.database.chats import set_chats_aside
from sec_generative_search.database.column_keys import process_key_ring
from sec_generative_search.database.metadata import MetadataRegistry
from sec_generative_search.database.postgres import database_error
from sec_generative_search.database.rate_counters import forget_failed_logins
from sec_generative_search.database.sessions import end_sessions_of

__all__ = [
    "DEFAULT_LOCKOUT_THRESHOLD",
    "DEFAULT_LOCKOUT_WINDOW_MINUTES",
    "AccountSummary",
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
class AccountSummary:
    """What an admin sees of an account. Nothing of its password, vault or chats."""

    id: int
    username: str
    role: AccountRole
    created_at: datetime
    last_login: datetime | None
    #: Locked after too many failed sign-ins until then; ``None`` when it is not.
    locked_until: datetime | None
    disabled_at: datetime | None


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
    #: The data key, locked with the password that was just proven.
    locked_data_key: bytes


#: Where the password's copy of the data key is stored; part of its associated data.
_COPY_COLUMN: Final = {"table": "password_credentials", "column": "locked_data_key"}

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
        key_ring: ColumnKeyRing | None = None,
        lockout_threshold: int = DEFAULT_LOCKOUT_THRESHOLD,
        lockout_window_minutes: int = DEFAULT_LOCKOUT_WINDOW_MINUTES,
    ) -> None:
        settings = get_settings()
        self._api_settings = api_settings or settings.api
        self._db_settings = db_settings or settings.database
        self._pool = registry.pool
        # The process's own by default, opened when first needed: the server's
        # account commands make links and end locks without it.
        self._key_ring = key_ring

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
        self._report_pepper_versions()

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

    def _peppers(self) -> Peppers:
        """Every pepper by version, read from the settings on each call."""
        peppers = self._api_settings.peppers
        if peppers is None:
            raise ConfigurationError("API_AUTH_PEPPER (or API_AUTH_PEPPER_FILE) is not set.")
        return peppers

    def _pepper(self) -> str | None:
        """The pepper in use, for a new hash or a link's signature."""
        peppers = self._api_settings.peppers
        return None if peppers is None else peppers.current

    def _report_pepper_versions(self) -> None:
        """Say at start how far a pepper rotation has come, and whether a line went too early."""
        peppers = self._api_settings.peppers
        if peppers is None:
            return
        try:
            with self._pool.connection() as conn:
                used = {
                    int(version): int(count)
                    for version, count in conn.execute(
                        "SELECT pepper_version, count(*) FROM password_credentials "
                        "GROUP BY pepper_version"
                    )
                }
                waiting = {
                    int(version): until
                    for version, until in conn.execute(
                        "SELECT pepper_version, max(delete_at) FROM former_data_keys "
                        "GROUP BY pepper_version"
                    )
                }
        except psycopg.Error as exc:
            raise database_error("Failed to check the pepper versions", exc) from None
        missing = sum(count for version, count in used.items() if version not in peppers.by_version)
        if missing:
            logger.error(
                "%d accounts cannot sign in: their password hashes were made with a pepper "
                "that is no longer in API_AUTH_PEPPER_FILE. Put its line back, or recover them.",
                missing,
            )
        for version in sorted(set(peppers.by_version) - {peppers.current_version}):
            if used.get(version):
                logger.warning(
                    "%d accounts still use pepper version %d and move at their next sign-in "
                    "with a password. Keep its line in API_AUTH_PEPPER_FILE until then.",
                    used[version],
                    version,
                )
            elif version in waiting:
                logger.warning(
                    "Chats set aside after a forgotten password still need pepper version %d. "
                    "Keep its line in API_AUTH_PEPPER_FILE until %s.",
                    version,
                    waiting[version].astimezone(UTC).date().isoformat(),
                )
            else:
                logger.info(
                    "No account uses pepper version %d any more: its line can be removed.", version
                )

    def _seal_copy(self, copy: bytes, user_id: int) -> bytes:
        """Column-encrypt the password's copy of the data key, for this account's row only."""
        ring = self._key_ring or process_key_ring(self._pool)
        return ring.encrypt(copy, row_id=str(user_id), **_COPY_COLUMN)

    def _open_copy(self, stored: bytes, user_id: int) -> bytes:
        ring = self._key_ring or process_key_ring(self._pool)
        return ring.decrypt(stored, row_id=str(user_id), **_COPY_COLUMN)

    @staticmethod
    def _lock_admin_set(conn: psycopg.Connection[Any]) -> None:
        """Hold the admin-set lock until this transaction ends."""
        conn.execute("SELECT pg_advisory_xact_lock(%s)", (_ADMIN_SET_LOCK_KEY,))

    @staticmethod
    def _admin_count(conn: psycopg.Connection[Any]) -> int:
        """How many admins there are. A disabled one is none: nobody can sign in as it."""
        row = conn.execute(
            "SELECT count(*) FROM users WHERE role = 'admin' AND disabled_at IS NULL"
        ).fetchone()
        return 0 if row is None else int(row[0])

    def _refuse_last_admin(self, conn: psycopg.Connection[Any], user_id: int) -> None:
        """Raise if *user_id* is the only admin. The caller holds the admin-set lock.

        Every change that takes an admin away calls this: demoting, disabling and
        deleting (D1).
        """
        row = conn.execute(
            "SELECT 1 FROM users WHERE id = %s AND role = 'admin' AND disabled_at IS NULL",
            (user_id,),
        ).fetchone()
        if row is not None and self._admin_count(conn) <= 1:
            raise LastAdminError("The last admin cannot be demoted, disabled or removed.")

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

    def recover(self, username: str, *, requested_by: int | None = None) -> EnrolmentLink:
        """Unlock one existing account and issue a link to set its password again.

        For the server's recovery command, and for an admin, *requested_by*. Acts
        on the named account alone and never changes its role. Raises
        :class:`AccountDisabledError` for a disabled one: using the link would
        empty a vault that Disable promises to keep. Until the link is used the old
        password and the vault stay as they are; using it replaces both, since
        nobody can open a vault without the password that locked it.
        """
        try:
            with self._pool.connection() as conn:
                row = conn.execute(
                    "SELECT id, role, disabled_at IS NOT NULL FROM users WHERE username = %s",
                    (username,),
                ).fetchone()
                if row is None:
                    raise AccountNotFoundError("No account has this username.")
                if row[2]:
                    raise AccountDisabledError("This account is disabled.")
                self._clear_failures(conn, int(row[0]))
                forget_failed_logins(conn, username)
                link = self._issue_link(
                    conn, username=username, role=AccountRole(row[1]), purpose="recovery"
                )
        except psycopg.Error as exc:
            raise database_error("Failed to recover the account", exc) from None
        if requested_by is None:
            self._audit_link("account_recovery_link_minted", link)
        else:
            self._audit_link(
                "account_reset_link_minted", link, f" user_id={int(row[0])} by={requested_by}"
            )
        return link

    @staticmethod
    def _audit_link(action: str, link: EnrolmentLink, more: str = "") -> None:
        """Record that a link was issued, never the link itself."""
        audit_log(
            action,
            detail=(
                f"username_tail={mask_secret(link.username)} role={link.role.value} "
                f"expires_at={link.expires_at}{more}"
            ),
        )

    def complete_enrolment(
        self,
        invitation: EnrolmentTokenPayload,
        *,
        salt_m: bytes,
        auth_proof: bytes,
        ciphertext_vault: bytes,
        locked_data_key: bytes,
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

        peppers = self._peppers()
        auth_hash = derive_auth_hash(auth_proof, peppers.current)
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
                    # A new data key comes with it, so a copy of the old one goes.
                    row = conn.execute(
                        "UPDATE users SET ciphertext_vault = %s, escrow_data_key = NULL "
                        "WHERE username = %s AND disabled_at IS NULL RETURNING id",
                        (ciphertext_vault, invitation.username),
                    ).fetchone()
                    if row is None:
                        raise EnrolmentTokenError("The account is gone or disabled.")
                    # Whoever knew the old password is signed out everywhere.
                    end_sessions_of(conn, int(row[0]))
                    # The new key opens none of the chats. They wait for the old password.
                    set_chats_aside(conn, int(row[0]), datetime.now(UTC))
                else:
                    row = conn.execute(
                        "INSERT INTO users (username, role, ciphertext_vault) "
                        "VALUES (%s, %s, %s) ON CONFLICT (username) DO NOTHING RETURNING id",
                        (invitation.username, invitation.role.value, ciphertext_vault),
                    ).fetchone()
                    if row is None:
                        raise AccountExistsError("An account with this username already exists.")
                user_id = int(row[0])
                conn.execute(
                    "INSERT INTO password_credentials "
                    "(user_id, salt_m, auth_hash, pepper_version, locked_data_key, "
                    "kdf_algo, pbkdf2_iterations) "
                    "VALUES (%s, %s, %s, %s, %s, %s, %s) ON CONFLICT (user_id) DO UPDATE SET "
                    "salt_m = EXCLUDED.salt_m, auth_hash = EXCLUDED.auth_hash, "
                    "pepper_version = EXCLUDED.pepper_version, "
                    "locked_data_key = EXCLUDED.locked_data_key, "
                    "kdf_algo = EXCLUDED.kdf_algo, "
                    "pbkdf2_iterations = EXCLUDED.pbkdf2_iterations, "
                    "failed_logins = '{}', locked_until = NULL",
                    (
                        user_id,
                        salt_m,
                        auth_hash,
                        peppers.current_version,
                        self._seal_copy(locked_data_key, user_id),
                        kdf_algo,
                        pbkdf2_iterations,
                    ),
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

    def list_accounts(self, *, now: datetime | None = None) -> list[AccountSummary]:
        """Every account, by username, for an admin."""
        try:
            with self._pool.connection() as conn:
                rows = conn.execute(
                    "SELECT u.id, u.username, u.role, u.created_at, u.last_login, "
                    "CASE WHEN c.locked_until > %s THEN c.locked_until END, u.disabled_at "
                    "FROM users u LEFT JOIN password_credentials c ON c.user_id = u.id "
                    "ORDER BY u.username",
                    (now or datetime.now(UTC),),
                ).fetchall()
        except psycopg.Error as exc:
            raise database_error("Failed to list the accounts", exc) from None
        return [AccountSummary(row[0], row[1], AccountRole(row[2]), *row[3:]) for row in rows]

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

    def disable(self, user_id: int, *, by: int | None = None) -> bool:
        """Keep an account from signing in, until :meth:`enable` (D65).

        Its sessions end in the same transaction, and with them every browser's way
        into the vault (D8); an open recovery link goes too. Nothing else changes.
        ``False`` when there is no such account; raises :class:`LastAdminError`
        rather than disable the only admin.
        """
        try:
            with self._pool.connection() as conn:
                self._lock_admin_set(conn)
                self._refuse_last_admin(conn, user_id)
                # In the order in which using a link locks the same rows.
                conn.execute(
                    "DELETE FROM pending_accounts "
                    "WHERE username = (SELECT username FROM users WHERE id = %s)",
                    (user_id,),
                )
                found = (
                    conn.execute(
                        "UPDATE users SET disabled_at = coalesce(disabled_at, %s) WHERE id = %s",
                        (datetime.now(UTC), user_id),
                    ).rowcount
                    > 0
                )
                # After the update, which waits for a sign-in that is under way.
                ended = end_sessions_of(conn, user_id)
        except psycopg.Error as exc:
            raise database_error("Failed to disable the account", exc) from None
        if found:
            audit_log("user_disable", detail=f"user_id={user_id} sessions_ended={ended} by={by}")
        return found

    def enable(self, user_id: int, *, by: int | None = None) -> bool:
        """Let a disabled account sign in again, with the password it had.

        ``False`` when there is no such account.
        """
        try:
            with self._pool.connection() as conn:
                self._lock_admin_set(conn)
                found = (
                    conn.execute(
                        "UPDATE users SET disabled_at = NULL WHERE id = %s", (user_id,)
                    ).rowcount
                    > 0
                )
        except psycopg.Error as exc:
            raise database_error("Failed to enable the account", exc) from None
        if found:
            audit_log("user_enable", detail=f"user_id={user_id} by={by}")
        return found

    def delete_user(self, user_id: int, *, by: int | None = None) -> bool:
        """Hard delete an account: its password, vault, every copy of its data key,
        its chats, sessions and any pending link go too, so nothing of it can be
        decrypted any more (D65).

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
            audit_log("user_delete", detail=f"user_id={user_id} by={by}")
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
        2. Refuse if the row is currently locked or the account disabled.
        3. Read the stored ``auth_hash`` and compare against
           ``derive_auth_hash(auth_proof, pepper)`` in constant time, with
           the pepper of the version stored beside it.
        4. On success: forget the failures, refresh ``last_login``, move the
           hash to the newest pepper, return the payload.
        5. On failure: record it; set ``locked_until`` if the last 15
           minutes hold as many as the threshold.

        Wire-shape note: every failure mode raises the same opaque
        :class:`AuthError`. The route handler maps it to a single
        ``401`` envelope so a wire observer cannot distinguish "wrong
        password" from "no such user" from "locked" or "disabled".
        """
        current = now or datetime.now(UTC)
        # The auth_hash is read here and nowhere else: it is absent from every
        # record type, so the secret stays at the comparison site.
        try:
            with self._pool.connection() as conn:
                row = conn.execute(
                    "SELECT c.auth_hash, u.ciphertext_vault, c.locked_data_key, u.id, "
                    "c.locked_until, c.pepper_version, u.disabled_at IS NOT NULL "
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
        if row[6]:
            raise AuthError("Account is disabled.")

        stored_hash = bytes(row[0])
        if len(stored_hash) != AUTH_HASH_BYTES:
            # Defensive: a corrupted column would otherwise short-circuit
            # the comparator. Treat it as a hard failure.
            self._record_failure(user_id, current)
            raise AuthError("Login refused.")

        peppers = self._peppers()
        pepper = peppers.by_version.get(int(row[5]))
        if pepper is None:
            # Not the person's mistake, so it does not count towards a lock.
            logger.error("user_id=%d cannot sign in: pepper version %d is missing", user_id, row[5])
            raise AuthError("Login refused.")
        if not verify_auth_hash(stored_hash, auth_proof, pepper):
            self._record_failure(user_id, current)
            raise AuthError("Login refused.")

        locked_data_key = self._open_copy(bytes(row[2]), user_id)
        self._record_success(user_id, current)
        if row[5] != peppers.current_version:
            self._move_to_current_pepper(user_id, stored_hash, auth_proof, peppers)
        return LoginPayload(
            user_id=user_id,
            ciphertext_vault=bytes(row[1]),
            locked_data_key=locked_data_key,
        )

    def open_former_key(
        self, user_id: int, key_id: int, auth_proof: bytes, *, now: datetime | None = None
    ) -> bytes:
        """The old locked data key of chats set aside, for whoever proves the old password.

        The copy that a forgotten password locked allows guessing at that password
        offline, so it leaves the server only here, never to a session alone. A
        wrong proof counts towards the account's lock like a failed sign-in, and a
        locked account is refused. A right one clears no failures: it says nothing
        about the present password.

        Raises :class:`AuthError`, or :class:`FormerChatsGoneError` when the account
        has no such key.
        """
        current = now or datetime.now(UTC)
        try:
            with self._pool.connection() as conn:
                row = conn.execute(
                    "SELECT k.auth_hash, k.pepper_version, k.locked_data_key, c.locked_until "
                    "FROM former_data_keys k "
                    "LEFT JOIN password_credentials c ON c.user_id = k.user_id "
                    "WHERE k.id = %s AND k.user_id = %s",
                    (key_id, user_id),
                ).fetchone()
        except psycopg.Error as exc:
            raise database_error("Failed to read the former password", exc) from None
        if row is None:
            raise FormerChatsGoneError("These chats are no longer set aside.")
        if row[3] is not None and current < row[3]:
            raise AuthError("Account is locked.")
        pepper = self._peppers().by_version.get(int(row[1]))
        if pepper is None:
            # Not the person's mistake, so it does not count towards a lock.
            logger.error(
                "user_id=%d cannot open old chats: pepper version %d is missing", user_id, row[1]
            )
            raise AuthError("The old password was refused.")
        if not verify_auth_hash(bytes(row[0]), auth_proof, pepper):
            self._record_failure(user_id, current)
            raise AuthError("The old password was refused.")
        locked_data_key = self._open_copy(bytes(row[2]), user_id)
        audit_log("former_key_opened", detail=f"user_id={user_id}")
        return locked_data_key

    def _move_to_current_pepper(
        self, user_id: int, stored_hash: bytes, auth_proof: bytes, peppers: Peppers
    ) -> None:
        """Store the hash of a password that was just proven under the newest pepper (D61).

        Only over the hash it was proven against, so it never undoes a password
        change that happened in between.
        """
        try:
            with self._pool.connection() as conn:
                conn.execute(
                    "UPDATE password_credentials SET auth_hash = %s, pepper_version = %s "
                    "WHERE user_id = %s AND auth_hash = %s",
                    (
                        derive_auth_hash(auth_proof, peppers.current),
                        peppers.current_version,
                        user_id,
                        stored_hash,
                    ),
                )
        except psycopg.Error as exc:
            raise database_error("Failed to renew the password hash", exc) from None
        audit_log(
            "pepper_rehash", detail=f"user_id={user_id} pepper_version={peppers.current_version}"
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
        replaces: bytes,
    ) -> bool:
        """Replace the vault, if it is still the one the browser changed.

        *replaces* is that vault's nonce. A vault stays open for as long as the
        session, in several tabs and browsers at once, so without this check one
        of them would write back an old copy and drop another's keys. ``False``
        when the vault has changed since, or the account is gone.
        """
        try:
            with self._pool.connection() as conn:
                updated = (
                    conn.execute(
                        "UPDATE users SET ciphertext_vault = %s "
                        "WHERE id = %s AND substring(ciphertext_vault FROM 2 FOR 12) = %s",
                        (ciphertext_vault, user_id, replaces),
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
        locked_data_key: bytes,
        replaces: bytes,
        kdf_algo: str,
        pbkdf2_iterations: int,
    ) -> bool:
        """Replace the password: ``salt_m``, ``auth_hash`` and its copy of the data key.

        The vault stays as it is, because the data key does (D11). One
        statement writes all of them, so a partial update cannot lock the
        user out. Every session of the account ends in the same transaction
        (D2), and with it every browser's copy of the data key (D8); the
        caller opens a new one for this browser.

        *replaces* is the locked copy that came with the old password's proof.
        ``False`` when it is no longer the stored one: the account was
        recovered or its password changed in the meantime.

        ``kdf_algo`` is forward-only — the route layer enforces that
        the new algorithm sorts ``>=`` the current one (or is the same).
        """
        if len(salt_m) != SALT_BYTES:
            raise ValueError(f"salt_m must be {SALT_BYTES} bytes; got {len(salt_m)}.")

        peppers = self._peppers()
        try:
            with self._pool.connection() as conn:
                row = conn.execute(
                    "SELECT locked_data_key FROM password_credentials WHERE user_id = %s "
                    "FOR UPDATE",
                    (user_id,),
                ).fetchone()
                updated = row is not None and secure_compare(
                    self._open_copy(bytes(row[0]), user_id), replaces
                )
                if updated:
                    conn.execute(
                        "UPDATE password_credentials SET salt_m = %s, auth_hash = %s, "
                        "pepper_version = %s, locked_data_key = %s, "
                        "kdf_algo = %s, pbkdf2_iterations = %s WHERE user_id = %s",
                        (
                            salt_m,
                            derive_auth_hash(auth_proof, peppers.current),
                            peppers.current_version,
                            self._seal_copy(locked_data_key, user_id),
                            kdf_algo,
                            pbkdf2_iterations,
                            user_id,
                        ),
                    )
                    end_sessions_of(conn, user_id)
        except psycopg.Error as exc:
            raise database_error("Failed to update password", exc) from None
        if updated:
            audit_log("password_change", detail=f"user_id={user_id}")
        return updated

    # ------------------------------------------------------------------
    # Vault read (a page load, and a browser whose copy is out of date)
    # ------------------------------------------------------------------

    def fetch_vault(self, user_id: int) -> bytes | None:
        """The encrypted vault of a signed-in account.

        Never the locked copy of the data key: with that, whoever holds a
        stolen session could guess at the password offline. It leaves the
        server only after a password proof (:meth:`verify_login`).
        ``None`` for an unknown id or an account without a vault.
        """
        try:
            with self._pool.connection() as conn:
                row = conn.execute(
                    "SELECT ciphertext_vault FROM users WHERE id = %s", (user_id,)
                ).fetchone()
        except psycopg.Error as exc:
            raise database_error("Failed to read vault", exc) from None
        return None if row is None or row[0] is None else bytes(row[0])

    def store_escrow_copy(self, user_id: int, escrow_data_key: bytes) -> None:
        """Keep the copy of the data key that only the organisation can open (D61).

        The caller has checked that the organisation-recoverable mode is on and
        that the copy was made for the organisation's current key.
        """
        try:
            with self._pool.connection() as conn:
                conn.execute(
                    "UPDATE users SET escrow_data_key = %s WHERE id = %s",
                    (escrow_data_key, user_id),
                )
        except psycopg.Error as exc:
            raise database_error("Failed to store the recovery copy", exc) from None
        audit_log("escrow_copy_stored", detail=f"user_id={user_id}")

    def __repr__(self) -> str:
        return "UserStore()"
