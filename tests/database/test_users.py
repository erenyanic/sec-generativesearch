"""Tests for :mod:`sec_generative_search.database.users` on PostgreSQL (WI-1.4).

Coverage:

- Migration ``0002``'s ``users`` table holds no EDGAR identity column.
- :class:`UserStore` refuses construction when ``users`` is non-empty
  and the pepper is unset (the load-bearing pepper-required-at-runtime
  contract).
- CRUD round-trips: enrolment → login → vault read/write → password
  change → delete.
- Lockout state machine: 10 consecutive failures inside a sliding
  window soft-locks the row; admin unlock clears.
- One-time links, roles, the first admin, the last admin and recovery
  (WI-2.1).
- Concurrent failed logins on separate connections never lose a count.
- Audit-log discipline: no auth_proof / ciphertext / IV / salt appears
  in any audit line; the username is masked.

The tests need a throwaway PostgreSQL server (``app_pool``) and skip
without one.
"""

from __future__ import annotations

import dataclasses
import logging
import shutil
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path

import psycopg
import pytest

from sec_generative_search.config.settings import ApiSettings, DatabaseSettings
from sec_generative_search.core.envelope import ColumnKeyRing, FileMasterKey, new_data_key
from sec_generative_search.core.exceptions import (
    AccountDisabledError,
    AccountExistsError,
    AccountNotFoundError,
    AdminExistsError,
    AuthError,
    ColumnEncryptionError,
    ConfigurationError,
    DatabaseError,
    EnrolmentTokenError,
    LastAdminError,
)
from sec_generative_search.core.logging import configure_logging
from sec_generative_search.core.user_auth import (
    AUTH_HASH_BYTES,
    DEFAULT_ENROLMENT_TTL_SECONDS,
    INVITATION_TTL_SECONDS,
    SALT_BYTES,
    AccountRole,
    derive_auth_hash,
    verify_enrolment_token,
)
from sec_generative_search.database.metadata import MetadataRegistry
from sec_generative_search.database.migrate import run_migrations
from sec_generative_search.database.postgres import PostgresPool, open_pool
from sec_generative_search.database.rate_counters import (
    LOGIN_BUCKET,
    RateCounterStore,
    Subject,
)
from sec_generative_search.database.sessions import SessionStore
from sec_generative_search.database.users import (
    DEFAULT_LOCKOUT_THRESHOLD,
    DEFAULT_LOCKOUT_WINDOW_MINUTES,
    UserStore,
)
from tests.conftest import (
    KEY_RING,
    LOCKED_KEY,
    PostgresDatabase,
    enrol_account,
    use_link,
    vault_blob,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

pytestmark = pytest.mark.decision("D001", "D006", "D126")


_PEPPER = "pepper-not-a-secret"


@pytest.fixture
def db_settings() -> DatabaseSettings:
    return DatabaseSettings(persist_provider_credentials=True)


@pytest.fixture
def api_settings_with_pepper() -> ApiSettings:
    return ApiSettings(auth_pepper=_PEPPER)


@pytest.fixture
def api_settings_without_pepper() -> ApiSettings:
    return ApiSettings()


@pytest.fixture
def registry(app_pool: PostgresPool, empty_tables: PostgresDatabase) -> MetadataRegistry:
    """The registry on the module's database, its tables emptied for the test."""
    return MetadataRegistry(app_pool)


@pytest.fixture
def user_store(
    registry: MetadataRegistry,
    api_settings_with_pepper: ApiSettings,
    db_settings: DatabaseSettings,
) -> UserStore:
    return UserStore(
        registry,
        key_ring=KEY_RING,
        api_settings=api_settings_with_pepper,
        db_settings=db_settings,
    )


@pytest.fixture
def audit_caplog(
    caplog: pytest.LogCaptureFixture,
) -> Iterator[pytest.LogCaptureFixture]:
    """Capture package-level audit-log records.

    The package logger propagates=False by default; toggle it temporarily
    so caplog (which attaches to root) sees the records.  ``configure_logging``
    is forced first so the lazy reconfigure inside ``get_logger`` cannot flip
    ``propagate`` back to ``False`` mid-test (see
    ``tests/core/test_credentials.py::audit_caplog`` for the full rationale).
    """
    configure_logging()
    pkg_logger = logging.getLogger("sec_generative_search")
    previous = pkg_logger.propagate
    pkg_logger.propagate = True
    caplog.set_level(logging.WARNING, logger="sec_generative_search.security.audit")
    try:
        yield caplog
    finally:
        pkg_logger.propagate = previous


_seed_user = enrol_account


# ---------------------------------------------------------------------------
# The users table (migration 0002)
# ---------------------------------------------------------------------------


class TestMigrationV3:
    @pytest.mark.security
    @pytest.mark.decision("D126")
    def test_users_table_has_no_edgar_columns(self, migrated_database: PostgresDatabase) -> None:
        """The EDGAR identity lives inside the encrypted vault only: no column
        could leak it through a query, a log or a backup."""
        with migrated_database.connect(migrated_database.owner) as conn:
            columns = {
                row[0]
                for row in conn.execute(
                    "SELECT column_name FROM information_schema.columns "
                    "WHERE table_schema = 'public' AND table_name = 'users'"
                ).fetchall()
            }
        assert "ciphertext_vault" in columns
        assert not {c for c in columns if "edgar" in c or "email" in c or c == "name"}


# ---------------------------------------------------------------------------
# Construction guards
# ---------------------------------------------------------------------------


class TestConstructionGuards:
    @pytest.mark.security
    def test_refuses_when_users_non_empty_and_pepper_missing(
        self,
        registry: MetadataRegistry,
        api_settings_with_pepper: ApiSettings,
        api_settings_without_pepper: ApiSettings,
        db_settings: DatabaseSettings,
    ) -> None:
        """The load-bearing pepper-required-at-runtime contract.

        An operator who deploys with a pepper, enrols a user, then
        removes the pepper from env on a restart must hit the refusal
        at lifespan startup — not silently HMAC under the empty string.
        """
        # Seed a row with the pepper present so the auth_hash is valid.
        store = UserStore(
            registry,
            key_ring=KEY_RING,
            api_settings=api_settings_with_pepper,
            db_settings=db_settings,
        )
        _seed_user(store)
        # Now re-construct without a pepper.  Must refuse.
        with pytest.raises(ConfigurationError, match="API_AUTH_PEPPER"):
            UserStore(
                registry,
                key_ring=KEY_RING,
                api_settings=api_settings_without_pepper,
                db_settings=db_settings,
            )

    def test_accepts_when_users_empty_and_pepper_missing(
        self,
        registry: MetadataRegistry,
        api_settings_without_pepper: ApiSettings,
        db_settings: DatabaseSettings,
    ) -> None:
        """Greenfield deployments (no users yet) may run without a pepper.

        Forcing the pepper into ``.env`` from day one would be a
        first-run-experience regression for Scenario A operators who
        never enrol a user.
        """
        store = UserStore(
            registry,
            key_ring=KEY_RING,
            api_settings=api_settings_without_pepper,
            db_settings=db_settings,
        )
        assert store.count() == 0


# ---------------------------------------------------------------------------
# CRUD round-trips
# ---------------------------------------------------------------------------


class TestEnrolment:
    def test_create_user_returns_id(self, user_store: UserStore) -> None:
        user_id = _seed_user(user_store)
        assert isinstance(user_id, int) and user_id > 0
        assert user_store.count() == 1

    def test_create_user_persists_record(self, user_store: UserStore) -> None:
        _seed_user(user_store)
        record = user_store.get_by_username("alice")
        assert record is not None
        assert record.username == "alice"
        assert record.role is AccountRole.USER
        credential = user_store.get_password_credential(record.id)
        assert credential is not None
        assert credential.salt_m == b"s" * SALT_BYTES
        assert credential.kdf_algo == "pbkdf2-sha256"
        assert credential.pbkdf2_iterations == 600_000
        assert credential.failed_login_count == 0
        assert credential.locked_until is None

    @pytest.mark.security
    def test_create_user_rejects_wrong_salt_length(
        self,
        user_store: UserStore,
    ) -> None:
        with pytest.raises(ValueError, match="salt_m"):
            use_link(user_store, user_store.invite("alice", AccountRole.USER), salt_m=b"too-short")


class TestLogin:
    @pytest.mark.security
    def test_successful_login_returns_payload(
        self,
        user_store: UserStore,
    ) -> None:
        proof = b"p" * 32
        user_id = _seed_user(user_store, auth_proof=proof)
        payload = user_store.verify_login("alice", proof)
        assert payload.user_id == user_id
        assert payload.ciphertext_vault == vault_blob(b"ct-initial")
        assert payload.locked_data_key == LOCKED_KEY

    @pytest.mark.security
    def test_wrong_proof_raises_auth_error(self, user_store: UserStore) -> None:
        _seed_user(user_store, auth_proof=b"p" * 32)
        with pytest.raises(AuthError):
            user_store.verify_login("alice", b"q" * 32)

    @pytest.mark.security
    def test_unknown_user_raises_auth_error(self, user_store: UserStore) -> None:
        """No-such-user must raise the SAME exception shape as wrong-proof —
        username enumeration via response distinguishability is forbidden."""
        with pytest.raises(AuthError):
            user_store.verify_login("nobody", b"p" * 32)

    @pytest.mark.security
    def test_successful_login_clears_failure_count(
        self,
        user_store: UserStore,
    ) -> None:
        proof = b"p" * 32
        user_id = _seed_user(user_store, auth_proof=proof)
        # Two failures, then a success.
        for _ in range(2):
            with pytest.raises(AuthError):
                user_store.verify_login("alice", b"wrong-proof-bytes-xxxxxxxxxxxxxx")
        record = user_store.get_password_credential(user_id)
        assert record is not None
        assert record.failed_login_count == 2
        # Success clears the count.
        user_store.verify_login("alice", proof)
        record = user_store.get_password_credential(user_id)
        assert record is not None
        assert record.failed_login_count == 0


class TestLockoutStateMachine:
    @pytest.mark.security
    def test_threshold_failures_lock_account(self, user_store: UserStore) -> None:
        proof = b"p" * 32
        _seed_user(user_store, auth_proof=proof)
        for _ in range(DEFAULT_LOCKOUT_THRESHOLD):
            with pytest.raises(AuthError):
                user_store.verify_login("alice", b"wrong-proof-bytes-xxxxxxxxxxxxxx")
        user = user_store.get_by_username("alice")
        assert user is not None
        record = user_store.get_password_credential(user.id)
        assert record is not None
        assert record.failed_login_count == DEFAULT_LOCKOUT_THRESHOLD
        assert record.locked_until is not None

    @pytest.mark.security
    def test_locked_account_rejects_correct_proof(
        self,
        user_store: UserStore,
    ) -> None:
        """A locked account is locked — even the right password loses.
        Prevents the lockout from acting as a side-channel oracle that
        leaks 'you got the password right but tried again too late'.
        """
        proof = b"p" * 32
        _seed_user(user_store, auth_proof=proof)
        for _ in range(DEFAULT_LOCKOUT_THRESHOLD):
            with pytest.raises(AuthError):
                user_store.verify_login("alice", b"wrong-proof-bytes-xxxxxxxxxxxxxx")
        with pytest.raises(AuthError, match="locked"):
            user_store.verify_login("alice", proof)

    @pytest.mark.security
    def test_lockout_expires_after_window(self, user_store: UserStore) -> None:
        """The lockout is a *soft* lock — past the window, the lookup
        no longer raises 'locked'. A subsequent failed attempt rewrites
        the row, so this also confirms the operator's path back to
        normal does not require admin intervention.
        """
        proof = b"p" * 32
        _seed_user(user_store, auth_proof=proof)
        past = datetime.now(UTC) - timedelta(minutes=DEFAULT_LOCKOUT_WINDOW_MINUTES + 1)
        # Hand-roll the lock state into the past via the public surface
        # (record_failure with a past clock).  We use _record_failure
        # directly so the test does not need to wait 15 minutes.
        user_id = user_store.get_by_username("alice").id  # type: ignore[union-attr]
        for _ in range(DEFAULT_LOCKOUT_THRESHOLD):
            user_store._record_failure(user_id, past)
        # Lock should now be in the past — login proceeds.
        payload = user_store.verify_login("alice", proof)
        assert payload.user_id == user_id

    @pytest.mark.security
    @pytest.mark.decision("D4")
    def test_only_failures_within_the_window_count(self, user_store: UserStore) -> None:
        """One mistake a day never locks an account; it used to on the tenth (G-1.8 a)."""
        user_id = _seed_user(user_store)
        now = datetime.now(UTC)

        def state() -> tuple[int, str | None]:
            record = user_store.get_password_credential(user_id)
            assert record is not None
            return record.failed_login_count, record.locked_until

        for day in range(3 * DEFAULT_LOCKOUT_THRESHOLD, 0, -1):
            user_store._record_failure(user_id, now - timedelta(days=day))
        assert state() == (1, None)
        # The window slides: failures on both sides of its end are one burst.
        user_store.unlock(user_id)
        for minute in (0, 14, 14, 14, 14, 16, 16, 16, 16, 16):
            user_store._record_failure(user_id, now + timedelta(minutes=minute))
        assert state() == (9, None), "the first one has slid out"
        last = now + timedelta(minutes=16)
        user_store._record_failure(user_id, last)
        count, locked_until = state()
        assert count == DEFAULT_LOCKOUT_THRESHOLD and locked_until is not None
        assert datetime.fromisoformat(locked_until) == last + timedelta(
            minutes=DEFAULT_LOCKOUT_WINDOW_MINUTES
        )

    @pytest.mark.security
    @pytest.mark.decision("D4")
    def test_after_a_lock_one_mistake_does_not_lock_again(self, user_store: UserStore) -> None:
        user_id = _seed_user(user_store)
        ended = datetime.now(UTC) - timedelta(minutes=DEFAULT_LOCKOUT_WINDOW_MINUTES, seconds=1)
        for _ in range(DEFAULT_LOCKOUT_THRESHOLD):
            user_store._record_failure(user_id, ended)
        with pytest.raises(AuthError, match="refused"):
            user_store.verify_login("alice", b"wrong-proof-bytes-xxxxxxxxxxxxxx")
        record = user_store.get_password_credential(user_id)
        assert record is not None and record.locked_until is None

    @pytest.mark.security
    def test_admin_unlock_clears_state(self, user_store: UserStore) -> None:
        proof = b"p" * 32
        user_id = _seed_user(user_store, auth_proof=proof)
        for _ in range(DEFAULT_LOCKOUT_THRESHOLD):
            with pytest.raises(AuthError):
                user_store.verify_login("alice", b"wrong-proof-bytes-xxxxxxxxxxxxxx")
        assert user_store.unlock(user_id) is True
        record = user_store.get_password_credential(user_id)
        assert record is not None
        assert record.failed_login_count == 0
        assert record.locked_until is None
        # Now the correct proof works again.
        user_store.verify_login("alice", proof)

    def test_unlock_nonexistent_user_returns_false(self, user_store: UserStore) -> None:
        assert user_store.unlock(99999) is False

    @pytest.mark.security
    @pytest.mark.decision("D126")
    def test_concurrent_failures_never_lose_a_count(self, user_store: UserStore) -> None:
        """Failed logins on separate pooled connections at once all count: the
        counter is one atomic UPDATE, so a burst cannot slip under the lock."""
        user_id = _seed_user(user_store)
        start = threading.Barrier(4)
        errors: list[BaseException] = []

        def fail_five_times() -> None:
            try:
                start.wait()
                for _ in range(5):
                    user_store._record_failure(user_id, datetime.now(UTC))
            except BaseException as exc:  # reported by the assertion below
                errors.append(exc)

        threads = [threading.Thread(target=fail_five_times) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)
        assert errors == []
        record = user_store.get_password_credential(user_id)
        assert record is not None
        assert record.failed_login_count == 20
        assert record.locked_until is not None


class TestVaultMutation:
    @pytest.mark.security
    def test_update_vault_replaces_blob_and_iv(self, user_store: UserStore) -> None:
        user_id = _seed_user(user_store)
        updated = vault_blob(b"updated-ciphertext", nonce=b"j" * 12)
        assert user_store.update_vault(user_id, ciphertext_vault=updated, replaces=b"i" * 12)
        assert user_store.fetch_vault(user_id) == updated

    @pytest.mark.security
    @pytest.mark.decision("D8")
    def test_an_older_copy_never_overwrites_a_newer_vault(self, user_store: UserStore) -> None:
        """Two tabs changed the vault they both read: the second one is told, not obeyed."""
        user_id = _seed_user(user_store)
        first, second = (vault_blob(x, nonce=x * 12) for x in (b"1", b"2"))
        assert user_store.update_vault(user_id, ciphertext_vault=first, replaces=b"i" * 12)
        assert not user_store.update_vault(user_id, ciphertext_vault=second, replaces=b"i" * 12)
        assert user_store.fetch_vault(user_id) == first
        assert user_store.update_vault(user_id, ciphertext_vault=second, replaces=b"1" * 12)

    @pytest.mark.security
    @pytest.mark.decision("D11")
    def test_a_write_that_overlaps_a_recovery_changes_nothing(self, user_store: UserStore) -> None:
        """The recovered account has a new data key: what the old one locked must not land."""
        user_id = _seed_user(user_store)
        with user_store._pool.connection() as conn:
            conn.execute("UPDATE users SET escrow_data_key = %s", (b"\x01" + b"e" * 416,))
        proven = user_store.verify_login("alice", b"a" * 32)
        new = {
            "ciphertext_vault": vault_blob(b"", b"r" * 12),
            "locked_data_key": b"\x01" + b"r" * 60,
        }
        user_store.complete_enrolment(
            verify_enrolment_token(user_store.recover("alice").token, _PEPPER),
            salt_m=b"r" * SALT_BYTES,
            auth_proof=b"r" * 32,
            kdf_algo="pbkdf2-sha256",
            pbkdf2_iterations=600_000,
            **new,
        )
        assert not user_store.update_vault(
            user_id, ciphertext_vault=vault_blob(b"old"), replaces=b"i" * 12
        )
        assert not user_store.update_password(
            user_id,
            salt_m=b"t" * SALT_BYTES,
            auth_proof=b"n" * 32,
            locked_data_key=b"\x01" + b"o" * 60,
            replaces=proven.locked_data_key,
            kdf_algo="pbkdf2-sha256",
            pbkdf2_iterations=600_000,
        )
        payload = user_store.verify_login("alice", b"r" * 32)
        assert payload.ciphertext_vault == new["ciphertext_vault"]
        assert payload.locked_data_key == new["locked_data_key"]
        with user_store._pool.connection() as conn:
            assert conn.execute("SELECT escrow_data_key FROM users").fetchone() == (None,)

    def test_update_vault_unknown_user_returns_false(self, user_store: UserStore) -> None:
        blob = vault_blob(b"x")
        assert user_store.update_vault(99999, ciphertext_vault=blob, replaces=b"i" * 12) is False

    @pytest.mark.security
    def test_password_change_atomic(self, user_store: UserStore) -> None:
        proof_old = b"old" + b"x" * 29
        proof_new = b"new" + b"y" * 29
        user_id = _seed_user(user_store, auth_proof=proof_old)
        # Old password validates.
        vault = user_store.verify_login("alice", proof_old).ciphertext_vault
        # Change password.
        relocked = b"\x01" + b"n" * 60
        ok = user_store.update_password(
            user_id,
            salt_m=b"t" * SALT_BYTES,
            auth_proof=proof_new,
            locked_data_key=relocked,
            replaces=LOCKED_KEY,
            kdf_algo="pbkdf2-sha256",
            pbkdf2_iterations=700_000,
        )
        assert ok is True
        # Old password no longer works.
        with pytest.raises(AuthError):
            user_store.verify_login("alice", proof_old)
        # New password works, its copy of the data key came with it, and the vault,
        # whose key did not change, was not touched (D11).
        payload = user_store.verify_login("alice", proof_new)
        assert payload.locked_data_key == relocked
        assert payload.ciphertext_vault == vault


class TestDeletion:
    def test_delete_user_returns_true(self, user_store: UserStore) -> None:
        user_id = _seed_user(user_store)
        assert user_store.delete_user(user_id) is True
        assert user_store.get_by_id(user_id) is None

    def test_delete_unknown_returns_false(self, user_store: UserStore) -> None:
        assert user_store.delete_user(99999) is False


class TestAuthHashOnTheWire:
    @pytest.mark.security
    def test_stored_hash_is_pepper_dependent(
        self,
        registry: MetadataRegistry,
        db_settings: DatabaseSettings,
    ) -> None:
        """A stolen ``users`` row remains opaque without the pepper —
        even with the auth_hash, an attacker cannot validate any guessed
        password without recovering the pepper too.
        """
        store_a = UserStore(
            registry,
            key_ring=KEY_RING,
            api_settings=ApiSettings(auth_pepper="pepper-one"),
            db_settings=db_settings,
        )
        proof = b"p" * 32
        _seed_user(store_a, auth_proof=proof)
        # Validation under a different pepper must fail.
        store_b = UserStore(
            registry,
            key_ring=KEY_RING,
            api_settings=ApiSettings(auth_pepper="pepper-two"),
            db_settings=db_settings,
        )
        with pytest.raises(AuthError):
            store_b.verify_login("alice", proof)

    @pytest.mark.security
    def test_stored_hash_length_matches_constant(
        self,
        registry: MetadataRegistry,
        api_settings_with_pepper: ApiSettings,
        db_settings: DatabaseSettings,
    ) -> None:
        store = UserStore(
            registry,
            key_ring=KEY_RING,
            api_settings=api_settings_with_pepper,
            db_settings=db_settings,
        )
        proof = b"p" * 32
        user_id = _seed_user(store, auth_proof=proof)
        with registry.pool.connection() as conn:
            row = conn.execute(
                "SELECT auth_hash FROM password_credentials WHERE user_id = %s", (user_id,)
            ).fetchone()
        assert row is not None
        assert len(bytes(row[0])) == AUTH_HASH_BYTES


# ---------------------------------------------------------------------------
# Audit-log discipline
# ---------------------------------------------------------------------------


@pytest.mark.security
class TestAuditDiscipline:
    def test_create_user_audit_redacts_auth_proof(
        self,
        user_store: UserStore,
        audit_caplog: pytest.LogCaptureFixture,
    ) -> None:
        proof = b"super-secret-auth-proof-32bytes!"
        _seed_user(user_store, auth_proof=proof)
        for record in audit_caplog.records:
            assert "super-secret-auth-proof" not in record.getMessage()

    def test_login_audit_does_not_leak_proof(
        self,
        user_store: UserStore,
        audit_caplog: pytest.LogCaptureFixture,
    ) -> None:
        proof = b"super-secret-auth-proof-32bytes!"
        _seed_user(user_store, auth_proof=proof)
        user_store.verify_login("alice", proof)
        # ALSO check the auth_hash bytes don't appear (the column is in
        # the DB but should never reach a log).
        stored_hash = derive_auth_hash(proof, _PEPPER)
        for record in audit_caplog.records:
            msg = record.getMessage()
            assert "super-secret-auth-proof" not in msg
            assert stored_hash.hex() not in msg


# ---------------------------------------------------------------------------
# One-time links, roles and the first admin (D1, D11; WI-2.1)
# ---------------------------------------------------------------------------

_ADMIN = AccountRole.ADMIN
_USER = AccountRole.USER


def _at_once(*actions: Callable[[], object]) -> list[object]:
    """Run every action on its own thread at the same moment; a raise is a result."""
    barrier = threading.Barrier(len(actions))
    results: list[object] = [None] * len(actions)

    def run(index: int, action: Callable[[], object]) -> None:
        barrier.wait()
        try:
            results[index] = action()
        except Exception as exc:
            results[index] = exc

    threads = [threading.Thread(target=run, args=item) for item in enumerate(actions)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert not any(thread.is_alive() for thread in threads)
    return results


def _roles(store: UserStore, *user_ids: int) -> list[AccountRole | None]:
    records = [store.get_by_id(user_id) for user_id in user_ids]
    return [None if record is None else record.role for record in records]


@pytest.mark.security
@pytest.mark.decision("D1")
class TestOneTimeLinks:
    @pytest.mark.parametrize("role", list(AccountRole))
    def test_the_account_gets_the_role_it_was_invited_with(
        self, user_store: UserStore, role: AccountRole
    ) -> None:
        assert _roles(user_store, enrol_account(user_store, role=role)) == [role]

    def test_a_used_link_never_works_again(self, user_store: UserStore) -> None:
        """Not even once the account is gone: a deleted person cannot come back."""
        link = user_store.invite("alice", _USER)
        user_id = use_link(user_store, link)
        user_store.verify_login("alice", b"a" * 32)
        with pytest.raises(EnrolmentTokenError):
            use_link(user_store, link)
        assert user_store.delete_user(user_id) is True
        with pytest.raises(EnrolmentTokenError):
            use_link(user_store, link)
        assert user_store.count() == 0

    def test_a_link_used_twice_at_once_makes_one_account(self, user_store: UserStore) -> None:
        link = user_store.invite("alice", _USER)
        results = _at_once(*[lambda: use_link(user_store, link)] * 4)
        assert sum(isinstance(r, int) for r in results) == 1, results
        assert sum(isinstance(r, EnrolmentTokenError) for r in results) == 3, results

    @pytest.mark.parametrize("old_role", [_ADMIN, _USER])
    def test_a_new_link_replaces_the_old_one(
        self, user_store: UserStore, old_role: AccountRole
    ) -> None:
        # With the same role only the nonce tells the two links apart.
        old = user_store.invite("alice", old_role)
        new = user_store.invite("alice", _USER)
        with pytest.raises(EnrolmentTokenError):
            use_link(user_store, old)
        assert _roles(user_store, use_link(user_store, new)) == [_USER]

    def test_the_link_and_the_record_must_name_the_same_role(self, user_store: UserStore) -> None:
        link = user_store.invite("alice", _USER)
        payload = verify_enrolment_token(link.token, _PEPPER)
        with pytest.raises(EnrolmentTokenError):
            user_store.complete_enrolment(
                dataclasses.replace(payload, role=_ADMIN),
                salt_m=b"s" * SALT_BYTES,
                auth_proof=b"a" * 32,
                ciphertext_vault=vault_blob(b"ct"),
                locked_data_key=LOCKED_KEY,
                kdf_algo="pbkdf2-sha256",
                pbkdf2_iterations=600_000,
            )
        assert user_store.count() == 0

    def test_the_record_expires_with_the_link(
        self, user_store: UserStore, registry: MetadataRegistry
    ) -> None:
        link = user_store.invite("alice", _USER)
        with registry.pool.connection() as conn:
            conn.execute("UPDATE pending_accounts SET expires_at = now() - interval '1 second'")
        with pytest.raises(EnrolmentTokenError):
            use_link(user_store, link)
        # The next invitation clears it: an unused username does not linger.
        user_store.invite("bob", _USER)
        with registry.pool.connection() as conn:
            rows = conn.execute("SELECT username FROM pending_accounts").fetchall()
        assert rows == [("bob",)]

    def test_an_invitation_lasts_72_hours_and_a_server_command_link_30_minutes(
        self, user_store: UserStore, registry: MetadataRegistry
    ) -> None:
        assert (INVITATION_TTL_SECONDS, DEFAULT_ENROLMENT_TTL_SECONDS) == (259_200, 1_800)
        enrol_account(user_store)
        for link, lifetime in (
            (user_store.invite("bob", _ADMIN), INVITATION_TTL_SECONDS),
            (user_store.invite_first_admin("root"), DEFAULT_ENROLMENT_TTL_SECONDS),
            (user_store.recover("alice"), DEFAULT_ENROLMENT_TTL_SECONDS),
        ):
            left = link.expires_at - datetime.now(UTC).timestamp()
            assert lifetime - 60 < left <= lifetime, link.username
            # The signed link and its record end together.
            with registry.pool.connection() as conn:
                row = conn.execute(
                    "SELECT expires_at FROM pending_accounts WHERE username = %s",
                    (link.username,),
                ).fetchone()
            assert row is not None and row[0].timestamp() == link.expires_at

    def test_an_enrolled_username_cannot_be_invited(self, user_store: UserStore) -> None:
        enrol_account(user_store)
        with pytest.raises(AccountExistsError):
            user_store.invite("alice", _ADMIN)

    def test_no_link_reaches_a_log_or_a_repr(
        self, user_store: UserStore, audit_caplog: pytest.LogCaptureFixture
    ) -> None:
        links = [user_store.invite_first_admin("rootadmin"), user_store.invite("alice", _USER)]
        for link in links:
            use_link(user_store, link)
        links.append(user_store.recover("alice"))
        text = "\n".join(r.getMessage() for r in audit_caplog.records) + repr(links)
        assert "first_admin_link_minted" in text and "account_recovery_link_minted" in text
        for link in links:
            nonce = verify_enrolment_token(link.token, _PEPPER).nonce
            assert not [part for part in (*link.token.split(".")[1:], nonce) if part in text]


@pytest.mark.security
@pytest.mark.decision("D1")
class TestFirstAdmin:
    def test_it_makes_an_admin_and_refuses_a_second_time(self, user_store: UserStore) -> None:
        user_id = use_link(user_store, user_store.invite_first_admin("root"))
        assert _roles(user_store, user_id) == [_ADMIN]
        with pytest.raises(AdminExistsError):
            user_store.invite_first_admin("second")

    def test_an_ordinary_user_does_not_block_it(self, user_store: UserStore) -> None:
        enrol_account(user_store)
        user_store.invite_first_admin("root")
        with pytest.raises(AccountExistsError):
            user_store.invite_first_admin("alice")

    def test_only_the_newest_first_admin_link_works(self, user_store: UserStore) -> None:
        old = user_store.invite_first_admin("root")
        new = user_store.invite_first_admin("other")
        with pytest.raises(EnrolmentTokenError):
            use_link(user_store, old)
        use_link(user_store, new)

    def test_an_unused_link_dies_when_another_admin_appears(self, user_store: UserStore) -> None:
        link = user_store.invite_first_admin("root")
        enrol_account(user_store, role=_ADMIN)
        with pytest.raises(EnrolmentTokenError):
            use_link(user_store, link)
        assert user_store.count() == 1

    def test_two_commands_at_once_leave_one_link(
        self, user_store: UserStore, registry: MetadataRegistry
    ) -> None:
        results = _at_once(
            lambda: user_store.invite_first_admin("one"),
            lambda: user_store.invite_first_admin("two"),
        )
        assert not [r for r in results if isinstance(r, Exception)], results
        with registry.pool.connection() as conn:
            rows = conn.execute("SELECT purpose FROM pending_accounts").fetchall()
        assert rows == [("first_admin",)]


@pytest.mark.security
@pytest.mark.decision("D1")
class TestLastAdmin:
    def test_it_is_neither_demoted_nor_deleted(self, user_store: UserStore) -> None:
        admin = enrol_account(user_store, username="root", role=_ADMIN)
        enrol_account(user_store)
        with pytest.raises(LastAdminError):
            user_store.set_role(admin, _USER)
        with pytest.raises(LastAdminError):
            user_store.delete_user(admin)
        assert _roles(user_store, admin) == [_ADMIN]
        user_store.verify_login("root", b"a" * 32)

    def test_a_promoted_user_lets_the_first_admin_go(self, user_store: UserStore) -> None:
        admin = enrol_account(user_store, username="root", role=_ADMIN)
        user = enrol_account(user_store)
        assert user_store.set_role(user, _ADMIN) is True
        assert user_store.set_role(admin, _USER) is True
        assert _roles(user_store, admin, user) == [_USER, _ADMIN]
        assert user_store.delete_user(admin) is True

    def test_changing_a_user_or_nobody_needs_no_second_admin(self, user_store: UserStore) -> None:
        admin = enrol_account(user_store, username="root", role=_ADMIN)
        user = enrol_account(user_store)
        assert user_store.set_role(admin, _ADMIN) is True
        assert user_store.set_role(user, _USER) is True
        assert user_store.set_role(99999, _USER) is False
        assert user_store.delete_user(user) is True

    @pytest.mark.parametrize("change", ["demote", "delete", "disable", "one of each"])
    def test_two_admins_cannot_remove_each_other_at_once(
        self, user_store: UserStore, change: str
    ) -> None:
        first = enrol_account(user_store, username="one", role=_ADMIN)
        second = enrol_account(user_store, username="two", role=_ADMIN)
        demote = [lambda i=i: user_store.set_role(i, _USER) for i in (first, second)]
        delete = [lambda i=i: user_store.delete_user(i) for i in (first, second)]
        disable = [lambda i=i: user_store.disable(i) for i in (first, second)]
        actions = {
            "demote": demote,
            "delete": delete,
            "disable": disable,
            "one of each": [disable[0], delete[1]],
        }
        results = _at_once(*actions[change])
        assert sum(r is True for r in results) == 1, results
        assert sum(isinstance(r, LastAdminError) for r in results) == 1, results
        in_use = [a for a in user_store.list_accounts() if a.disabled_at is None]
        assert [a.role for a in in_use].count(_ADMIN) == 1


@pytest.mark.security
@pytest.mark.decision("D65", "D2")
class TestDisable:
    """What it means for a signed-in browser is in ``tests/api/test_offboarding.py``."""

    def test_it_keeps_everything_and_only_closes_the_door(
        self, user_store: UserStore, registry: MetadataRegistry
    ) -> None:
        user_id = enrol_account(user_store)
        before = user_store.verify_login("alice", b"a" * 32)
        assert user_store.disable(user_id)
        (row,) = user_store.list_accounts()
        since = row.disabled_at
        assert since is not None
        # Again changes nothing, the date included.
        assert user_store.disable(user_id)
        assert user_store.list_accounts()[0].disabled_at == since
        for proof in (b"a" * 32, b"w" * 32):
            with pytest.raises(AuthError, match="disabled"):
                user_store.verify_login("alice", proof)
        # Attempts leave no trace that would lock the account once it is enabled.
        credential = user_store.get_password_credential(user_id)
        assert credential is not None and credential.failed_login_count == 0
        assert user_store.enable(user_id)
        assert user_store.verify_login("alice", b"a" * 32) == before
        assert user_store.disable(99999) is False
        assert user_store.enable(99999) is False

    def test_no_session_is_opened_or_read_for_a_disabled_account(
        self, user_store: UserStore, registry: MetadataRegistry
    ) -> None:
        user_id = enrol_account(user_store)
        sessions = SessionStore(registry, api_settings=ApiSettings())
        user_store.disable(user_id)
        with pytest.raises(AccountDisabledError):
            sessions.create(user_id)
        # A row that got there some other way opens nothing either.
        user_store.enable(user_id)
        raw = sessions.create(user_id)
        assert sessions.resolve(raw) is not None
        with registry.pool.connection() as conn:
            conn.execute("UPDATE users SET disabled_at = now()")
        assert sessions.resolve(raw) is None

    @pytest.mark.parametrize("first", ["sign-in", "disable"])
    def test_a_sign_in_at_the_same_moment_leaves_no_session(
        self, user_store: UserStore, registry: MetadataRegistry, first: str
    ) -> None:
        """The proof was good before Disable; the session comes at the same time."""
        user_id = enrol_account(user_store)
        sessions = SessionStore(registry, api_settings=ApiSettings())
        with ThreadPoolExecutor(1) as other:
            with registry.pool.connection() as conn:
                if first == "disable":
                    conn.execute("UPDATE users SET disabled_at = now() WHERE id = %s", (user_id,))
                    waiting = other.submit(sessions.create, user_id)
                else:
                    conn.execute("SELECT 1 FROM users WHERE id = %s FOR SHARE", (user_id,))
                    conn.execute(
                        "INSERT INTO sessions "
                        "(id_hash, user_id, created_at, last_seen_at, vault_unlock) "
                        "VALUES (%s, %s, now(), now(), %s)",
                        (b"h" * 32, user_id, b"u" * 32),
                    )
                    waiting = other.submit(user_store.disable, user_id)
                with pytest.raises(TimeoutError):
                    waiting.result(timeout=0.3)
            if first == "disable":
                with pytest.raises(AccountDisabledError):
                    waiting.result(timeout=5)
            else:
                assert waiting.result(timeout=5) is True
        with registry.pool.connection() as conn:
            assert conn.execute("SELECT count(*) FROM sessions").fetchone() == (0,)

    def test_a_link_made_at_the_same_moment_does_not_empty_the_vault(
        self, user_store: UserStore, registry: MetadataRegistry
    ) -> None:
        """Disable removes the open link; one stored just after it is refused when used."""
        user_id = enrol_account(user_store)
        link = user_store.recover("alice")
        with registry.pool.connection() as conn:
            conn.execute("UPDATE users SET disabled_at = now()")
        with pytest.raises(EnrolmentTokenError):
            use_link(user_store, link, ciphertext_vault=vault_blob(b"emptied"))
        assert user_store.fetch_vault(user_id) == vault_blob(b"ct-initial")

    def test_a_disabled_admin_does_not_let_the_last_one_go(self, user_store: UserStore) -> None:
        root = enrol_account(user_store, username="root", role=_ADMIN)
        second = enrol_account(user_store, username="second", role=_ADMIN)
        assert user_store.disable(second)
        for change in (
            lambda: user_store.disable(root),
            lambda: user_store.delete_user(root),
            lambda: user_store.set_role(root, _USER),
        ):
            with pytest.raises(LastAdminError):
                change()
        # The disabled one may go: it is not what keeps the installation administered.
        assert user_store.delete_user(second)


@pytest.mark.security
@pytest.mark.decision("D1", "D11")
class TestRecovery:
    def test_it_replaces_the_password_and_the_vault_and_keeps_the_role(
        self, user_store: UserStore
    ) -> None:
        user_id = enrol_account(user_store, username="root", role=_ADMIN)
        link = user_store.recover("root")
        # Nothing changes until the link is used.
        before = user_store.verify_login("root", b"a" * 32)
        assert before.ciphertext_vault == vault_blob(b"ct-initial")
        empty = vault_blob(b"empty")
        assert use_link(user_store, link, auth_proof=b"n" * 32, ciphertext_vault=empty) == user_id
        with pytest.raises(AuthError):
            user_store.verify_login("root", b"a" * 32)
        assert user_store.verify_login("root", b"n" * 32).ciphertext_vault == empty
        assert _roles(user_store, user_id) == [_ADMIN]
        with pytest.raises(EnrolmentTokenError):
            use_link(user_store, link)

    def test_it_unlocks_only_the_named_account(
        self, user_store: UserStore, registry: MetadataRegistry
    ) -> None:
        for name in ("alice", "bob"):
            enrol_account(user_store, username=name)
            for _ in range(DEFAULT_LOCKOUT_THRESHOLD):
                with pytest.raises(AuthError):
                    user_store.verify_login(name, b"x" * 32)
        counters = RateCounterStore(registry)
        for name in ("alice", "bob"):
            assert counters.hit(LOGIN_BUCKET, Subject.USERNAME, name, 1) == 0
        user_store.recover("alice")
        user_store.verify_login("alice", b"a" * 32)
        assert counters.hit(LOGIN_BUCKET, Subject.USERNAME, "alice", 1) == 0
        with pytest.raises(AuthError, match="locked"):
            user_store.verify_login("bob", b"a" * 32)
        assert counters.hit(LOGIN_BUCKET, Subject.USERNAME, "bob", 1) > 0

    def test_it_never_changes_a_role(self, user_store: UserStore) -> None:
        """Neither up nor down, whatever the role was when the link was issued."""
        user = enrol_account(user_store)
        use_link(user_store, user_store.recover("alice"))
        assert _roles(user_store, user) == [_USER]
        enrol_account(user_store, username="root", role=_ADMIN)
        user_store.set_role(user, _ADMIN)
        link = user_store.recover("alice")
        user_store.set_role(user, _USER)
        use_link(user_store, link)
        assert _roles(user_store, user) == [_USER]

    def test_deleting_the_account_takes_its_open_link_along(
        self, user_store: UserStore, registry: MetadataRegistry
    ) -> None:
        user_id = enrol_account(user_store)
        link = user_store.recover("alice")
        assert user_store.delete_user(user_id)
        with registry.pool.connection() as conn:
            assert conn.execute("SELECT count(*) FROM pending_accounts").fetchone() == (0,)
        with pytest.raises(EnrolmentTokenError):
            use_link(user_store, link)
        assert user_store.count() == 0

    def test_it_makes_no_account(self, user_store: UserStore) -> None:
        with pytest.raises(AccountNotFoundError):
            user_store.recover("nobody")
        user_id = enrol_account(user_store)
        link = user_store.recover("alice")
        user_store.delete_user(user_id)
        with pytest.raises(EnrolmentTokenError):
            use_link(user_store, link)
        assert user_store.count() == 0


@pytest.mark.security
@pytest.mark.decision("D11")
class TestAccountWithoutAPassword:
    def test_it_exists_and_cannot_sign_in(
        self, user_store: UserStore, registry: MetadataRegistry
    ) -> None:
        with registry.pool.connection() as conn:
            conn.execute("INSERT INTO users (username, role) VALUES ('sso', 'user')")
        record = user_store.get_by_username("sso")
        assert record is not None
        assert user_store.get_password_credential(record.id) is None
        assert user_store.fetch_vault(record.id) is None
        with pytest.raises(AuthError):
            user_store.verify_login("sso", b"a" * 32)

    def test_a_role_outside_the_two_is_refused_by_the_database(
        self, registry: MetadataRegistry
    ) -> None:
        for statement in (
            "INSERT INTO users (username, role) VALUES ('x', 'superuser')",
            "INSERT INTO users (username) VALUES ('x')",
            # A username has one spelling, whoever writes it.
            "INSERT INTO users (username, role) VALUES ('Ada', 'user')",
            "INSERT INTO pending_accounts (username, purpose, role, nonce, expires_at) "
            "VALUES ('Ada', 'invitation', 'user', 'n', now())",
        ):
            with pytest.raises(psycopg.IntegrityError), registry.pool.connection() as conn:
                conn.execute(statement)


@pytest.mark.security
@pytest.mark.decision("D1", "D54")
def test_accounts_from_before_roles_keep_their_password_as_ordinary_users(
    fresh_database: PostgresDatabase, tmp_path: Path
) -> None:
    files = fresh_database.migration_files(tmp_path / "all")
    before = tmp_path / "before"
    before.mkdir()
    for name in ("0001", "0002"):
        (source,) = files.glob(f"{name}_*.sql")
        shutil.copy(source, before)
    owner = fresh_database.settings(fresh_database.owner)
    run_migrations(owner, directory=before)
    with fresh_database.connect(fresh_database.owner) as conn:
        conn.execute(
            "INSERT INTO users (username, salt_m, auth_hash, ciphertext_vault, vault_iv, "
            "pbkdf2_iterations, failed_login_count) VALUES ('alice', %s, %s, 'ct', %s, 600000, 3)",
            (b"s" * SALT_BYTES, derive_auth_hash(b"p" * 32, _PEPPER), b"i" * 12),
        )
    # Version 8 starts every vault again (the next test), so look right before it.
    for number in range(3, 8):
        (source,) = files.glob(f"{number:04d}_*.sql")
        shutil.copy(source, before)
    run_migrations(owner, directory=before)
    with fresh_database.connect(fresh_database.owner) as conn:
        row = conn.execute(
            "SELECT u.role, u.ciphertext_vault, c.salt_m, c.auth_hash, "
            "cardinality(c.failed_logins) FROM users u "
            "JOIN password_credentials c ON c.user_id = u.id"
        ).fetchone()
    assert row == ("user", b"ct", b"s" * SALT_BYTES, derive_auth_hash(b"p" * 32, _PEPPER), 3)


@pytest.mark.security
@pytest.mark.decision("D11", "D54")
def test_accounts_from_before_data_keys_stay_and_are_recovered(
    fresh_database: PostgresDatabase, tmp_path: Path, api_settings_with_pepper: ApiSettings
) -> None:
    """Their vaults were locked with the password itself, which only their browser knew."""
    files = fresh_database.migration_files(tmp_path / "all")
    before = tmp_path / "before"
    before.mkdir()
    for number in range(1, 8):
        (source,) = files.glob(f"{number:04d}_*.sql")
        shutil.copy(source, before)
    owner = fresh_database.settings(fresh_database.owner)
    run_migrations(owner, directory=before)
    with fresh_database.connect(fresh_database.owner) as conn:
        conn.execute(
            "INSERT INTO users (username, role, ciphertext_vault, vault_iv) "
            "VALUES ('root', 'admin', 'ct', %s)",
            (b"i" * 12,),
        )
        conn.execute(
            "INSERT INTO password_credentials "
            "(user_id, salt_m, auth_hash, kdf_algo, pbkdf2_iterations) "
            "SELECT id, %s, %s, 'pbkdf2-sha256', 600000 FROM users",
            (b"s" * SALT_BYTES, derive_auth_hash(b"p" * 32, _PEPPER)),
        )
        conn.execute(
            "INSERT INTO sessions (id_hash, user_id, created_at, last_seen_at) "
            "SELECT %s, id, now(), now() FROM users",
            (b"h" * 32,),
        )
    run_migrations(owner, directory=files)
    pool = open_pool(fresh_database.settings(), application_name="sec-gs-test", max_size=2)
    try:
        store = UserStore(
            MetadataRegistry(pool), api_settings=api_settings_with_pepper, key_ring=KEY_RING
        )
        record = store.get_by_username("root")
        assert record is not None and record.role is _ADMIN
        with pool.connection() as conn:
            assert conn.execute("SELECT count(*) FROM sessions").fetchone() == (0,)
        with pytest.raises(AuthError):
            store.verify_login("root", b"p" * 32)
        assert use_link(store, store.recover("root"), auth_proof=b"n" * 32) == record.id
        assert store.verify_login("root", b"n" * 32).locked_data_key == LOCKED_KEY
    finally:
        pool.close()


@pytest.mark.security
@pytest.mark.decision("D1", "D54")
@pytest.mark.parametrize("collision", [False, True])
def test_mixed_case_usernames_become_lower_case_or_nothing_changes(
    fresh_database: PostgresDatabase, tmp_path: Path, collision: bool
) -> None:
    files = fresh_database.migration_files(tmp_path / "all")
    before = tmp_path / "before"
    before.mkdir()
    for number in range(1, 5):
        (source,) = files.glob(f"{number:04d}_*.sql")
        shutil.copy(source, before)
    owner = fresh_database.settings(fresh_database.owner)
    run_migrations(owner, directory=before)
    names = ["Alice", "bob"] + (["alice"] if collision else [])
    with fresh_database.connect(fresh_database.owner) as conn:
        for name in names:
            conn.execute("INSERT INTO users (username, role) VALUES (%s, 'user')", (name,))
        for name in ("Carol", "dave"):
            conn.execute(
                "INSERT INTO pending_accounts (username, purpose, role, nonce, expires_at) "
                "VALUES (%s, 'invitation', 'user', 'n', now() + interval '1 hour')",
                (name,),
            )
    if collision:
        with pytest.raises(DatabaseError):
            run_migrations(owner, directory=files)
    else:
        run_migrations(owner, directory=files)
    with fresh_database.connect(fresh_database.owner) as conn:
        users = {row[0] for row in conn.execute("SELECT username FROM users")}
        pending = {row[0] for row in conn.execute("SELECT username FROM pending_accounts")}
    assert users == (set(names) if collision else {"alice", "bob"})
    # A link signs the name as written, so one for "Carol" could never be used.
    assert pending == ({"Carol", "dave"} if collision else {"dave"})


@pytest.mark.security
@pytest.mark.decision("D11", "D61", "D8")
def test_the_database_refuses_a_blob_in_an_unknown_format(
    user_store: UserStore, registry: MetadataRegistry
) -> None:
    """The browser's formats carry a version; one the product does not know never lands."""
    user_id = _seed_user(user_store)
    SessionStore(registry).create(user_id)
    for statement, value in (
        ("UPDATE users SET ciphertext_vault = %s", b"\x02" + b"v" * 60),
        ("UPDATE users SET ciphertext_vault = %s", b"\x01" + b"v" * 27),
        ("UPDATE users SET escrow_data_key = %s", b"\x02" + b"e" * 416),
        ("UPDATE password_credentials SET locked_data_key = %s", b"\x02" + b"k" * 93),
        ("UPDATE password_credentials SET locked_data_key = %s", LOCKED_KEY),
        ("UPDATE password_credentials SET locked_data_key = %s", None),
        ("UPDATE password_credentials SET pepper_version = %s", 0),
        ("UPDATE sessions SET vault_unlock = %s", b"p" * 31),
        ("UPDATE sessions SET vault_unlock = %s", None),
    ):
        with pytest.raises(psycopg.IntegrityError), registry.pool.connection() as conn:
            conn.execute(statement, (value,))


@pytest.mark.security
@pytest.mark.decision("D6", "D11", "D61")
class TestPasswordCopyColumnEncryption:
    """The table holds the salt too, so the bare copy would be a way to test passwords."""

    @staticmethod
    def _stored(registry: MetadataRegistry) -> dict[int, bytes]:
        with registry.pool.connection() as conn:
            rows = conn.execute("SELECT user_id, locked_data_key FROM password_credentials")
            return {int(user_id): bytes(value) for user_id, value in rows}

    def test_every_write_stores_ciphertext_and_a_sign_in_gets_the_copy_back(
        self, user_store: UserStore, registry: MetadataRegistry
    ) -> None:
        user_id = enrol_account(user_store)
        enrolled = self._stored(registry)[user_id]
        changed = b"\x01" + b"n" * 60
        assert user_store.update_password(
            user_id,
            salt_m=b"t" * SALT_BYTES,
            auth_proof=b"n" * 32,
            locked_data_key=changed,
            replaces=LOCKED_KEY,
            kdf_algo="pbkdf2-sha256",
            pbkdf2_iterations=600_000,
        )
        after_change = self._stored(registry)[user_id]
        assert user_store.verify_login("alice", b"n" * 32).locked_data_key == changed
        use_link(user_store, user_store.recover("alice"))
        recovered = self._stored(registry)[user_id]
        assert user_store.verify_login("alice", b"a" * 32).locked_data_key == LOCKED_KEY
        # Not even a part of either copy, and the same copy never looks the same twice.
        for value in (enrolled, after_change, recovered):
            assert b"kkkk" not in value and b"nnnn" not in value
        assert enrolled != recovered

    def test_a_copy_from_another_row_or_under_another_master_key_raises(
        self, user_store: UserStore, registry: MetadataRegistry
    ) -> None:
        """Never "wrong password": that would lock people out for an operator's mistake."""
        alice = enrol_account(user_store)
        bob = enrol_account(user_store, username="bob", auth_proof=b"b" * 32)
        other = FileMasterKey(b"o" * 32)
        elsewhere = UserStore(
            registry,
            api_settings=ApiSettings(auth_pepper=_PEPPER),
            key_ring=ColumnKeyRing(other, {1: new_data_key(other, 1)}),
        )
        with pytest.raises(ColumnEncryptionError):
            elsewhere.verify_login("alice", b"a" * 32)
        with registry.pool.connection() as conn:
            conn.execute(
                "UPDATE password_credentials SET locked_data_key = %s WHERE user_id = %s",
                (self._stored(registry)[bob], alice),
            )
        with pytest.raises(ColumnEncryptionError):
            user_store.verify_login("alice", b"a" * 32)
        credential = user_store.get_password_credential(alice)
        assert credential is not None and credential.failed_login_count == 0
        # A wrong password is still only that.
        with pytest.raises(AuthError):
            user_store.verify_login("alice", b"x" * 32)

    def test_links_and_unlocking_need_no_master_key(self, registry: MetadataRegistry) -> None:
        """The server's commands work when the key file is the very thing that is lost."""
        user_id = enrol_account(
            UserStore(registry, api_settings=ApiSettings(auth_pepper=_PEPPER), key_ring=KEY_RING)
        )
        bare = UserStore(registry, api_settings=ApiSettings(auth_pepper=_PEPPER))
        assert bare.unlock(user_id)
        assert bare.recover("alice").username == "alice"
        with pytest.raises(ConfigurationError):
            bare.verify_login("alice", b"a" * 32)


# ---------------------------------------------------------------------------
# Versioned peppers (D61; WI-2.6)
# ---------------------------------------------------------------------------


@pytest.mark.security
@pytest.mark.decision("D61")
class TestPepperRotation:
    _ROTATED = f"{_PEPPER}\n2:the-new-pepper-not-a-secret"

    @staticmethod
    def _store(registry: MetadataRegistry, peppers: str) -> UserStore:
        return UserStore(registry, api_settings=ApiSettings(auth_pepper=peppers), key_ring=KEY_RING)

    @staticmethod
    def _credential(registry: MetadataRegistry, username: str = "alice") -> tuple[bytes, int]:
        with registry.pool.connection() as conn:
            row = conn.execute(
                "SELECT c.auth_hash, c.pepper_version FROM password_credentials c "
                "JOIN users u ON u.id = c.user_id WHERE u.username = %s",
                (username,),
            ).fetchone()
        assert row is not None
        return bytes(row[0]), int(row[1])

    def test_the_next_sign_in_moves_the_hash_to_the_new_pepper(
        self, registry: MetadataRegistry
    ) -> None:
        proof = b"a" * 32
        old = self._store(registry, _PEPPER)
        enrol_account(old)
        enrol_account(old, username="bob", auth_proof=b"b" * 32)
        assert self._credential(registry) == (derive_auth_hash(proof, _PEPPER), 1)

        rotated = self._store(registry, self._ROTATED)
        before = rotated.verify_login("alice", proof)
        moved = derive_auth_hash(proof, "the-new-pepper-not-a-secret")
        assert self._credential(registry) == (moved, 2)
        # Nobody else's moves, and the vault and its key are not touched.
        assert self._credential(registry, "bob") == (derive_auth_hash(b"b" * 32, _PEPPER), 1)
        assert rotated.verify_login("alice", proof) == before

        # With the old pepper gone, alice signs in and bob has to be recovered.
        retired = self._store(registry, "2:the-new-pepper-not-a-secret")
        assert retired.verify_login("alice", proof) == before
        with pytest.raises(AuthError):
            retired.verify_login("bob", b"b" * 32)
        use_link(retired, retired.recover("bob"), auth_proof=b"n" * 32)
        assert self._credential(registry, "bob")[1] == 2
        assert retired.verify_login("bob", b"n" * 32)

    def test_a_wrong_password_moves_nothing_and_counts(self, registry: MetadataRegistry) -> None:
        user_id = enrol_account(self._store(registry, _PEPPER))
        before = self._credential(registry)
        rotated = self._store(registry, self._ROTATED)
        with pytest.raises(AuthError):
            rotated.verify_login("alice", b"x" * 32)
        assert self._credential(registry) == before
        credential = rotated.get_password_credential(user_id)
        assert credential is not None and credential.failed_login_count == 1

    def test_new_accounts_and_passwords_use_the_newest_pepper(
        self, registry: MetadataRegistry
    ) -> None:
        store = self._store(registry, self._ROTATED)
        user_id = enrol_account(store)
        assert self._credential(registry)[1] == 2
        newest = self._store(registry, self._ROTATED + "\n3:third")
        assert newest.update_password(
            user_id,
            salt_m=b"t" * SALT_BYTES,
            auth_proof=b"n" * 32,
            locked_data_key=b"\x01" + b"n" * 60,
            replaces=LOCKED_KEY,
            kdf_algo="pbkdf2-sha256",
            pbkdf2_iterations=600_000,
        )
        assert self._credential(registry) == (derive_auth_hash(b"n" * 32, "third"), 3)

    def test_the_move_never_undoes_a_password_change(self, registry: MetadataRegistry) -> None:
        """The change lands between the proof and the move."""
        user_id = enrol_account(self._store(registry, _PEPPER))
        store = self._store(registry, self._ROTATED)
        stale, _ = self._credential(registry)
        assert store.update_password(
            user_id,
            salt_m=b"t" * SALT_BYTES,
            auth_proof=b"n" * 32,
            locked_data_key=b"\x01" + b"n" * 60,
            replaces=LOCKED_KEY,
            kdf_algo="pbkdf2-sha256",
            pbkdf2_iterations=600_000,
        )
        changed = self._credential(registry)
        store._move_to_current_pepper(user_id, stale, b"a" * 32, store._peppers())
        assert self._credential(registry) == changed

    def test_the_start_says_how_many_accounts_an_old_pepper_still_serves(
        self, registry: MetadataRegistry, audit_caplog: pytest.LogCaptureFixture
    ) -> None:
        """So an admin knows when its line can go, without taking it out to see."""
        audit_caplog.set_level(logging.INFO)
        old = self._store(registry, _PEPPER)
        for name in ("alice", "bob"):
            enrol_account(old, username=name)
        audit_caplog.clear()
        self._store(registry, _PEPPER)
        assert "pepper" not in audit_caplog.text
        rotated = self._store(registry, self._ROTATED)
        assert "2 accounts still use pepper version 1" in audit_caplog.text
        rotated.verify_login("alice", b"a" * 32)
        self._store(registry, self._ROTATED)
        assert "1 accounts still use pepper version 1" in audit_caplog.text
        rotated.verify_login("bob", b"a" * 32)
        audit_caplog.clear()
        self._store(registry, self._ROTATED)
        assert "No account uses pepper version 1 any more" in audit_caplog.text
        assert "still use" not in audit_caplog.text and "not-a-secret" not in audit_caplog.text

    @pytest.mark.decision("D10")
    def test_a_line_stays_while_the_chats_of_a_forgotten_password_need_it(
        self, registry: MetadataRegistry, audit_caplog: pytest.LogCaptureFixture
    ) -> None:
        """The recovery moved the account to the new pepper, not the old password."""
        audit_caplog.set_level(logging.INFO)
        user_id = enrol_account(self._store(registry, _PEPPER))
        with registry.pool.connection() as conn:
            conn.execute(
                "INSERT INTO chat_turns "
                "(user_id, conversation_id, turn_id, created_at, question, answer) "
                "VALUES (%s, gen_random_uuid(), gen_random_uuid(), now(), %s, %s)",
                (user_id, vault_blob(b"q"), vault_blob(b"a")),
            )
        rotated = self._store(registry, self._ROTATED)
        use_link(rotated, rotated.recover("alice"), auth_proof=b"n" * 32)
        audit_caplog.clear()
        self._store(registry, self._ROTATED)
        assert "still need pepper version 1" in audit_caplog.text
        assert "can be removed" not in audit_caplog.text
        with registry.pool.connection() as conn:
            conn.execute("DELETE FROM former_data_keys")
        audit_caplog.clear()
        self._store(registry, self._ROTATED)
        assert "No account uses pepper version 1 any more" in audit_caplog.text

    def test_a_pepper_taken_out_too_early_is_reported_and_locks_nobody(
        self, registry: MetadataRegistry, audit_caplog: pytest.LogCaptureFixture
    ) -> None:
        user_id = enrol_account(self._store(registry, _PEPPER))
        audit_caplog.clear()
        store = self._store(registry, "2:the-new-pepper-not-a-secret")
        assert "1 accounts cannot sign in" in audit_caplog.text
        for _ in range(DEFAULT_LOCKOUT_THRESHOLD + 1):
            with pytest.raises(AuthError):
                store.verify_login("alice", b"a" * 32)
        assert f"user_id={user_id} cannot sign in: pepper version 1 is missing" in audit_caplog.text
        assert "not-a-secret" not in audit_caplog.text
        # The person did nothing wrong: with the line back, the password works at once.
        assert self._store(registry, self._ROTATED).verify_login("alice", b"a" * 32)


@pytest.mark.security
def test_a_failed_query_in_every_account_write_is_a_database_error(
    user_store: UserStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Never "no such account" and never "no admin" (D74)."""

    class Broken:
        def connection(self) -> object:
            raise psycopg.OperationalError("not shown")

    link = user_store.invite("alice", _USER)
    monkeypatch.setattr(user_store, "_pool", Broken())
    for action in (
        lambda: user_store.invite("bob", _USER),
        lambda: user_store.invite_first_admin("root"),
        lambda: user_store.recover("alice"),
        lambda: use_link(user_store, link),
        lambda: user_store.set_role(1, _USER),
        lambda: user_store.list_accounts(),
        lambda: user_store.disable(1),
        lambda: user_store.enable(1),
        lambda: user_store.delete_user(1),
        lambda: user_store.open_former_key(1, 1, b""),
        lambda: user_store.get_password_credential(1),
        lambda: user_store.fetch_vault(1),
        lambda: user_store.update_vault(1, ciphertext_vault=b"", replaces=b""),
        lambda: user_store.store_escrow_copy(1, b""),
        lambda: user_store._move_to_current_pepper(1, b"", b"", user_store._peppers()),
        lambda: user_store._report_pepper_versions(),
    ):
        with pytest.raises(DatabaseError) as caught:
            action()
        assert "not shown" not in str(caught.value)
