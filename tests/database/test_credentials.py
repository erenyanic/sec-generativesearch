"""Tests for :mod:`sec_generative_search.database.credentials` on PostgreSQL (WI-1.4).

Coverage:

- ``EncryptedCredentialStore`` refuses construction without
  ``DB_PERSIST_PROVIDER_CREDENTIALS=true``.
- CRUD round-trips: set / get / upsert / delete / clear / list /
  count, with per-``user_id`` and per-``provider`` isolation.
- Column encryption (D6, D61, D126): the table holds ciphertext only; a
  value copied into another row, or altered, does not decrypt and is never
  read as "no key"; a wrong master key refuses; the first data key is
  added once, however many processes start at once.
- Security: raw key never appears in audit log, ``__repr__``,
  serialised :class:`CredentialRecord` (which deliberately omits
  ``api_key`` from its frozen fields), or any read API except the
  explicit ``get`` path.

The tests need a throwaway PostgreSQL server (``app_pool``) and skip
without one.
"""

from __future__ import annotations

import logging
import secrets
import threading
from collections.abc import Iterator
from pathlib import Path

import psycopg
import pytest

from sec_generative_search.config.settings import DatabaseSettings
from sec_generative_search.core.credentials import (
    chain_resolvers,
    encrypted_user_resolver,
)
from sec_generative_search.core.envelope import ColumnKeyRing, FileMasterKey, new_data_key
from sec_generative_search.core.exceptions import ColumnEncryptionError, ConfigurationError
from sec_generative_search.core.logging import configure_logging
from sec_generative_search.database.column_keys import (
    load_column_master_key,
    open_key_ring,
)
from sec_generative_search.database.credentials import (
    CredentialRecord,
    EncryptedCredentialStore,
)
from sec_generative_search.database.metadata import MetadataRegistry
from sec_generative_search.database.postgres import PostgresPool
from tests.conftest import PostgresDatabase

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

pytestmark = pytest.mark.decision("D006", "D061", "D126")


@pytest.fixture
def persist_settings() -> DatabaseSettings:
    """A ``DatabaseSettings`` configured for credential persistence."""
    return DatabaseSettings(persist_provider_credentials=True)


@pytest.fixture
def registry(app_pool: PostgresPool, empty_tables: PostgresDatabase) -> MetadataRegistry:
    """The registry on the module's database, its tables emptied for the test."""
    return MetadataRegistry(app_pool)


@pytest.fixture
def encrypted_store(
    registry: MetadataRegistry,
    key_ring: ColumnKeyRing,
    persist_settings: DatabaseSettings,
) -> EncryptedCredentialStore:
    return EncryptedCredentialStore(registry, key_ring=key_ring, settings=persist_settings)


def _stored(database: PostgresDatabase) -> list[tuple[str, str, bytes]]:
    """Every stored row as the owner reads it: user id, provider, the raw column."""
    with database.connect(database.owner) as conn:
        rows = conn.execute(
            "SELECT user_id, provider, api_key FROM provider_credentials ORDER BY 1, 2"
        ).fetchall()
    return [(str(u), str(p), bytes(v)) for u, p, v in rows]


@pytest.fixture
def audit_caplog(
    caplog: pytest.LogCaptureFixture,
) -> Iterator[pytest.LogCaptureFixture]:
    """See ``tests/core/test_credentials.py::audit_caplog`` for rationale.

    ``configure_logging()`` is forced first so the propagate flip below is not
    silently undone: ``audit_log`` → ``get_logger`` lazily configures logging
    on first use, and ``configure_logging`` resets ``propagate = False``.  If
    the module-level ``_logging_configured`` flag is ``False`` at the moment
    the audited call runs (e.g. after ``tests/core/test_logging.py`` resets it
    in teardown), that lazy reconfigure fires *after* this fixture sets
    ``propagate = True`` and flips it straight back to ``False`` — the audit
    record then reaches the package handler but never propagates to caplog's
    root handler.  Configuring up-front makes the lazy call an idempotent
    no-op, so ``propagate`` stays ``True`` through the emit.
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


# ---------------------------------------------------------------------------
# Construction guards
# ---------------------------------------------------------------------------


class TestPersistenceToggle:
    def test_refuses_when_persist_disabled(
        self, registry: MetadataRegistry, key_ring: ColumnKeyRing
    ) -> None:
        settings = DatabaseSettings(persist_provider_credentials=False)
        with pytest.raises(ConfigurationError, match="DB_PERSIST_PROVIDER_CREDENTIALS"):
            EncryptedCredentialStore(registry, key_ring=key_ring, settings=settings)


# ---------------------------------------------------------------------------
# CRUD round-trips
# ---------------------------------------------------------------------------


class TestCRUD:
    def test_set_and_get(self, encrypted_store: EncryptedCredentialStore) -> None:
        encrypted_store.set("user-1", "openai", "sk-test-1234567890")
        assert encrypted_store.get("user-1", "openai") == "sk-test-1234567890"

    def test_get_unknown_returns_none(
        self,
        encrypted_store: EncryptedCredentialStore,
    ) -> None:
        assert encrypted_store.get("nope", "openai") is None

    def test_upsert_overwrites(
        self,
        encrypted_store: EncryptedCredentialStore,
    ) -> None:
        encrypted_store.set("u", "openai", "sk-old-1234567890")
        encrypted_store.set("u", "openai", "sk-new-ABCDEFGHIJ")
        assert encrypted_store.get("u", "openai") == "sk-new-ABCDEFGHIJ"

    def test_per_user_isolation(
        self,
        encrypted_store: EncryptedCredentialStore,
    ) -> None:
        encrypted_store.set("user-A", "openai", "sk-aaaaaaaaaaaa")
        encrypted_store.set("user-B", "openai", "sk-bbbbbbbbbbbb")
        assert encrypted_store.get("user-A", "openai") == "sk-aaaaaaaaaaaa"
        assert encrypted_store.get("user-B", "openai") == "sk-bbbbbbbbbbbb"

    def test_per_provider_isolation(
        self,
        encrypted_store: EncryptedCredentialStore,
    ) -> None:
        encrypted_store.set("u", "openai", "sk-openai-1234567890")
        encrypted_store.set("u", "gemini", "gem-key-1234567890")
        assert encrypted_store.list_providers("u") == {"openai", "gemini"}
        assert encrypted_store.get("u", "openai") == "sk-openai-1234567890"
        assert encrypted_store.get("u", "gemini") == "gem-key-1234567890"

    def test_delete_returns_true_when_removed(
        self,
        encrypted_store: EncryptedCredentialStore,
    ) -> None:
        encrypted_store.set("u", "openai", "sk-test-1234567890")
        assert encrypted_store.delete("u", "openai") is True
        assert encrypted_store.get("u", "openai") is None

    def test_delete_returns_false_when_absent(
        self,
        encrypted_store: EncryptedCredentialStore,
    ) -> None:
        assert encrypted_store.delete("u", "openai") is False

    def test_clear_removes_all_for_user(
        self,
        encrypted_store: EncryptedCredentialStore,
    ) -> None:
        encrypted_store.set("u", "openai", "sk-1111111111")
        encrypted_store.set("u", "gemini", "gem-2222222")
        encrypted_store.set("other", "openai", "sk-3333333333")
        assert encrypted_store.clear("u") == 2
        assert encrypted_store.list_providers("u") == set()
        # Other user's credentials are untouched.
        assert encrypted_store.get("other", "openai") == "sk-3333333333"

    def test_count_returns_total_rows(
        self,
        encrypted_store: EncryptedCredentialStore,
    ) -> None:
        assert encrypted_store.count() == 0
        encrypted_store.set("u1", "openai", "sk-1111111111")
        encrypted_store.set("u1", "gemini", "gem-2222222")
        encrypted_store.set("u2", "openai", "sk-3333333333")
        assert encrypted_store.count() == 3

    def test_set_rejects_empty_api_key(
        self,
        encrypted_store: EncryptedCredentialStore,
    ) -> None:
        with pytest.raises(ValueError, match="non-empty"):
            encrypted_store.set("u", "openai", "")

    def test_rotation_preserves_created_at_and_bumps_updated_at(
        self,
        encrypted_store: EncryptedCredentialStore,
        empty_tables: PostgresDatabase,
    ) -> None:
        """One row per ``(user_id, provider)``; a rotation keeps its history."""
        encrypted_store.set("u", "openai", "sk-old-1234567890")
        with empty_tables.connect(empty_tables.owner) as conn:
            conn.execute(
                "UPDATE provider_credentials SET created_at = '2026-01-01T00:00:00Z', "
                "updated_at = '2026-01-01T00:00:00Z'"
            )
        encrypted_store.set("u", "openai", "sk-new-ABCDEFGHIJ")
        with empty_tables.connect(empty_tables.owner) as conn:
            rows = conn.execute(
                "SELECT created_at = '2026-01-01T00:00:00Z', "
                "updated_at > '2026-01-01T00:00:00Z' FROM provider_credentials"
            ).fetchall()
        assert rows == [(True, True)]
        assert encrypted_store.get("u", "openai") == "sk-new-ABCDEFGHIJ"


# ---------------------------------------------------------------------------
# Column encryption (D6, D61, D126; WI-1.4)
# ---------------------------------------------------------------------------


@pytest.mark.security
@pytest.mark.decision("D006", "D061", "D126")
class TestColumnEncryption:
    def test_the_stored_keys_are_ciphertext_in_the_table(
        self, encrypted_store: EncryptedCredentialStore, empty_tables: PostgresDatabase
    ) -> None:
        plaintext = "sk-NEEDLE-stored-1234567890"  # pragma: allowlist secret
        encrypted_store.set("__admin__", "openai", plaintext)
        ((user, provider, raw),) = _stored(empty_tables)
        assert (user, provider) == ("__admin__", "openai")
        assert plaintext.encode() not in raw and b"NEEDLE" not in raw
        assert raw[:5] == b"\x01\x00\x00\x00\x01", "format 1, data key version 1"
        assert len(raw) == 1 + 4 + 12 + len(plaintext) + 16
        assert encrypted_store.get("__admin__", "openai") == plaintext

    def test_each_write_uses_a_fresh_nonce(
        self, encrypted_store: EncryptedCredentialStore, empty_tables: PostgresDatabase
    ) -> None:
        encrypted_store.set("u", "openai", "sk-same-1234567890")
        first = _stored(empty_tables)[0][2]
        encrypted_store.set("u", "openai", "sk-same-1234567890")
        second = _stored(empty_tables)[0][2]
        assert first != second

    @pytest.mark.parametrize(
        ("to_user", "to_provider"),
        [("thief-NEEDLE", "openai"), ("victim-NEEDLE", "anthropic")],
    )
    def test_a_value_copied_to_another_row_fails_closed(
        self,
        encrypted_store: EncryptedCredentialStore,
        empty_tables: PostgresDatabase,
        to_user: str,
        to_provider: str,
    ) -> None:
        """A value moved into another row does not decrypt, and is never read as
        "no key": the resolver chain must not fall through to another key."""
        encrypted_store.set("victim-NEEDLE", "openai", "sk-victim-1234567890")
        encrypted_store.set(to_user, to_provider, "sk-own-0987654321")
        with empty_tables.connect(empty_tables.owner) as conn:
            conn.execute(
                "UPDATE provider_credentials SET api_key = "
                "(SELECT api_key FROM provider_credentials "
                "WHERE user_id = 'victim-NEEDLE' AND provider = 'openai') "
                "WHERE user_id = %s AND provider = %s",
                (to_user, to_provider),
            )
        with pytest.raises(ColumnEncryptionError) as refusal:
            encrypted_store.get(to_user, to_provider)
        assert "provider_credentials.api_key" in str(refusal.value)
        assert "NEEDLE" not in str(refusal.value) and "sk-" not in str(refusal.value)
        fallback = chain_resolvers(
            encrypted_user_resolver(encrypted_store, to_user), lambda _p: "sk-env-fallback"
        )
        with pytest.raises(ColumnEncryptionError):
            fallback(to_provider)

    def test_an_altered_value_fails_closed(
        self, encrypted_store: EncryptedCredentialStore, empty_tables: PostgresDatabase
    ) -> None:
        encrypted_store.set("u", "openai", "sk-victim-1234567890")
        with empty_tables.connect(empty_tables.owner) as conn:
            conn.execute(
                "UPDATE provider_credentials SET api_key = "
                "overlay(api_key placing '\\x00'::bytea from length(api_key))"
            )
        with pytest.raises(ColumnEncryptionError):
            encrypted_store.get("u", "openai")

    def test_another_master_key_cannot_open_the_data_keys(
        self, encrypted_store: EncryptedCredentialStore, app_pool: PostgresPool
    ) -> None:
        encrypted_store.set("u", "openai", "sk-victim-1234567890")
        with pytest.raises(ColumnEncryptionError, match="data key"):
            open_key_ring(app_pool, FileMasterKey(secrets.token_bytes(32)))

    def test_the_first_data_key_is_added_once_by_concurrent_starts(
        self,
        app_pool: PostgresPool,
        empty_tables: PostgresDatabase,
        master_key: FileMasterKey,
    ) -> None:
        start = threading.Barrier(4)
        rings: list[ColumnKeyRing | BaseException] = []

        def open_one() -> None:
            start.wait()
            try:
                rings.append(open_key_ring(app_pool, master_key))
            except BaseException as exc:  # reported by the assertion below
                rings.append(exc)

        threads = [threading.Thread(target=open_one) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)
        assert all(isinstance(ring, ColumnKeyRing) for ring in rings), rings
        with empty_tables.connect(empty_tables.owner) as conn:
            assert conn.execute("SELECT version FROM column_data_keys").fetchall() == [(1,)]
        sealed = rings[0].encrypt(  # type: ignore[union-attr]
            b"x", table="provider_credentials", column="api_key", row_id=("u", "p")
        )
        for ring in rings[1:]:
            assert (
                ring.decrypt(  # type: ignore[union-attr]
                    sealed, table="provider_credentials", column="api_key", row_id=("u", "p")
                )
                == b"x"
            )

    def test_a_first_key_added_meanwhile_by_another_process_is_used(
        self,
        app_pool: PostgresPool,
        empty_tables: PostgresDatabase,
        master_key: FileMasterKey,
    ) -> None:
        """Another process adds version 1 after this one read an empty table: its
        insert waits for the other's, does nothing, and both use the one stored key."""
        other = new_data_key(master_key, 1)
        with empty_tables.connect(empty_tables.owner) as conn:
            conn.execute("INSERT INTO column_data_keys (version, locked) VALUES (1, %s)", (other,))
            results: list[ColumnKeyRing | BaseException] = []

            def open_one() -> None:
                try:
                    results.append(open_key_ring(app_pool, master_key))
                except BaseException as exc:  # reported by the assertion below
                    results.append(exc)

            thread = threading.Thread(target=open_one)
            thread.start()
            thread.join(timeout=1)
            assert results == [], "it waits on the other process's uncommitted key"
            conn.commit()
        thread.join(timeout=30)
        assert len(results) == 1 and isinstance(results[0], ColumnKeyRing), results
        with empty_tables.connect(empty_tables.owner) as conn:
            stored = conn.execute("SELECT version, locked FROM column_data_keys").fetchall()
        assert stored == [(1, other)]

    def test_the_app_cannot_change_or_remove_a_data_key(
        self, key_ring: ColumnKeyRing, app_pool: PostgresPool
    ) -> None:
        for statement in (
            "UPDATE column_data_keys SET locked = ''::bytea",
            "DELETE FROM column_data_keys",
            "TRUNCATE column_data_keys",
        ):
            with app_pool.connection() as conn, pytest.raises(psycopg.errors.InsufficientPrivilege):
                conn.execute(statement)

    def test_a_missing_master_key_refuses(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigurationError, match="DB_COLUMN_MASTER_KEY_FILE"):
            load_column_master_key(DatabaseSettings())
        missing = DatabaseSettings(column_master_key_file=str(tmp_path / "absent"))
        with pytest.raises(ConfigurationError, match="missing") as refusal:
            load_column_master_key(missing)
        assert str(tmp_path) not in str(refusal.value)


# ---------------------------------------------------------------------------
# Security
# ---------------------------------------------------------------------------


@pytest.mark.security
class TestSecurity:
    def test_audit_log_on_set_carries_only_masked_tail(
        self,
        encrypted_store: EncryptedCredentialStore,
        audit_caplog: pytest.LogCaptureFixture,
    ) -> None:
        audit_caplog.clear()
        encrypted_store.set("u-NEEDLE", "openai", "sk-NEEDLE-1234567890")
        joined = "\n".join(r.getMessage() for r in audit_caplog.records)
        assert "sk-NEEDLE-1234567890" not in joined
        assert "u-NEEDLE" not in joined
        assert "store=encrypted_persistent" in joined
        # Masked tails appear in the audit detail.
        assert "***7890" in joined

    def test_audit_log_on_delete(
        self,
        encrypted_store: EncryptedCredentialStore,
        audit_caplog: pytest.LogCaptureFixture,
    ) -> None:
        encrypted_store.set("u-NEEDLE", "openai", "sk-NEEDLE-1234567890")
        audit_caplog.clear()
        encrypted_store.delete("u-NEEDLE", "openai")
        joined = "\n".join(r.getMessage() for r in audit_caplog.records)
        assert "sk-NEEDLE-1234567890" not in joined
        assert "credential_delete" in joined

    def test_repr_does_not_carry_credentials_or_user_ids(
        self,
        encrypted_store: EncryptedCredentialStore,
    ) -> None:
        encrypted_store.set("u-NEEDLE", "openai", "sk-NEEDLE-1234567890")
        rendered = repr(encrypted_store)
        assert "sk-" not in rendered.lower()
        assert "NEEDLE" not in rendered
        assert "openai" not in rendered

    def test_credential_record_dataclass_has_no_api_key_field(self) -> None:
        """The introspection dataclass MUST omit the secret.  A frozen
        record with the secret would survive serialisation, repr, and
        accidental log statements; refuse the field at the type level.
        """
        from dataclasses import fields

        names = {f.name for f in fields(CredentialRecord)}
        assert "api_key" not in names

    def test_list_providers_does_not_return_keys(
        self,
        encrypted_store: EncryptedCredentialStore,
    ) -> None:
        encrypted_store.set("u", "openai", "sk-NEEDLE-1234567890")
        out = encrypted_store.list_providers("u")
        assert out == {"openai"}
        # Defensive: the set must be string provider names only.
        for value in out:
            assert "sk-" not in value

    def test_count_returns_integer_no_payload_leak(
        self,
        encrypted_store: EncryptedCredentialStore,
    ) -> None:
        encrypted_store.set("u", "openai", "sk-NEEDLE-1234567890")
        assert isinstance(encrypted_store.count(), int)
