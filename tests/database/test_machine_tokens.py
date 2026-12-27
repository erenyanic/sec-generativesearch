"""The store of machines' access tokens on PostgreSQL (D45; WI-2.5)."""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta

import psycopg
import pytest

from sec_generative_search.config.settings import ApiSettings
from sec_generative_search.core.exceptions import DatabaseUnavailableError, TokenNameTakenError
from sec_generative_search.core.logging import LOGGER_NAME
from sec_generative_search.core.security import TokenPermission
from sec_generative_search.core.user_auth import AccountRole
from sec_generative_search.database.machine_tokens import TOKEN_PREFIX, MachineTokenStore
from sec_generative_search.database.metadata import MetadataRegistry
from sec_generative_search.database.postgres import PostgresPool
from sec_generative_search.database.users import UserStore
from tests.conftest import KEY_RING, PostgresDatabase, enrol_account

pytestmark = [pytest.mark.security, pytest.mark.decision("D45")]

_NOW = datetime(2026, 12, 26, 12, 0, tzinfo=UTC)
_READ = TokenPermission.METRICS_READ


@pytest.fixture
def registry(app_pool: PostgresPool, empty_tables: PostgresDatabase) -> MetadataRegistry:
    return MetadataRegistry(app_pool)


@pytest.fixture
def users(registry: MetadataRegistry) -> UserStore:
    return UserStore(registry, api_settings=ApiSettings(auth_pepper="p"), key_ring=KEY_RING)


@pytest.fixture
def admin_id(users: UserStore) -> int:
    return enrol_account(users, username="root", role=AccountRole.ADMIN)


@pytest.fixture
def store(registry: MetadataRegistry) -> MachineTokenStore:
    return MachineTokenStore(registry)


def _parts(value: str) -> list[str]:
    secret = value.removeprefix(TOKEN_PREFIX)
    return [secret[i : i + 6] for i in range(len(secret) - 5)]


def test_the_table_holds_a_hash_and_nothing_that_opens_anything(
    registry: MetadataRegistry, store: MachineTokenStore, admin_id: int
) -> None:
    token = store.create("prometheus", _READ, created_by=admin_id)
    assert token.value.startswith(TOKEN_PREFIX)
    assert len(token.value) == len(TOKEN_PREFIX) + 43
    found = store.resolve(token.value)
    assert found is not None
    assert (found.id, found.permission) == (token.id, _READ)
    with registry.pool.connection() as conn:
        (row,) = conn.execute("SELECT * FROM machine_tokens").fetchall()
        digest = conn.execute("SELECT encode(token_hash, 'hex') FROM machine_tokens").fetchone()
    # Not even a part of it, in the table, the list or anything that is printed.
    shown = repr(row) + repr(store.list_all()) + repr(token) + repr(found)
    assert not [part for part in _parts(token.value) if part in shown]
    # What a reader of the table has does not work as a token.
    assert digest is not None
    for guess in (digest[0], TOKEN_PREFIX + digest[0]):
        assert store.resolve(guess) is None


def test_two_tokens_never_share_a_value(store: MachineTokenStore, admin_id: int) -> None:
    values = {store.create(f"t{i}", _READ, created_by=admin_id).value for i in range(20)}
    assert len(values) == 20


def test_no_part_of_a_token_or_its_name_enters_a_log(
    store: MachineTokenStore, admin_id: int, caplog: pytest.LogCaptureFixture, monkeypatch
) -> None:
    monkeypatch.setattr(logging.getLogger(LOGGER_NAME), "propagate", True)
    with caplog.at_level(logging.DEBUG):
        token = store.create("named-by-an-admin", _READ, created_by=admin_id)
        store.resolve(token.value)
        store.revoke(token.id, revoked_by=admin_id)
        store.resolve(token.value)
    assert "machine_token_create" in caplog.text and "machine_token_revoke" in caplog.text
    assert f"token_id={token.id}" in caplog.text
    assert "named-by-an-admin" not in caplog.text
    assert not [part for part in _parts(token.value) if part in caplog.text]


def test_a_revoked_token_is_refused_and_stays_listed(
    store: MachineTokenStore, admin_id: int
) -> None:
    token = store.create("prometheus", _READ, created_by=admin_id, now=_NOW)
    other = store.create("other", _READ, created_by=admin_id, now=_NOW)
    first = _NOW + timedelta(hours=1)
    assert store.revoke(token.id, revoked_by=admin_id, now=first)
    assert store.revoke(token.id, revoked_by=admin_id, now=first + timedelta(hours=1))
    assert store.resolve(token.value, now=_NOW) is None
    assert store.resolve(other.value, now=_NOW) is not None
    assert {r.name: r.revoked_at for r in store.list_all()} == {"prometheus": first, "other": None}


@pytest.mark.parametrize("token_id", [999, 2**70])
def test_revoking_a_token_that_never_was(
    store: MachineTokenStore, admin_id: int, token_id: int
) -> None:
    assert not store.revoke(token_id, revoked_by=admin_id)


def test_an_expired_token_is_refused_at_its_time(store: MachineTokenStore, admin_id: int) -> None:
    ends = _NOW + timedelta(days=1)
    token = store.create("prometheus", _READ, created_by=admin_id, expires_at=ends, now=_NOW)
    assert store.resolve(token.value, now=ends - timedelta(seconds=1)) is not None
    assert store.resolve(token.value, now=ends) is None


def test_without_an_expiry_it_never_ends(store: MachineTokenStore, admin_id: int) -> None:
    token = store.create("prometheus", _READ, created_by=admin_id, now=_NOW)
    assert store.resolve(token.value, now=_NOW + timedelta(days=3650)) is not None


def test_the_last_use_is_noted_at_most_once_a_minute(
    store: MachineTokenStore, admin_id: int
) -> None:
    token = store.create("prometheus", _READ, created_by=admin_id, now=_NOW)
    assert store.list_all()[0].last_used_at is None
    seen = []
    for seconds in (0, 59, 61):
        store.resolve(token.value, now=_NOW + timedelta(seconds=seconds))
        seen.append(store.list_all()[0].last_used_at)
    assert seen == [_NOW, _NOW, _NOW + timedelta(seconds=61)]


def test_a_name_is_free_again_once_its_token_is_revoked(
    store: MachineTokenStore, admin_id: int
) -> None:
    token = store.create("prometheus", _READ, created_by=admin_id)
    with pytest.raises(TokenNameTakenError):
        store.create("prometheus", _READ, created_by=admin_id)
    store.revoke(token.id, revoked_by=admin_id)
    again = store.create("prometheus", _READ, created_by=admin_id)
    assert store.resolve(token.value) is None and store.resolve(again.value) is not None


def test_a_token_outlives_the_account_that_made_it(
    store: MachineTokenStore, users: UserStore, admin_id: int
) -> None:
    enrol_account(users, username="second", role=AccountRole.ADMIN)
    token = store.create("prometheus", _READ, created_by=admin_id)
    assert store.list_all()[0].created_by == "root"
    assert users.delete_user(admin_id)
    assert store.list_all()[0].created_by is None
    assert store.resolve(token.value) is not None


@pytest.mark.parametrize("value", ["", TOKEN_PREFIX, "secgs", "x" * 43, TOKEN_PREFIX + "y" * 500])
def test_a_value_that_was_not_made_here(store: MachineTokenStore, admin_id: int, value) -> None:
    store.create("prometheus", _READ, created_by=admin_id)
    assert store.resolve(value) is None


def test_an_outage_is_never_no_such_token(
    store: MachineTokenStore, admin_id: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    token = store.create("prometheus", _READ, created_by=admin_id)

    class Down:
        def connection(self) -> object:
            raise psycopg.OperationalError("connection refused")

    monkeypatch.setattr(store, "_pool", Down())
    for call in (
        lambda: store.resolve(token.value),
        lambda: store.list_all(),
        lambda: store.revoke(token.id, revoked_by=admin_id),
        lambda: store.create("another", _READ, created_by=admin_id),
    ):
        with pytest.raises(DatabaseUnavailableError):
            call()


@pytest.mark.decision("D69")
@pytest.mark.parametrize(
    "statement",
    [
        "UPDATE machine_tokens SET permission = 'metrics:read'",
        "UPDATE machine_tokens SET token_hash = token_hash",
        "UPDATE machine_tokens SET expires_at = NULL",
        "DELETE FROM machine_tokens",
    ],
)
def test_the_app_role_cannot_change_what_a_token_is(
    registry: MetadataRegistry, store: MachineTokenStore, admin_id: int, statement: str
) -> None:
    store.create("prometheus", _READ, created_by=admin_id)
    with (
        pytest.raises(psycopg.errors.InsufficientPrivilege),
        registry.pool.connection() as conn,
    ):
        conn.execute(statement)


def test_the_database_knows_the_permissions_the_code_knows(
    migrated_database: PostgresDatabase, empty_tables: PostgresDatabase
) -> None:
    insert = (
        "INSERT INTO machine_tokens (name, permission, token_hash, created_at) "
        "VALUES (%s, %s, sha256(%s::bytea), now())"
    )
    for permission in TokenPermission:
        with migrated_database.connect(migrated_database.owner) as conn:
            conn.execute(insert, (permission.name, permission.value, permission.name))
    for wrong in ("", "metrics:write", "metrics:read,upgrade-check"):
        with (
            pytest.raises(psycopg.errors.CheckViolation),
            migrated_database.connect(migrated_database.owner) as conn,
        ):
            conn.execute(insert, (f"n{wrong}", wrong, f"h{wrong}"))
