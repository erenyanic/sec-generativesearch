"""The session store on PostgreSQL (D2, D9, D130; WI-2.2)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import psycopg
import pytest

from sec_generative_search.config.settings import ApiSettings
from sec_generative_search.core.exceptions import DatabaseError, DatabaseUnavailableError
from sec_generative_search.core.security import session_key
from sec_generative_search.database.metadata import MetadataRegistry
from sec_generative_search.database.postgres import PostgresPool
from sec_generative_search.database.sessions import SessionStore
from sec_generative_search.database.users import UserStore
from tests.conftest import KEY_RING, PostgresDatabase, enrol_account

pytestmark = [pytest.mark.security, pytest.mark.decision("D2", "D9", "D130")]

_NOW = datetime(2026, 12, 22, 12, 0, tzinfo=UTC)


@pytest.fixture
def registry(app_pool: PostgresPool, empty_tables: PostgresDatabase) -> MetadataRegistry:
    return MetadataRegistry(app_pool)


@pytest.fixture
def user_id(registry: MetadataRegistry) -> int:
    return enrol_account(
        UserStore(registry, api_settings=ApiSettings(auth_pepper="p"), key_ring=KEY_RING)
    )


def _store(registry: MetadataRegistry, *, idle: int = 0, absolute: int = 0) -> SessionStore:
    limits = ApiSettings(session_idle_seconds=idle, session_absolute_seconds=absolute)
    return SessionStore(registry, api_settings=limits)


def _rows(registry: MetadataRegistry) -> list[tuple[object, ...]]:
    with registry.pool.connection() as conn:
        return conn.execute("SELECT * FROM sessions ORDER BY created_at").fetchall()


def test_the_table_holds_a_hash_and_nothing_that_signs_in(
    registry: MetadataRegistry, user_id: int
) -> None:
    store = _store(registry)
    raw = store.create(user_id)
    assert len(raw) == 43
    session = store.resolve(raw)
    assert session is not None
    assert (session.user_id, session.username) == (user_id, "alice")
    (row,) = _rows(registry)
    assert bytes(row[0]).hex() == session_key(raw) == session.key  # type: ignore[arg-type]
    # Not even a part of it: a shortened ID in any column would narrow the search.
    stored = repr(row) + repr(session)
    assert not [raw[i : i + 6] for i in range(len(raw) - 5) if raw[i : i + 6] in stored]
    # What a reader of the table has does not work as a cookie.
    assert store.resolve(session.key) is None


def test_two_sign_ins_never_share_an_id(registry: MetadataRegistry, user_id: int) -> None:
    store = _store(registry)
    assert len({store.create(user_id) for _ in range(20)}) == 20


def test_by_default_a_session_has_no_limit(registry: MetadataRegistry, user_id: int) -> None:
    store = _store(registry)
    raw = store.create(user_id, now=_NOW)
    assert store.resolve(raw, now=_NOW + timedelta(days=3650)) is not None


def test_the_idle_limit_slides_and_then_ends_it(registry: MetadataRegistry, user_id: int) -> None:
    store = _store(registry, idle=600)
    raw = store.create(user_id, now=_NOW)
    for minutes in (9, 18, 27):
        assert store.resolve(raw, now=_NOW + timedelta(minutes=minutes)) is not None
    assert store.resolve(raw, now=_NOW + timedelta(minutes=37)) is None


def test_a_short_idle_limit_is_not_cut_shorter(registry: MetadataRegistry, user_id: int) -> None:
    """The renewal is written at most once a minute, which must not end a 30 s limit."""
    store = _store(registry, idle=30)
    raw = store.create(user_id, now=_NOW)
    for seconds in range(0, 120, 15):
        assert store.resolve(raw, now=_NOW + timedelta(seconds=seconds)) is not None


def test_the_absolute_limit_does_not_slide(registry: MetadataRegistry, user_id: int) -> None:
    store = _store(registry, absolute=3600)
    raw = store.create(user_id, now=_NOW)
    for minutes in range(0, 60, 10):
        assert store.resolve(raw, now=_NOW + timedelta(minutes=minutes)) is not None
    assert store.resolve(raw, now=_NOW + timedelta(minutes=60)) is None


def test_a_new_limit_reaches_an_open_session(registry: MetadataRegistry, user_id: int) -> None:
    raw = _store(registry).create(user_id, now=_NOW)
    limited = _store(registry, idle=600)
    assert limited.resolve(raw, now=_NOW + timedelta(minutes=5)) is not None
    assert limited.resolve(raw, now=_NOW + timedelta(minutes=16)) is None


def test_use_is_written_at_most_once_a_minute(registry: MetadataRegistry, user_id: int) -> None:
    store = _store(registry)
    raw = store.create(user_id, now=_NOW)
    store.resolve(raw, now=_NOW + timedelta(seconds=59))
    assert _rows(registry)[0][3] == _NOW
    store.resolve(raw, now=_NOW + timedelta(seconds=61))
    assert _rows(registry)[0][3] == _NOW + timedelta(seconds=61)


def test_signing_in_ends_the_browsers_old_session_and_clears_expired_ones(
    registry: MetadataRegistry, user_id: int
) -> None:
    store = _store(registry, idle=60)
    store.create(user_id, now=_NOW - timedelta(days=1))
    old = store.create(user_id, now=_NOW)
    new = store.create(user_id, replaces=old, now=_NOW)
    assert store.resolve(old, now=_NOW) is None
    assert store.resolve(new, now=_NOW) is not None
    assert len(_rows(registry)) == 1


@pytest.mark.decision("D8")
def test_each_session_has_a_piece_of_its_own_until_it_ends(
    registry: MetadataRegistry, user_id: int
) -> None:
    store = _store(registry, idle=600, absolute=3600)
    first, second = (store.create(user_id, now=_NOW) for _ in range(2))
    one, two = (store.vault_unlock(session_key(raw), now=_NOW) for raw in (first, second))
    assert one is not None and two is not None
    assert len(one.piece) == len(two.piece) == 32 and one.piece != two.piece
    assert one.ends_at == _NOW + timedelta(hours=1)
    # It stays the same for the life of the session: the browser's copy depends on it.
    store.resolve(first, now=_NOW + timedelta(minutes=5))
    later = store.vault_unlock(session_key(first), now=_NOW + timedelta(minutes=5))
    assert later is not None and later.piece == one.piece
    assert one.piece.hex() not in repr(one) and "piece" not in repr(one)

    # Refused the moment the session expires, and gone at the next clean-up.
    expired = _NOW + timedelta(minutes=10)
    assert store.vault_unlock(session_key(second), now=expired) is None
    assert store.delete_expired(now=expired) == 1
    assert [bytes(row[6]) for row in _rows(registry)] == [one.piece]  # type: ignore[arg-type]
    assert store.end(first)
    assert store.vault_unlock(session_key(first), now=expired) is None
    assert _rows(registry) == []


def test_the_database_refuses_a_session_without_an_account(
    registry: MetadataRegistry, user_id: int
) -> None:
    with pytest.raises(DatabaseError):
        _store(registry).create(user_id + 1)


def test_an_outage_is_never_no_session(
    registry: MetadataRegistry, user_id: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = _store(registry)
    raw = store.create(user_id)

    class Down:
        def connection(self) -> object:
            raise psycopg.OperationalError("connection refused")

    monkeypatch.setattr(store, "_pool", Down())
    for action in (
        lambda: store.resolve(raw),
        lambda: store.create(user_id),
        lambda: store.end(raw),
        lambda: store.end_all(user_id),
        lambda: store.vault_unlock(session_key(raw)),
        lambda: store.delete_expired(),
    ):
        with pytest.raises(DatabaseUnavailableError):
            action()


def test_a_negative_limit_is_refused() -> None:
    for name in ("session_idle_seconds", "session_absolute_seconds"):
        with pytest.raises(ValueError):
            ApiSettings(**{name: -1})
