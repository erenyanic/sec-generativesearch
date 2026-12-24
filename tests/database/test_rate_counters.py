"""The rate-limit counters on PostgreSQL (D4, D25, D78; WI-2.4)."""

from __future__ import annotations

import threading
from datetime import UTC, datetime, timedelta

import psycopg
import pytest

from sec_generative_search.core.exceptions import DatabaseUnavailableError
from sec_generative_search.database.metadata import MetadataRegistry
from sec_generative_search.database.postgres import PostgresPool
from sec_generative_search.database.rate_counters import (
    _CLEAN_UP_LOCK_KEY,
    RateCounterStore,
    Subject,
    _seconds_to_wait,
)
from tests.conftest import PostgresDatabase

pytestmark = [pytest.mark.security, pytest.mark.decision("D4", "D25")]

# The start of a minute, which is the start of a window.
_NOW = datetime(2026, 12, 24, 12, 0, tzinfo=UTC)


@pytest.fixture
def registry(app_pool: PostgresPool, empty_tables: PostgresDatabase) -> MetadataRegistry:
    return MetadataRegistry(app_pool)


@pytest.fixture
def counters(registry: MetadataRegistry) -> RateCounterStore:
    return RateCounterStore(registry)


def _hit(counters: RateCounterStore, seconds: float, *, limit: int = 3, value: int = 1) -> int:
    at = _NOW + timedelta(seconds=seconds)
    return counters.hit("general", Subject.ACCOUNT, value, limit, now=at)


def _rows(registry: MetadataRegistry) -> list[tuple[object, ...]]:
    with registry.pool.connection() as conn:
        return conn.execute("SELECT * FROM rate_counters ORDER BY window_start").fetchall()


def test_the_limit_holds_across_the_turn_of_the_minute(counters: RateCounterStore) -> None:
    """A fixed window would allow six requests within two seconds here."""
    assert [_hit(counters, 59) for _ in range(4)][:3] == [0, 0, 0]
    assert _hit(counters, 61) > 0
    # Twenty seconds on, a third of the last minute's three has slid out: one fits.
    assert _hit(counters, 80) == 0
    assert _hit(counters, 80) > 0


@pytest.mark.parametrize("limit", [1, 2, 3, 10, 60])
@pytest.mark.parametrize("start", [0, 17.5, 59])
def test_a_caller_who_waits_as_told_is_let_in(
    counters: RateCounterStore, limit: int, start: float
) -> None:
    at = start
    for _ in range(4):
        allowed = 0
        while (wait := _hit(counters, at, limit=limit)) == 0:
            allowed += 1
        assert 1 <= allowed <= limit
        assert 1 <= wait <= 121
        at += wait


def test_a_refused_request_is_not_counted(counters: RateCounterStore) -> None:
    """A page that keeps asking gets its limit, not a refusal without an end."""
    allowed = sum(_hit(counters, second, limit=6) == 0 for second in range(10 * 60))
    assert 48 <= allowed <= 61, f"6 a minute for 10 minutes, got {allowed}"


def test_buckets_subjects_and_values_are_counted_apart(counters: RateCounterStore) -> None:
    keys = [
        ("general", Subject.ACCOUNT, 1),
        ("search", Subject.ACCOUNT, 1),
        ("general", Subject.ACCOUNT, 2),
        ("general", Subject.ADDRESS, 1),
        ("general", Subject.USERNAME, "1"),
    ]
    for bucket, subject, value in keys:
        assert counters.hit(bucket, subject, value, 1, now=_NOW) == 0
        assert counters.hit(bucket, subject, value, 1, now=_NOW) > 0


def test_requests_at_the_same_moment_cannot_pass_the_limit_together(
    counters: RateCounterStore,
) -> None:
    start = threading.Barrier(4)
    allowed: list[int] = []

    def ask() -> None:
        start.wait()
        allowed.extend(_hit(counters, 5, limit=7) for _ in range(5))

    threads = [threading.Thread(target=ask) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert (len(allowed), allowed.count(0)) == (20, 7)


def test_a_request_given_back_leaves_its_place_and_no_more(
    counters: RateCounterStore, registry: MetadataRegistry
) -> None:
    assert _hit(counters, 0, limit=1) == 0
    counters.give_back("general", Subject.ACCOUNT, 1)
    assert _hit(counters, 0, limit=1) == 0
    assert _hit(counters, 0, limit=1) > 0
    # Given back too often, or for somebody unknown: never below zero.
    for _ in range(3):
        counters.give_back("general", Subject.ACCOUNT, 1)
        counters.give_back("general", Subject.ACCOUNT, 2)
    assert [row[3] for row in _rows(registry)] == [0]


def test_the_counts_outlive_the_process(
    counters: RateCounterStore, registry: MetadataRegistry
) -> None:
    assert _hit(counters, 0, limit=1) == 0
    assert _hit(RateCounterStore(registry), 0, limit=1) > 0


def test_the_table_names_nobody(counters: RateCounterStore, registry: MetadataRegistry) -> None:
    """People type their password into the username field."""
    counters.hit("login", Subject.USERNAME, "hunter2 hunter2", 3)
    counters.hit("login", Subject.ADDRESS, "203.0.113.7", 3)
    stored = repr(_rows(registry))
    assert "hunter2" not in stored and "203.0.113" not in stored


@pytest.mark.decision("D78")
def test_the_table_is_unlogged(registry: MetadataRegistry) -> None:
    """Cheap to write, and never in a base backup; the lockout's table is not."""
    with registry.pool.connection() as conn:
        kinds = dict(
            conn.execute(
                "SELECT relname, relpersistence::text FROM pg_class "
                "WHERE relname IN ('rate_counters', 'password_credentials', 'sessions')"
            ).fetchall()
        )
    assert kinds == {"rate_counters": "u", "password_credentials": "p", "sessions": "p"}


def test_the_clean_up_deletes_only_what_no_limit_reads(
    counters: RateCounterStore, registry: MetadataRegistry
) -> None:
    now = datetime.now(UTC)
    for minutes in (0, 1, 3, 60):
        counters.hit("general", Subject.ACCOUNT, 1, 9, now=now - timedelta(minutes=minutes))
    assert counters.clean_up() == 2
    assert len(_rows(registry)) == 2
    assert counters.clean_up() == 0


def test_one_process_cleans_up_at_a_time(
    counters: RateCounterStore, registry: MetadataRegistry
) -> None:
    _hit(counters, -86_400)
    with registry.pool.connection() as other:
        other.execute("SELECT pg_advisory_xact_lock(%s)", (_CLEAN_UP_LOCK_KEY,))
        assert counters.clean_up() == 0
    assert counters.clean_up() == 1


@pytest.mark.decision("D74")
def test_an_outage_is_never_an_answer(
    counters: RateCounterStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Down:
        def connection(self) -> object:
            raise psycopg.OperationalError("connection refused")

    monkeypatch.setattr(counters, "_pool", Down())
    for action in (
        lambda: counters.hit("general", Subject.ACCOUNT, 1, 1),
        lambda: counters.give_back("general", Subject.ACCOUNT, 1),
        counters.clean_up,
    ):
        with pytest.raises(DatabaseUnavailableError):
            action()


def test_the_wait_is_the_time_until_enough_has_slid_out() -> None:
    # Full this minute: nothing fits before the minute ends.
    assert _seconds_to_wait(current=3, previous=0, elapsed=10, limit=3) == 50 + 20 + 1
    # Held up by the last minute only: three leave two places after 20 seconds.
    assert _seconds_to_wait(current=0, previous=3, elapsed=5, limit=3) == 15 + 1
