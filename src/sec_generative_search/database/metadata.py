"""
PostgreSQL metadata registry for tracking ingested SEC filings.

This module provides the relational layer for what ChromaDB does not handle
well: duplicate detection, listing with filters, aggregation statistics,
task-history persistence, and filing limit enforcement.  Its tables are
created by the ``migrate`` job (``database/migrations/0002_v1_tables.sql``);
the registry only reads and writes rows, through the process's pool.

Usage:
    from sec_generative_search.database import MetadataRegistry

    registry = MetadataRegistry()          # the process's pool (a CLI command)
    registry = MetadataRegistry(pool)      # a pool the caller opened (the API)
    registry.register_filing(filing_id, chunk_count=59)
    filings = registry.list_filings(ticker="AAPL")
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any

import psycopg
from psycopg.types.json import Jsonb

from sec_generative_search.config.settings import get_settings
from sec_generative_search.core.exceptions import (
    FilingLimitExceededError,
)
from sec_generative_search.core.logging import (
    ACCESSION_RE,
    get_logger,
    redact_for_log,
)
from sec_generative_search.core.types import FilingIdentifier
from sec_generative_search.database.postgres import (
    PostgresPool,
    database_error,
    ingest_transaction,
    process_pool,
)

logger = get_logger(__name__)


# Columns a caller may sort ``list_filings`` by, mapped to their literal
# SQL identifiers.  The mapping is the trust boundary for the sort clause:
# the ``ORDER BY`` column is only ever a *value* of this dict, never raw
# caller input, so no untrusted string reaches the SQL text.  A ``sort_by``
# outside these keys is rejected with ``ValueError`` before any query runs.
_SORTABLE_FILING_COLUMNS: dict[str, str] = {
    "filing_date": "filing_date",
    "ticker": "ticker",
    "form_type": "form_type",
    "chunk_count": "chunk_count",
    "ingested_at": "ingested_at",
}

_FILING_COLUMNS = "id, ticker, form_type, filing_date, accession_number, chunk_count, ingested_at"


def _iso(value: datetime | None) -> str | None:
    """A ``timestamptz`` as the ISO string the callers use, always in UTC."""
    return None if value is None else value.astimezone(UTC).isoformat()


def _timestamp(value: str | None) -> datetime | None:
    """An ISO string from a caller as an aware ``datetime`` (naive means UTC)."""
    if value is None:
        return None
    parsed = datetime.fromisoformat(value)
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)


# SEC accession number pattern: NNNNNNNNNN-NN-NNNNNN (with or without
# dashes).  Aliased from ``core.logging`` so the persisted-error scrub and
# the log-stream scrub (``AccessionRedactionFilter``) cannot drift apart.
_ACCESSION_RE = ACCESSION_RE


def _scrub_error_message(
    error: str | None,
    tickers: list[str],
) -> str | None:
    """Remove ticker symbols and accession numbers from an error message.

    Replaces known ticker symbols (case-insensitive, word-boundary match)
    with ``[TICKER]`` and SEC accession numbers with ``[ACCESSION]``.
    This prevents research-target identifiers from leaking into persisted
    task history even when the error itself is stored.

    Args:
        error: The raw error message (may be ``None``).
        tickers: Ticker symbols associated with the task.

    Returns:
        The scrubbed message, or ``None`` if *error* was ``None``.
    """
    if not error:
        return error

    scrubbed = error

    # Build a single alternation regex for all tickers and apply once,
    # instead of recompiling a separate pattern per ticker.
    valid_tickers = [t for t in tickers if t]
    if valid_tickers:
        alternatives = "|".join(re.escape(t) for t in valid_tickers)
        ticker_pattern = re.compile(
            rf"\b(?:{alternatives})\b",
            re.IGNORECASE,
        )
        scrubbed = ticker_pattern.sub("[TICKER]", scrubbed)

    # Replace accession numbers (NNNNNNNNNN-NN-NNNNNN format).
    scrubbed = _ACCESSION_RE.sub("[ACCESSION]", scrubbed)

    return scrubbed


@dataclass
class TickerStatistics:
    """
    Aggregated statistics for a single ticker.

    Produced by ``MetadataRegistry.get_statistics()`` from a SQL
    ``GROUP BY`` query. Avoids fetching full rows just to count them.

    Attributes:
        ticker: Stock ticker symbol (e.g., "AAPL").
        filings: Total number of filings for this ticker.
        chunks: Total chunks across all filings for this ticker.
        forms: Sorted list of distinct form types (e.g., ["10-K", "10-Q"]).
    """

    ticker: str
    filings: int
    chunks: int
    forms: list[str]


@dataclass
class DatabaseStatistics:
    """
    Aggregated database statistics computed entirely in SQL.

    Produced by ``MetadataRegistry.get_statistics()``. Replaces the
    pattern of fetching all filing rows and iterating in Python.

    Attributes:
        filing_count: Total number of ingested filings.
        tickers: Sorted list of unique ticker symbols.
        form_breakdown: Filing count per form type (e.g., {"10-K": 5}).
        ticker_breakdown: Per-ticker aggregated statistics.
    """

    filing_count: int
    tickers: list[str]
    form_breakdown: dict[str, int]
    ticker_breakdown: list[TickerStatistics]


@dataclass
class FilingRecord:
    """
    A single row from the filings table.

    Provides typed access to filing metadata rather than raw tuples or dicts.
    Used by the CLI ``manage list`` and ``manage status`` commands.

    Attributes:
        id: Auto-increment primary key.
        ticker: Stock ticker symbol (e.g., "AAPL").
        form_type: SEC form type (e.g., "10-K").
        filing_date: Filing date as ISO string (YYYY-MM-DD).
        accession_number: SEC accession number (unique).
        chunk_count: Number of chunks stored in ChromaDB.
        ingested_at: ISO timestamp of when the filing was ingested.
    """

    id: int
    ticker: str
    form_type: str
    filing_date: str
    accession_number: str
    chunk_count: int
    ingested_at: str


class MetadataRegistry:
    """
    The registry of ingested filings and finished ingest tasks, on PostgreSQL.

    Every method takes a connection from the pool for one statement or one
    transaction and gives it back; the registry holds no connection of its
    own.  Ingest writes (``register_filing*``, ``save_task_history``) commit
    through :func:`ingest_transaction`, which commits asynchronously; every
    other write commits synchronously.

    Example:
        >>> registry = MetadataRegistry()
        >>> registry.register_filing(filing_id, chunk_count=59)
        >>> print(registry.count())
        1
    """

    def __init__(self, pool: PostgresPool | None = None) -> None:
        """
        Initialise the metadata registry.

        Args:
            pool: The pool to use.  ``None`` takes the process's pool
                (:func:`process_pool`), opening it on first use; it refuses
                when PostgreSQL is not configured or not at this release's
                schema version.
        """
        self._pool = pool if pool is not None else process_pool()
        self._max_filings = get_settings().database.max_filings

    @property
    def pool(self) -> PostgresPool:
        """The pool this registry and the stores built on it use."""
        return self._pool

    def close(self) -> None:
        """Nothing to close: the pool belongs to the process, which closes it."""

    # ------------------------------------------------------------------
    # Pre-ingestion checks
    # ------------------------------------------------------------------

    def check_filing_limit(self) -> None:
        """
        Raise FilingLimitExceededError if the filing limit is reached.

        This should be called before ingesting a new filing to prevent
        exceeding the configured maximum.

        Raises:
            FilingLimitExceededError: If current count >= max_filings.
            DatabaseError: If the query fails.
        """
        current = self.count()
        if current >= self._max_filings:
            raise FilingLimitExceededError(current, self._max_filings)

    def get_existing_accessions(
        self,
        accession_numbers: list[str],
    ) -> set[str]:
        """
        Return the subset of accession numbers that already exist in the registry.

        One query with the whole list as an array parameter.

        Args:
            accession_numbers: Accession numbers to check.

        Returns:
            Set of accession numbers that are already registered.

        Raises:
            DatabaseError: If the query fails.
        """
        if not accession_numbers:
            return set()
        try:
            with self._pool.connection() as conn:
                rows = conn.execute(
                    "SELECT accession_number FROM filings WHERE accession_number = ANY(%s)",
                    (list(accession_numbers),),
                ).fetchall()
        except psycopg.Error as e:
            raise database_error("Failed to check for existing accessions", e) from None
        return {row[0] for row in rows}

    # ------------------------------------------------------------------
    # Write operations
    # ------------------------------------------------------------------

    def register_filing(
        self,
        filing_id: FilingIdentifier,
        chunk_count: int,
    ) -> None:
        """
        Register a newly ingested filing in the metadata registry.

        Args:
            filing_id: Identifier of the ingested filing.
            chunk_count: Number of chunks stored in ChromaDB.

        Raises:
            DatabaseError: If the insert fails (e.g., duplicate).
        """
        try:
            with ingest_transaction(self._pool) as conn:
                conn.execute(
                    "INSERT INTO filings "
                    "(ticker, form_type, filing_date, accession_number, chunk_count) "
                    "VALUES (%s, %s, %s, %s, %s)",
                    (
                        filing_id.ticker,
                        filing_id.form_type,
                        filing_id.filing_date,
                        filing_id.accession_number,
                        chunk_count,
                    ),
                )
        except psycopg.errors.UniqueViolation as e:
            raise database_error(
                f"Filing already exists: {filing_id.accession_number}", e
            ) from None
        except psycopg.Error as e:
            raise database_error("Failed to register filing", e) from None
        logger.info(
            "Registered filing: %s %s (%s) — %d chunks",
            redact_for_log(filing_id.ticker),
            filing_id.form_type,
            filing_id.date_str,
            chunk_count,
        )

    def register_filing_if_new(
        self,
        filing_id: FilingIdentifier,
        chunk_count: int,
    ) -> bool:
        """
        Atomically check for duplicate and register a filing if new.

        One ``INSERT … ON CONFLICT DO NOTHING``: of two writers claiming the
        same filing (by accession number, or by ticker, form and date), one
        inserts and the other is told it already exists.

        Args:
            filing_id: Identifier of the filing to register.
            chunk_count: Number of chunks stored in ChromaDB.

        Returns:
            True if the filing was registered, False if it already existed.

        Raises:
            DatabaseError: If the insert fails.
        """
        try:
            with ingest_transaction(self._pool) as conn:
                row = conn.execute(
                    "INSERT INTO filings "
                    "(ticker, form_type, filing_date, accession_number, chunk_count) "
                    "VALUES (%s, %s, %s, %s, %s) ON CONFLICT DO NOTHING RETURNING id",
                    (
                        filing_id.ticker,
                        filing_id.form_type,
                        filing_id.filing_date,
                        filing_id.accession_number,
                        chunk_count,
                    ),
                ).fetchone()
        except psycopg.Error as e:
            raise database_error("Failed to register filing atomically", e) from None
        if row is None:
            logger.debug(
                "Filing already registered (atomic check): %s",
                filing_id.accession_number,
            )
            return False
        logger.info(
            "Registered filing: %s %s (%s) — %d chunks",
            redact_for_log(filing_id.ticker),
            filing_id.form_type,
            filing_id.date_str,
            chunk_count,
        )
        return True

    def remove_filing(self, accession_number: str) -> bool:
        """
        Remove a filing from the registry by accession number.

        Args:
            accession_number: SEC accession number of the filing to remove.

        Returns:
            True if a filing was removed, False if not found.

        Raises:
            DatabaseError: If the delete fails.
        """
        try:
            with self._pool.connection() as conn:
                removed = (
                    conn.execute(
                        "DELETE FROM filings WHERE accession_number = %s", (accession_number,)
                    ).rowcount
                    > 0
                )
        except psycopg.Error as e:
            raise database_error("Failed to remove filing", e) from None
        if removed:
            logger.info("Removed filing from registry: %s", accession_number)
        else:
            logger.warning("Filing not found in registry: %s", accession_number)
        return removed

    def remove_filings_batch(self, accession_numbers: list[str]) -> int:
        """
        Remove multiple filings in one statement.

        Args:
            accession_numbers: Accession numbers to delete.

        Returns:
            Total number of rows removed.

        Raises:
            DatabaseError: If the delete fails.
        """
        if not accession_numbers:
            return 0
        try:
            with self._pool.connection() as conn:
                removed = conn.execute(
                    "DELETE FROM filings WHERE accession_number = ANY(%s)",
                    (list(accession_numbers),),
                ).rowcount
        except psycopg.Error as e:
            raise database_error("Failed to remove filings batch", e) from None
        if removed:
            logger.info("Batch-removed %d filing(s) from registry", removed)
        return removed

    def clear_all(self) -> int:
        """
        Delete all rows from the filings table, without fetching any.

        Returns:
            Number of filings deleted.

        Raises:
            DatabaseError: If the delete fails.
        """
        try:
            with self._pool.connection() as conn:
                removed = conn.execute("DELETE FROM filings").rowcount
        except psycopg.Error as e:
            raise database_error("Failed to clear all filings", e) from None
        if removed:
            logger.info("Cleared all filings from registry: %d removed", removed)
        return removed

    # ------------------------------------------------------------------
    # Read operations
    # ------------------------------------------------------------------

    def get_filing(self, accession_number: str) -> FilingRecord | None:
        """
        Retrieve a single filing record by accession number.

        Args:
            accession_number: SEC accession number.

        Returns:
            FilingRecord if found, None otherwise.

        Raises:
            DatabaseError: If the query fails.
        """
        try:
            with self._pool.connection() as conn:
                row = conn.execute(
                    f"SELECT {_FILING_COLUMNS} FROM filings WHERE accession_number = %s",  # noqa: S608 — constant columns
                    (accession_number,),
                ).fetchone()
        except psycopg.Error as e:
            raise database_error("Failed to retrieve filing", e) from None
        return None if row is None else self._row_to_record(row)

    def get_filings_by_accessions(
        self,
        accession_numbers: list[str],
    ) -> list[FilingRecord]:
        """
        Retrieve multiple filing records in a single query.

        Args:
            accession_numbers: Accession numbers to look up.

        Returns:
            List of FilingRecord objects for accession numbers that
            exist.  Order is not guaranteed.  Accession numbers not
            found are silently omitted.

        Raises:
            DatabaseError: If the query fails.
        """
        if not accession_numbers:
            return []
        try:
            with self._pool.connection() as conn:
                rows = conn.execute(
                    f"SELECT {_FILING_COLUMNS} FROM filings WHERE accession_number = ANY(%s)",  # noqa: S608 — constant columns
                    (list(accession_numbers),),
                ).fetchall()
        except psycopg.Error as e:
            raise database_error("Failed to retrieve filings batch", e) from None
        return [self._row_to_record(row) for row in rows]

    def list_filings(
        self,
        ticker: str | None = None,
        form_type: str | None = None,
        *,
        sort_by: str = "filing_date",
        order: str = "desc",
        limit: int | None = None,
        offset: int = 0,
    ) -> list[FilingRecord]:
        """
        List ingested filings with optional filters, sort, and pagination.

        Sorting and pagination run in the database (``filings_filing_date``
        serves the default sort), never by materialising the table.

        A monotonic ``id`` tie-breaker is appended to every sort so the
        total order is strict and *stable across page requests* — without
        it, rows sharing a ``filing_date`` could be silently skipped or
        duplicated between ``offset`` windows.

        Args:
            ticker: Filter by ticker symbol (case-insensitive).
            form_type: Filter by form type (case-insensitive).
            sort_by: Column to order by; must be a key of
                :data:`_SORTABLE_FILING_COLUMNS`. Defaults to
                ``"filing_date"``.
            order: ``"asc"`` or ``"desc"`` (case-insensitive). Defaults to
                ``"desc"``.
            limit: Maximum rows to return. ``None`` (the default) returns
                every matching row — the historical unpaginated shape.
            offset: Rows to skip before collecting ``limit`` rows.

        Returns:
            List of FilingRecord objects in the requested order.

        Raises:
            ValueError: If ``sort_by`` is not a sortable column, ``order``
                is not ``asc``/``desc``, or ``limit``/``offset`` is
                negative. These are caller programming errors, kept
                distinct from the ``DatabaseError`` raised on a driver
                failure so a bad argument is never re-typed as a DB fault.
            DatabaseError: If the query fails.
        """
        column = _SORTABLE_FILING_COLUMNS.get(sort_by)
        if column is None:
            raise ValueError(
                f"Unsortable column {sort_by!r}; choose one of {sorted(_SORTABLE_FILING_COLUMNS)}."
            )
        normalised_order = order.lower()
        if normalised_order not in ("asc", "desc"):
            raise ValueError(f"Invalid sort order {order!r}; use 'asc' or 'desc'.")
        if limit is not None and limit < 0:
            raise ValueError(f"limit must be non-negative, got {limit}.")
        if offset < 0:
            raise ValueError(f"offset must be non-negative, got {offset}.")

        direction = "DESC" if normalised_order == "desc" else "ASC"

        sql = f"SELECT {_FILING_COLUMNS} FROM filings WHERE true"  # noqa: S608 — constant columns
        params: list[Any] = []
        if ticker:
            sql += " AND ticker = %s"
            params.append(ticker.upper())
        if form_type:
            sql += " AND form_type = %s"
            params.append(form_type.upper())

        # ``column`` and ``direction`` are drawn from the whitelist /
        # validated set above — never raw caller input — so the f-string
        # carries no injection surface. The ``id`` tie-breaker shares the
        # primary direction so the ordering is a single-direction index
        # scan.
        sql += f" ORDER BY {column} {direction}, id {direction}"
        if limit is not None:
            sql += " LIMIT %s"
            params.append(limit)
        if offset:
            sql += " OFFSET %s"
            params.append(offset)

        try:
            with self._pool.connection() as conn:
                rows = conn.execute(sql, params).fetchall()
        except psycopg.Error as e:
            raise database_error("Failed to list filings", e) from None
        return [self._row_to_record(row) for row in rows]

    def list_oldest_filings(self, limit: int) -> list[FilingRecord]:
        """
        Return the oldest filings ordered by ingestion time (ascending).

        Used by FIFO eviction in demo mode to identify which filings
        to delete when the database approaches its capacity limit.

        Args:
            limit: Maximum number of filings to return.

        Returns:
            List of FilingRecord objects, ordered by ``ingested_at`` ASC.

        Raises:
            DatabaseError: If the query fails.
        """
        try:
            with self._pool.connection() as conn:
                rows = conn.execute(
                    f"SELECT {_FILING_COLUMNS} FROM filings "  # noqa: S608 — constant columns
                    "ORDER BY ingested_at ASC, id ASC LIMIT %s",
                    (limit,),
                ).fetchall()
        except psycopg.Error as e:
            raise database_error("Failed to list oldest filings", e) from None
        return [self._row_to_record(row) for row in rows]

    def list_expired_filings(self, max_age_days: int) -> list[FilingRecord]:
        """
        Return filings whose ``ingested_at`` is older than the cutoff.

        Read-only primitive consumed by
        :meth:`FilingStore.evict_expired` to enumerate retention
        candidates before the ChromaDB-first batched delete.  The cutoff
        is computed by the server (``now()``), so no Python-side date
        arithmetic is needed.

        Args:
            max_age_days: Cutoff age in days; must be strictly positive.
                ``0`` (disabled) is rejected here so an inverted WHERE
                clause is impossible — the surface boundary is the seam
                that decides whether eviction runs at all, and a 0 here
                is a programming error, not an operator setting.

        Returns:
            ``FilingRecord`` rows with ``ingested_at`` older than
            ``now - max_age_days`` days, ordered ``ingested_at`` ASC.
            Empty list when nothing has expired.

        Raises:
            ValueError: If ``max_age_days <= 0``.
            DatabaseError: If the query fails.
        """
        if max_age_days <= 0:
            raise ValueError(
                f"max_age_days must be positive; got {max_age_days}. "
                f"Set DB_RETENTION_MAX_AGE_DAYS=0 to disable eviction at the "
                f"settings layer — this method is the eviction primitive "
                f"and a non-positive cutoff would invert the WHERE clause."
            )
        try:
            with self._pool.connection() as conn:
                rows = conn.execute(
                    f"SELECT {_FILING_COLUMNS} FROM filings "  # noqa: S608 — constant columns
                    "WHERE ingested_at < now() - make_interval(days => %s) "
                    "ORDER BY ingested_at ASC, id ASC",
                    (max_age_days,),
                ).fetchall()
        except psycopg.Error as e:
            raise database_error("Failed to list expired filings", e) from None
        return [self._row_to_record(row) for row in rows]

    def count(
        self,
        ticker: str | None = None,
        form_type: str | None = None,
    ) -> int:
        """
        Count ingested filings with optional filters.

        Args:
            ticker: Filter by ticker symbol.
            form_type: Filter by form type.

        Returns:
            Number of matching filings.

        Raises:
            DatabaseError: If the query fails.
        """
        sql = "SELECT count(*) FROM filings WHERE true"
        params: list[Any] = []
        if ticker:
            sql += " AND ticker = %s"
            params.append(ticker.upper())
        if form_type:
            sql += " AND form_type = %s"
            params.append(form_type.upper())
        try:
            with self._pool.connection() as conn:
                row = conn.execute(sql, params).fetchone()
        except psycopg.Error as e:
            raise database_error("Failed to count filings", e) from None
        return 0 if row is None else int(row[0])

    # ------------------------------------------------------------------
    # Aggregation
    # ------------------------------------------------------------------

    def get_statistics(self) -> DatabaseStatistics:
        """
        Return aggregated database statistics computed in SQL.

        Runs a single ``GROUP BY ticker, form_type`` query and derives
        all aggregates from the result.

        Returns:
            DatabaseStatistics with filing count, tickers, form breakdown,
            and per-ticker breakdown.

        Raises:
            DatabaseError: If the query fails.
        """
        try:
            with self._pool.connection() as conn:
                rows = conn.execute(
                    "SELECT ticker, form_type, count(*), sum(chunk_count) "
                    "FROM filings GROUP BY ticker, form_type ORDER BY ticker, form_type"
                ).fetchall()
        except psycopg.Error as e:
            raise database_error("Failed to retrieve database statistics", e) from None

        filing_count = 0
        form_breakdown: dict[str, int] = {}
        ticker_data: dict[str, dict[str, Any]] = {}
        for ticker, form_type, filings, chunks in rows:
            filings, chunks = int(filings), int(chunks)
            filing_count += filings
            form_breakdown[form_type] = form_breakdown.get(form_type, 0) + filings
            data = ticker_data.setdefault(ticker, {"filings": 0, "chunks": 0, "forms": []})
            data["filings"] += filings
            data["chunks"] += chunks
            data["forms"].append(form_type)

        # Already in ticker order: the query sorts and dicts keep insertion order.
        ticker_breakdown = [
            TickerStatistics(
                ticker=ticker,
                filings=data["filings"],
                chunks=data["chunks"],
                forms=sorted(data["forms"]),
            )
            for ticker, data in ticker_data.items()
        ]
        return DatabaseStatistics(
            filing_count=filing_count,
            tickers=list(ticker_data.keys()),
            form_breakdown=dict(sorted(form_breakdown.items())),
            ticker_breakdown=ticker_breakdown,
        )

    # ------------------------------------------------------------------
    # Task history (persistence for completed/failed/cancelled tasks)
    # ------------------------------------------------------------------

    def save_task_history(
        self,
        task_id: str,
        *,
        status: str,
        tickers: list[str],
        form_types: list[str],
        results: list[dict[str, Any]],
        error: str | None = None,
        started_at: str | None = None,
        completed_at: str | None = None,
        filings_done: int = 0,
        filings_skipped: int = 0,
        filings_failed: int = 0,
    ) -> None:
        """Persist a completed task's metadata.

        Called by ``TaskManager`` just before pruning the in-memory entry.
        Saving the same task again replaces its row.

        Privacy controls applied here:

        - **Ticker stripping:** When ``TASK_HISTORY_PERSIST_TICKERS`` is
          ``false`` (the default), the ``tickers`` column stores ``null``
          instead of the actual ticker list.  This prevents research-target
          patterns from being persisted to disk.
        - **Error scrubbing:** Ticker symbols and accession numbers are
          removed from ``error`` text before storage, regardless of the
          ticker-persist setting (error messages can leak identifiers even
          when tickers are stripped).
        """
        persist_tickers = get_settings().database.task_history_persist_tickers

        # Privacy: strip tickers when not explicitly opted in.
        tickers_json = Jsonb(tickers) if persist_tickers else None

        # Privacy: scrub error messages of ticker/accession references.
        scrubbed_error = _scrub_error_message(error, tickers) if error else None

        try:
            with ingest_transaction(self._pool) as conn:
                conn.execute(
                    """
                    INSERT INTO task_history
                        (task_id, status, tickers, form_types, results, error,
                         started_at, completed_at,
                         filings_done, filings_skipped, filings_failed)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (task_id) DO UPDATE SET
                        status = EXCLUDED.status,
                        tickers = EXCLUDED.tickers,
                        form_types = EXCLUDED.form_types,
                        results = EXCLUDED.results,
                        error = EXCLUDED.error,
                        started_at = EXCLUDED.started_at,
                        completed_at = EXCLUDED.completed_at,
                        filings_done = EXCLUDED.filings_done,
                        filings_skipped = EXCLUDED.filings_skipped,
                        filings_failed = EXCLUDED.filings_failed
                    """,
                    (
                        task_id,
                        status,
                        tickers_json,
                        Jsonb(form_types),
                        Jsonb(results),
                        scrubbed_error,
                        _timestamp(started_at),
                        _timestamp(completed_at),
                        filings_done,
                        filings_skipped,
                        filings_failed,
                    ),
                )
        except psycopg.Error as e:
            raise database_error("Failed to save task history", e) from None
        logger.debug("Persisted task history: %s", task_id[:8])

    def get_task_history(self, task_id: str) -> dict[str, Any] | None:
        """Retrieve a persisted task by ID.

        Returns a dict matching the ``TaskStatus`` schema fields, or
        ``None`` if the task was never persisted.
        """
        try:
            with self._pool.connection() as conn:
                row = conn.execute(
                    "SELECT task_id, status, tickers, form_types, results, error, "
                    "started_at, completed_at, filings_done, filings_skipped, filings_failed "
                    "FROM task_history WHERE task_id = %s",
                    (task_id,),
                ).fetchone()
        except psycopg.Error as e:
            raise database_error("Failed to retrieve task history", e) from None
        if row is None:
            return None
        return {
            "task_id": row[0],
            "status": row[1],
            "tickers": row[2] or [],
            "form_types": row[3],
            "results": row[4],
            "error": row[5],
            "started_at": _iso(row[6]),
            "completed_at": _iso(row[7]),
            "filings_done": row[8],
            "filings_skipped": row[9],
            "filings_failed": row[10],
        }

    def prune_task_history(self, max_age_days: int | None = None) -> int:
        """Remove task history entries older than *max_age_days*.

        When *max_age_days* is ``None`` (the default), the value is read
        from ``TASK_HISTORY_RETENTION_DAYS``.  When the effective value
        is ``0``, pruning is skipped entirely (keep indefinitely).

        Returns the number of entries removed (``0`` when skipped).
        """
        if max_age_days is None:
            max_age_days = get_settings().database.task_history_retention_days

        if max_age_days <= 0:
            return 0  # 0 = keep indefinitely

        try:
            with self._pool.connection() as conn:
                removed = conn.execute(
                    "DELETE FROM task_history WHERE completed_at IS NOT NULL "
                    "AND completed_at < now() - make_interval(days => %s)",
                    (max_age_days,),
                ).rowcount
        except psycopg.Error as e:
            raise database_error("Failed to prune task history", e) from None
        if removed:
            logger.info(
                "Pruned %d task history entries older than %d days",
                removed,
                max_age_days,
            )
        return removed

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_record(row: tuple[Any, ...]) -> FilingRecord:
        """Convert a ``filings`` row (``_FILING_COLUMNS`` order) to a FilingRecord."""
        filing_date: date = row[3]
        return FilingRecord(
            id=row[0],
            ticker=row[1],
            form_type=row[2],
            filing_date=filing_date.isoformat(),
            accession_number=row[4],
            chunk_count=row[5],
            ingested_at=_iso(row[6]) or "",
        )
