"""Dual-store coordinator for the ChromaDB + PostgreSQL storage layer.

:class:`FilingStore` is the single seam that composes
:class:`ChromaDBClient` and :class:`MetadataRegistry` and enforces the
project's dual-store ordering rule.  The split is load-bearing:

- ChromaDB owns the chunks and their embeddings (big, slow, most
  likely to fail).
- PostgreSQL owns the filing-level record (small, fast, source of truth
  for "does this filing exist?").

Two store paths are supported — the choice is the caller's:

- **Default (``register_if_new=False``)** — carry-over pattern from
  ``cli/ingest.py`` / ``api/tasks.py``: **ChromaDB first, then PostgreSQL**.
  A PostgreSQL failure rolls back the ChromaDB write so a retry does not
  produce duplicate vectors.  The caller is responsible for
  pre-checking duplicates (usually
  :meth:`MetadataRegistry.get_existing_accessions` before embedding)
  — the default path does not protect against two concurrent writers
  targeting the same accession.  Pre-check makes that case
  unreachable, which is cheaper than the extra round-trip a
  store-layer check would cost.

- **Atomic (``register_if_new=True``)** — PostgreSQL claims the accession
  first (via :meth:`MetadataRegistry.register_filing_if_new`, which
  holds its internal lock across check-and-insert), then ChromaDB
  writes.  The order inversion is deliberate: it is the only way to
  keep concurrent writers from corrupting each other via
  rollback-by-accession on ChromaDB, since ChromaDB's ``add()``
  silently no-ops duplicate IDs rather than raising, so a losing
  writer's rollback in the default path would delete a winning
  writer's chunks.  On a ChromaDB failure after PostgreSQL claim, the
  PostgreSQL row is rolled back.

Deletes follow the ChromaDB-first order unconditionally — it mirrors
the "drop the expensive side first" intent of the write path and
keeps the two paths symmetric.  If ChromaDB delete fails, PostgreSQL is
left untouched so the caller can retry the whole operation.  If PostgreSQL
delete fails after ChromaDB succeeded, the error propagates; PostgreSQL is
the source of truth, so an orphan PostgreSQL row is what a retry will
clean up (ChromaDB delete is idempotent on empty state).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sec_generative_search.core.exceptions import DatabaseError
from sec_generative_search.core.logging import get_logger
from sec_generative_search.core.types import EvictionReport

if TYPE_CHECKING:
    from sec_generative_search.database.client import ChromaDBClient
    from sec_generative_search.database.metadata import MetadataRegistry
    from sec_generative_search.pipeline.orchestrator import ProcessedFiling

logger = get_logger(__name__)


class FilingStore:
    """Coordinator that writes and deletes across both backing stores.

    The store owns no state of its own beyond references to its two
    collaborators.  Every wiring site (pipeline, CLI, API lifespan,
    tests) constructs :class:`FilingStore` directly over a
    pre-configured :class:`ChromaDBClient` and :class:`MetadataRegistry`
    — there is no factory and no lazy collaborator construction.

    Example:
        >>> from sec_generative_search.database import (
        ...     ChromaDBClient, FilingStore, MetadataRegistry,
        ... )
        >>> chroma = ChromaDBClient(stamp)
        >>> registry = MetadataRegistry()
        >>> store = FilingStore(chroma, registry)
        >>> stored = store.store_filing(processed_filing, register_if_new=True)
        >>> store.delete_filing("0000320193-23-000077")
    """

    def __init__(
        self,
        chroma: ChromaDBClient,
        registry: MetadataRegistry,
    ) -> None:
        """Wire the coordinator over its two collaborators.

        Both collaborators must already be initialised.  The store does
        not open, seal, or close either of them — its lifetime is a
        subset of theirs.

        Args:
            chroma: A stamped :class:`ChromaDBClient`.
            registry: A :class:`MetadataRegistry` on the process's
                PostgreSQL pool.
        """
        self._chroma = chroma
        self._registry = registry

    # ------------------------------------------------------------------
    # Write path
    # ------------------------------------------------------------------

    def store_filing(
        self,
        processed_filing: ProcessedFiling,
        *,
        register_if_new: bool = False,
    ) -> bool:
        """Persist a processed filing across both stores.

        See module docstring for the distinction between the two
        paths.  Both paths roll back the earlier step on failure so
        the dual-store state stays consistent.

        Args:
            processed_filing: Output from :class:`PipelineOrchestrator`.
                Must carry non-``None`` embeddings; ChromaDB's own
                ``store_filing`` enforces that, and this method
                preserves the rejection.
            register_if_new: When ``True``, take the atomic PostgreSQL-first
                path and treat duplicate accessions as a no-op
                (returns ``False``).  When ``False`` (the default),
                take the carry-over ChromaDB-first path and let any
                PostgreSQL duplicate rise as :class:`DatabaseError` — the
                caller is responsible for pre-checking.

        Returns:
            ``True`` when the filing was newly stored.  ``False`` only
            when ``register_if_new=True`` and the accession was
            already registered.

        Raises:
            DatabaseError: ChromaDB or PostgreSQL failed.  Whichever side
                succeeded first has been rolled back on a best-effort
                basis; rollback failures are logged at ``error`` but
                never shadow the original exception.
        """
        if register_if_new:
            return self._store_filing_atomic(processed_filing)
        self._store_filing_carry_over(processed_filing)
        return True

    def _store_filing_carry_over(self, processed_filing: ProcessedFiling) -> None:
        """ChromaDB first, then PostgreSQL (default path).

        Preserves the carry-over pattern from the legacy CLI / API
        ingest code.  A PostgreSQL failure triggers a ChromaDB rollback by
        accession so a retry is not blocked by orphan chunks.  Does
        **not** protect against concurrent writers targeting the same
        accession — the rollback would delete a winner's chunks
        because ChromaDB silently no-ops duplicate IDs on ``add()``.
        Callers that need concurrency safety must pass
        ``register_if_new=True`` instead.
        """
        accession = processed_filing.filing_id.accession_number

        self._chroma.store_filing(processed_filing)

        try:
            self._registry.register_filing(
                processed_filing.filing_id,
                processed_filing.ingest_result.chunk_count,
            )
        except DatabaseError:
            self._rollback_chroma(
                accession,
                reason="PostgreSQL register failed",
            )
            raise

    def _store_filing_atomic(self, processed_filing: ProcessedFiling) -> bool:
        """PostgreSQL first (atomic claim), then ChromaDB.

        ``register_filing_if_new`` is one ``INSERT … ON CONFLICT DO
        NOTHING``, so concurrent callers converge on exactly one
        winner.  A losing caller sees ``False`` and makes
        no ChromaDB write — the order inversion is what prevents the
        duplicate-ID no-op trap that the default path falls into.

        A ChromaDB failure after the PostgreSQL claim rolls back the
        PostgreSQL row so the caller can retry without leaving an orphan
        record.
        """
        accession = processed_filing.filing_id.accession_number

        registered = self._registry.register_filing_if_new(
            processed_filing.filing_id,
            processed_filing.ingest_result.chunk_count,
        )
        if not registered:
            return False

        try:
            self._chroma.store_filing(processed_filing)
        except DatabaseError:
            self._rollback_registry(
                accession,
                reason="ChromaDB store failed after PostgreSQL claim",
            )
            raise

        return True

    # ------------------------------------------------------------------
    # Delete path
    # ------------------------------------------------------------------

    def delete_filing(self, accession_number: str) -> bool:
        """Remove a filing from both stores.

        Ordering mirrors the default write path — ChromaDB first,
        PostgreSQL second.  A ChromaDB failure leaves PostgreSQL untouched so
        the caller can retry.  A PostgreSQL failure after a successful
        ChromaDB delete propagates; PostgreSQL is the source of truth, so
        a retry targets a still-existing PostgreSQL row with an
        already-empty ChromaDB side (delete is idempotent on an empty
        collection slice).

        Args:
            accession_number: SEC accession number identifying the
                filing to remove.

        Returns:
            ``True`` when a PostgreSQL row was removed, ``False`` when the
            accession was not in the registry to begin with.  ChromaDB
            deletes are treated as idempotent and do not contribute to
            the return value.

        Raises:
            DatabaseError: Either store failed.
        """
        self._chroma.delete_filing(accession_number)
        return self._registry.remove_filing(accession_number)

    def delete_filings_batch(self, accession_numbers: list[str]) -> int:
        """Batch-delete filings across both stores.

        Same ordering and failure semantics as :meth:`delete_filing`.
        Uses the batch methods on both collaborators to collapse N
        round-trips to one (ChromaDB ``$in`` and PostgreSQL ``= ANY(…)``).

        Args:
            accession_numbers: Accession numbers to delete.  Empty
                lists short-circuit to ``0`` without touching either
                store.

        Returns:
            Number of PostgreSQL rows removed.

        Raises:
            DatabaseError: Either store failed.
        """
        if not accession_numbers:
            return 0

        self._chroma.delete_filings_batch(accession_numbers)
        return self._registry.remove_filings_batch(accession_numbers)

    def clear_all(self) -> tuple[int, int]:
        """Remove everything from both stores.

        ChromaDB first (drops and re-seals the collection to keep the
        stamp invariant intact), PostgreSQL second.  See
        :meth:`ChromaDBClient.clear_collection` for the re-seal
        rationale.

        Returns:
            ``(chunks_removed, filings_removed)`` — chunk count from
            ChromaDB and row count from PostgreSQL.

        Raises:
            DatabaseError: Either store failed.
        """
        chunks_removed = self._chroma.clear_collection()
        filings_removed = self._registry.clear_all()
        return chunks_removed, filings_removed

    def evict_expired(self, max_age_days: int) -> EvictionReport:
        """Drop filings older than the cutoff from both stores.

        Composes :meth:`MetadataRegistry.list_expired_filings` (read)
        with :meth:`delete_filings_batch` (write), so all of the
        existing ChromaDB-first ordering and rollback semantics are
        inherited verbatim — a ChromaDB failure leaves the PostgreSQL rows
        untouched and the caller can retry idempotently.

        Empty-list short-circuits without touching either store and
        returns a zero report (success, nothing to evict).  This is
        the expected hot path on a healthy retention sweep.

        Args:
            max_age_days: Cutoff age in days; must be strictly
                positive.  Forwarded to
                :meth:`MetadataRegistry.list_expired_filings`, which
                rejects ``<= 0`` with :class:`ValueError` — eviction
                is disabled at the *settings* layer (set
                ``DB_RETENTION_MAX_AGE_DAYS=0``), not by passing zero
                here.

        Returns:
            :class:`EvictionReport` carrying the filing count, chunk
            count (summed from the registry's ``chunk_count`` column
            for the listed filings), and the cutoff applied.

        Raises:
            ValueError: ``max_age_days <= 0``.
            DatabaseError: Either store failed during the batched delete.
        """
        expired = self._registry.list_expired_filings(max_age_days)
        if not expired:
            return EvictionReport(
                filings_evicted=0,
                chunks_evicted=0,
                max_age_days=max_age_days,
            )

        accessions = [record.accession_number for record in expired]
        chunks_total = sum(record.chunk_count for record in expired)

        filings_removed = self.delete_filings_batch(accessions)

        if filings_removed != len(accessions):
            # Defensive: registry listed N rows, but the delete removed
            # M (M != N).  The most plausible cause is a parallel evictor
            # racing on the same cutoff; log and report what was actually
            # removed so an operator can correlate against another job.
            logger.warning(
                "Eviction count mismatch: listed %d filings, removed %d "
                "(concurrent eviction or external delete?)",
                len(accessions),
                filings_removed,
            )

        logger.info(
            "Evicted %d filing(s) older than %d days (%d chunk(s))",
            filings_removed,
            max_age_days,
            chunks_total,
        )
        return EvictionReport(
            filings_evicted=filings_removed,
            chunks_evicted=chunks_total,
            max_age_days=max_age_days,
        )

    # ------------------------------------------------------------------
    # Internal rollback helpers
    # ------------------------------------------------------------------

    def _rollback_chroma(self, accession_number: str, *, reason: str) -> None:
        """Best-effort ChromaDB rollback for a failed PostgreSQL step.

        Any :class:`DatabaseError` raised by the rollback is swallowed
        and logged at ``error``.  The caller re-raises the original
        failure so the root cause wins — a rollback failure is a
        secondary symptom, never the root cause.
        """
        try:
            self._chroma.delete_filing(accession_number)
            logger.info(
                "Rolled back ChromaDB chunks for %s (%s)",
                accession_number,
                reason,
            )
        except DatabaseError as exc:
            logger.error(
                "Rollback failed for %s after %s — ChromaDB may hold "
                "orphan chunks that the next delete will clean up: %s",
                accession_number,
                reason,
                exc.message,
            )

    def _rollback_registry(self, accession_number: str, *, reason: str) -> None:
        """Best-effort PostgreSQL rollback for a failed ChromaDB step."""
        try:
            self._registry.remove_filing(accession_number)
            logger.info(
                "Rolled back PostgreSQL registration for %s (%s)",
                accession_number,
                reason,
            )
        except DatabaseError as exc:
            logger.error(
                "Rollback failed for %s after %s — PostgreSQL may hold an "
                "orphan row that the next delete will clean up: %s",
                accession_number,
                reason,
                exc.message,
            )
