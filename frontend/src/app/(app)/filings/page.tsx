"use client";

// Filings — list, filter, delete.
//
// Everybody signed in reads the list: `GET /api/filings/` with an optional
// `ticker` / `form_type` query. Filings are shared, so only admins delete, one by
// its button or several ticked rows at once (owner, 2026-12-30). The page hides
// those from everybody else; the backend refuses them whatever a page shows.
//
// Paginated (F17): the backend returns the whole
// `DB_MAX_FILINGS`-bounded registry when `limit` is omitted (10 000 rows
// in B/C), so this page always sends `limit` + `offset`. The server
// resolves sort + page in SQL with a stable tie-breaker, so pages never
// skip or repeat a row.
//
// We refresh after every deletion so the displayed page stays
// consistent with the registry. Every delete asks first. Ticks never leave
// the page they were made on, so nobody deletes a row they cannot see.

import {
  useCallback,
  useEffect,
  useId,
  useMemo,
  useState,
  type FormEvent,
  type JSX,
} from "react";

import { ConfirmDialog } from "@/components/confirm-dialog";
import { Skeleton } from "@/components/skeleton";
import {
  ApiError,
  deleteFiling,
  deleteFilingsByIds,
  listFilings,
} from "@/lib/api";
import type { FilingListResponse, FilingSchema } from "@/lib/api-types";
import { useIsAdmin } from "@/lib/use-is-admin";

// Rows per page. Each request asks for one extra row so "is there a next
// page?" is known exactly: the response's `total` counts the rows
// *returned* (a page size when paginating), never the registry, so it
// cannot answer that — and must never be shown as the corpus size.
const FILINGS_PAGE_SIZE = 100;

type LoadState =
  | { kind: "loading" }
  | { kind: "ready"; rows: FilingSchema[]; hasNext: boolean }
  | { kind: "error"; message: string };

interface Filters {
  ticker: string;
  form_type: string;
}

export default function FilingsPage(): JSX.Element {
  const [filters, setFilters] = useState<Filters>({ ticker: "", form_type: "" });
  const [applied, setApplied] = useState<Filters>({ ticker: "", form_type: "" });
  const [state, setState] = useState<LoadState>({ kind: "loading" });
  // Zero-based page index into the applied filters' result set.
  const [page, setPage] = useState(0);
  const isAdmin = useIsAdmin();
  // Accession numbers: the ticked rows, and what the open dialog asks about.
  const [ticked, setTicked] = useState<ReadonlySet<string>>(new Set());
  const [pendingDelete, setPendingDelete] = useState<string[] | null>(null);
  const [deleting, setDeleting] = useState(false);
  const [actionError, setActionError] = useState<string | null>(null);

  const tickerId = useId();
  const formTypeId = useId();

  // Bump on every action (delete) that needs a refresh. The effect below
  // refetches whenever `refreshTick` or the applied filters change.
  const [refreshTick, setRefreshTick] = useState(0);
  const reload = useCallback(() => {
    setRefreshTick((n) => n + 1);
  }, []);

  useEffect(() => {
    let cancelled = false;
    void (async () => {
      try {
        const data: FilingListResponse = await listFilings({
          ticker: applied.ticker !== "" ? applied.ticker : undefined,
          form_type: applied.form_type !== "" ? applied.form_type : undefined,
          limit: FILINGS_PAGE_SIZE + 1,
          offset: page * FILINGS_PAGE_SIZE,
        });
        if (cancelled) {
          return;
        }
        setTicked(new Set());
        if (data.filings.length === 0 && page > 0) {
          // A delete emptied the last page — step back one page.
          setPage(page - 1);
          return;
        }
        setState({
          kind: "ready",
          rows: data.filings.slice(0, FILINGS_PAGE_SIZE),
          hasNext: data.filings.length > FILINGS_PAGE_SIZE,
        });
      } catch (exc) {
        if (cancelled) {
          return;
        }
        const message =
          exc instanceof ApiError ? exc.message : "Could not load filings.";
        setState({ kind: "error", message });
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [applied.form_type, applied.ticker, page, refreshTick]);

  const handleFilterSubmit = useCallback(
    (event: FormEvent<HTMLFormElement>) => {
      event.preventDefault();
      setApplied({
        ticker: filters.ticker.trim().toUpperCase(),
        form_type: filters.form_type.trim().toUpperCase(),
      });
      // New filters → new result set; start from its first page.
      setPage(0);
    },
    [filters.form_type, filters.ticker],
  );

  const handleConfirmDelete = useCallback(async () => {
    if (pendingDelete === null || deleting) {
      return;
    }
    setDeleting(true);
    setActionError(null);
    try {
      const [only] = pendingDelete;
      if (pendingDelete.length === 1 && only !== undefined) {
        await deleteFiling(only);
      } else {
        await deleteFilingsByIds(pendingDelete);
      }
      setPendingDelete(null);
      reload();
    } catch (exc) {
      setPendingDelete(null);
      const message =
        exc instanceof ApiError
          ? `${exc.message}${exc.hint !== undefined ? ` ${exc.hint}` : ""}`
          : "Delete failed.";
      setActionError(message);
    } finally {
      setDeleting(false);
    }
  }, [deleting, pendingDelete, reload]);

  const rows = useMemo<FilingSchema[]>(
    () => (state.kind === "ready" ? state.rows : []),
    [state],
  );
  const chosen = rows
    .map((row) => row.accession_number)
    .filter((accession) => ticked.has(accession));
  const hasNext = state.kind === "ready" && state.hasNext;
  const firstRow = page * FILINGS_PAGE_SIZE + 1;
  const lastRow = page * FILINGS_PAGE_SIZE + rows.length;

  return (
    <div className="space-y-6">
      <header className="space-y-1">
        <h1 className="text-2xl font-semibold tracking-tight">Filings</h1>
        <p className="text-sm text-slate-600">
          Everything that has been ingested, for everybody here.
          {isAdmin ? " Remove what is no longer needed." : ""}
        </p>
      </header>

      <form
        onSubmit={handleFilterSubmit}
        className="flex flex-wrap items-end gap-4 rounded-lg border border-slate-200 bg-white p-4 shadow-sm"
        aria-label="Filing filters"
      >
        <div className="flex-1 min-w-[12rem] space-y-1">
          <label
            htmlFor={tickerId}
            className="block text-xs font-medium uppercase tracking-wide text-slate-500"
          >
            Ticker
          </label>
          <input
            id={tickerId}
            type="text"
            value={filters.ticker}
            onChange={(event) => {
              setFilters({ ...filters, ticker: event.target.value });
            }}
            maxLength={16}
            placeholder="AAPL"
            className="w-full rounded border border-slate-300 px-3 py-1.5 text-sm uppercase focus:border-slate-500 focus:outline-none"
          />
        </div>
        <div className="flex-1 min-w-[12rem] space-y-1">
          <label
            htmlFor={formTypeId}
            className="block text-xs font-medium uppercase tracking-wide text-slate-500"
          >
            Form type
          </label>
          <input
            id={formTypeId}
            type="text"
            value={filters.form_type}
            onChange={(event) => {
              setFilters({ ...filters, form_type: event.target.value });
            }}
            maxLength={16}
            placeholder="10-K"
            className="w-full rounded border border-slate-300 px-3 py-1.5 text-sm uppercase focus:border-slate-500 focus:outline-none"
          />
        </div>
        <button
          type="submit"
          className="rounded bg-slate-900 px-3 py-1.5 text-sm font-medium text-white hover:bg-slate-800"
        >
          Apply filters
        </button>
      </form>

      {actionError !== null ? (
        <p
          className="rounded border border-red-200 bg-red-50 px-3 py-2 text-sm text-red-700"
          role="alert"
        >
          {actionError}
        </p>
      ) : null}

      <section
        aria-labelledby="filings-table-heading"
        className="rounded-lg border border-slate-200 bg-white shadow"
      >
        <h2
          id="filings-table-heading"
          className="border-b border-slate-200 px-4 py-3 text-sm font-medium text-slate-700"
        >
          {state.kind !== "ready" || rows.length === 0
            ? "Filings"
            : page === 0 && !hasNext
              ? // The whole result set fits on one page: an exact count.
                `${rows.length.toLocaleString()} filing${rows.length === 1 ? "" : "s"}`
              : `Showing ${firstRow.toLocaleString()}–${lastRow.toLocaleString()}`}
        </h2>
        {state.kind === "loading" ? (
          <div className="px-4 py-6">
            <Skeleton rows={5} label="Loading filings…" />
          </div>
        ) : null}
        {state.kind === "error" ? (
          <p
            className="px-4 py-6 text-sm text-red-700"
            role="alert"
          >
            {state.message}
          </p>
        ) : null}
        {state.kind === "ready" && rows.length === 0 ? (
          <p className="px-4 py-6 text-sm text-slate-500">
            No filings match the current filters.
          </p>
        ) : null}
        {isAdmin && chosen.length > 0 ? (
          <div className="flex items-center gap-4 border-b border-slate-200 bg-slate-50 px-4 py-2 text-sm">
            <span className="text-slate-700" role="status">
              {chosen.length.toLocaleString()} selected
            </span>
            <button
              type="button"
              onClick={() => {
                setPendingDelete(chosen);
                setActionError(null);
              }}
              className="rounded border border-red-300 px-2 py-1 text-xs text-red-700 hover:bg-red-50"
            >
              Delete selected
            </button>
          </div>
        ) : null}
        {state.kind === "ready" && rows.length > 0 ? (
          <div className="overflow-x-auto">
            <table className="w-full divide-y divide-slate-200 text-sm">
              <thead className="bg-slate-50">
                <tr>
                  {isAdmin ? (
                    <th className="px-4 py-2 text-left">
                      <input
                        type="checkbox"
                        aria-label="Select every filing on this page"
                        checked={chosen.length === rows.length}
                        onChange={(event) => {
                          setTicked(
                            new Set(
                              event.target.checked
                                ? rows.map((row) => row.accession_number)
                                : [],
                            ),
                          );
                        }}
                      />
                    </th>
                  ) : null}
                  <th className="px-4 py-2 text-left font-medium text-slate-600">
                    Ticker
                  </th>
                  <th className="px-4 py-2 text-left font-medium text-slate-600">
                    Form
                  </th>
                  <th className="px-4 py-2 text-left font-medium text-slate-600">
                    Filed
                  </th>
                  <th className="px-4 py-2 text-left font-medium text-slate-600">
                    Accession
                  </th>
                  <th className="px-4 py-2 text-right font-medium text-slate-600">
                    Chunks
                  </th>
                  {isAdmin ? (
                    <th className="px-4 py-2 text-right font-medium text-slate-600">
                      {/* delete column */}
                    </th>
                  ) : null}
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200">
                {rows.map((row) => (
                  <tr key={row.accession_number}>
                    {isAdmin ? (
                      <td className="px-4 py-2">
                        <input
                          type="checkbox"
                          aria-label={`Select ${row.accession_number}`}
                          checked={ticked.has(row.accession_number)}
                          onChange={(event) => {
                            const next = new Set(ticked);
                            if (event.target.checked) {
                              next.add(row.accession_number);
                            } else {
                              next.delete(row.accession_number);
                            }
                            setTicked(next);
                          }}
                        />
                      </td>
                    ) : null}
                    <td className="px-4 py-2 font-mono text-slate-900">
                      {row.ticker}
                    </td>
                    <td className="px-4 py-2 text-slate-700">{row.form_type}</td>
                    <td className="px-4 py-2 text-slate-700">
                      {row.filing_date}
                    </td>
                    <td className="px-4 py-2 font-mono text-xs text-slate-700">
                      {row.accession_number}
                    </td>
                    <td className="px-4 py-2 text-right text-slate-700">
                      {row.chunk_count.toLocaleString()}
                    </td>
                    {isAdmin ? (
                      <td className="px-4 py-2 text-right">
                        <button
                          type="button"
                          onClick={() => {
                            setPendingDelete([row.accession_number]);
                            setActionError(null);
                          }}
                          className="rounded border border-red-300 px-2 py-1 text-xs text-red-700 hover:bg-red-50"
                        >
                          Delete
                        </button>
                      </td>
                    ) : null}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : null}
        {state.kind === "ready" && (page > 0 || hasNext) ? (
          <nav
            aria-label="Filings pages"
            className="flex items-center justify-between border-t border-slate-200 px-4 py-3 text-sm"
          >
            <button
              type="button"
              onClick={() => {
                setPage((n) => Math.max(0, n - 1));
              }}
              disabled={page === 0}
              className="rounded border border-slate-300 px-3 py-1 text-slate-700 hover:bg-slate-100 disabled:opacity-50"
            >
              Previous
            </button>
            <span className="text-slate-600">Page {(page + 1).toLocaleString()}</span>
            <button
              type="button"
              onClick={() => {
                setPage((n) => n + 1);
              }}
              disabled={!hasNext}
              className="rounded border border-slate-300 px-3 py-1 text-slate-700 hover:bg-slate-100 disabled:opacity-50"
            >
              Next
            </button>
          </nav>
        ) : null}
      </section>

      {pendingDelete !== null ? (
        <ConfirmDialog
          title={
            pendingDelete.length === 1
              ? "Delete this filing?"
              : `Delete ${pendingDelete.length.toLocaleString()} filings?`
          }
          confirmLabel={
            pendingDelete.length === 1
              ? "Delete"
              : `Delete ${pendingDelete.length.toLocaleString()} filings`
          }
          busy={deleting}
          onConfirm={() => {
            void handleConfirmDelete();
          }}
          onCancel={() => setPendingDelete(null)}
        >
          {pendingDelete.length === 1 ? (
            <p>
              <span className="font-mono text-slate-900">{pendingDelete[0]}</span>
            </p>
          ) : null}
          <p>
            Filings are shared: nobody here can search or cite{" "}
            {pendingDelete.length === 1 ? "it" : "them"} any more. To undo this,
            somebody has to ingest {pendingDelete.length === 1 ? "it" : "them"}{" "}
            again.
          </p>
        </ConfirmDialog>
      ) : null}
    </div>
  );
}
