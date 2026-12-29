// The list of a person's stored conversations: open one, delete one, delete all, or
// save all of them to a file.
//
// Titles are decrypted here, in the browser, and rendered as text only.

import { useCallback, useEffect, useState, type JSX } from "react";

import { Skeleton } from "@/components/skeleton";
import { ApiError } from "@/lib/api";
import {
  deleteAllConversations,
  deleteConversation,
  exportConversations,
  listConversations,
  type ConversationSummary,
} from "@/lib/chat-history";

const UNREADABLE = "This conversation cannot be read";

interface HistoryPanelProps {
  /** The conversation on the page, if it is stored. */
  currentId: string | null;
  /** Changes when the list has to be read again. */
  version: number;
  onOpen: (id: string) => void;
  /** Called after a deletion with the conversation's ID, or `null` for all. */
  onDeleted: (id: string | null) => void;
}

export function HistoryPanel({
  currentId,
  version,
  onOpen,
  onDeleted,
}: HistoryPanelProps): JSX.Element {
  const [rows, setRows] = useState<ConversationSummary[] | null>(null);
  const [total, setTotal] = useState(0);
  const [storing, setStoring] = useState(true);
  const [problem, setProblem] = useState<string | null>(null);
  // What the dialog asks about: one conversation, or all of them.
  const [asking, setAsking] = useState<ConversationSummary | "all" | null>(null);
  const [deleting, setDeleting] = useState(false);
  const [attempt, setAttempt] = useState(0);
  const [exporting, setExporting] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    void (async () => {
      try {
        const page = await listConversations();
        if (!cancelled) {
          setRows(page.conversations);
          setTotal(page.total);
          setStoring(page.storing);
          setProblem(null);
        }
      } catch (exc) {
        if (!cancelled) {
          setProblem(failure("Your chats could not be listed.", exc));
        }
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [version, attempt]);

  const showMore = useCallback(async () => {
    const known = rows ?? [];
    try {
      const page = await listConversations(known.length);
      const ids = new Set(known.map((row) => row.id));
      setRows([...known, ...page.conversations.filter((row) => !ids.has(row.id))]);
      setTotal(page.total);
    } catch (exc) {
      setProblem(failure("Your chats could not be listed.", exc));
    }
  }, [rows]);

  const handleExport = useCallback(async () => {
    setExporting("Reading your chats…");
    try {
      const chats = await exportConversations((done, all) => {
        setExporting(`${done.toString()} of ${all.toString()} chats read…`);
      });
      saveAsFile(
        JSON.stringify(chats, null, 2),
        `chats-${chats.exported_at.slice(0, 10)}.json`,
      );
      setProblem(null);
    } catch (exc) {
      setProblem(failure("Your chats could not be exported.", exc));
    } finally {
      setExporting(null);
    }
  }, []);

  const handleDelete = useCallback(async () => {
    if (asking === null) {
      return;
    }
    setDeleting(true);
    try {
      if (asking === "all") {
        await deleteAllConversations();
        onDeleted(null);
      } else {
        await deleteConversation(asking.id);
        onDeleted(asking.id);
      }
      setProblem(null);
    } catch (exc) {
      setProblem(failure("Nothing was deleted.", exc));
    } finally {
      setDeleting(false);
      setAsking(null);
      setAttempt((n) => n + 1);
    }
  }, [asking, onDeleted]);

  return (
    <section
      aria-label="Your chats"
      className="space-y-3 rounded-lg border border-slate-200 bg-white p-4 shadow"
    >
      <div className="flex items-baseline justify-between gap-2">
        <h2 className="text-sm font-semibold text-slate-800">Your chats</h2>
        {total > 0 ? (
          <div className="flex gap-2">
            <button
              type="button"
              onClick={() => {
                void handleExport();
              }}
              disabled={exporting !== null}
              title="Saves a file that anybody who has it can read"
              className="rounded border border-slate-300 px-2 py-1 text-xs text-slate-700 hover:bg-slate-100 disabled:opacity-50"
            >
              Export all
            </button>
            <button
              type="button"
              onClick={() => {
                setAsking("all");
              }}
              className="rounded border border-slate-300 px-2 py-1 text-xs text-slate-700 hover:bg-slate-100"
            >
              Delete all
            </button>
          </div>
        ) : null}
      </div>
      {exporting !== null ? (
        <p role="status" className="text-sm text-slate-600">
          {exporting}
        </p>
      ) : null}
      {problem !== null ? (
        <p role="alert" className="text-sm text-red-700">
          {problem}
        </p>
      ) : null}
      {!storing ? (
        <p className="text-sm text-slate-600">
          Your organisation does not store new chats.
        </p>
      ) : null}
      {rows === null ? (
        problem === null ? (
          <Skeleton rows={2} label="Loading your chats…" />
        ) : (
          <button
            type="button"
            onClick={() => {
              setAttempt((n) => n + 1);
            }}
            className="rounded border border-slate-300 px-2 py-1 text-xs text-slate-700 hover:bg-slate-100"
          >
            Load the list again
          </button>
        )
      ) : rows.length === 0 ? (
        <p className="text-sm text-slate-500">No stored chats.</p>
      ) : (
        <ul className="max-h-64 divide-y divide-slate-100 overflow-y-auto">
          {rows.map((row) => (
            <li key={row.id} className="flex items-center gap-2 py-1">
              <button
                type="button"
                onClick={() => {
                  onOpen(row.id);
                }}
                aria-current={row.id === currentId ? "true" : undefined}
                className={
                  "min-w-0 flex-1 rounded px-2 py-1 text-left text-sm hover:bg-slate-100 " +
                  (row.id === currentId ? "bg-slate-100 font-medium" : "")
                }
              >
                <span className="block truncate text-slate-800">
                  {row.title ?? UNREADABLE}
                </span>
                <span className="block text-xs text-slate-500">
                  {new Date(row.lastTurnAt).toLocaleString()} —{" "}
                  {row.turns.toString()} {row.turns === 1 ? "turn" : "turns"}
                </span>
              </button>
              <button
                type="button"
                onClick={() => {
                  setAsking(row);
                }}
                aria-label={`Delete “${row.title ?? UNREADABLE}”`}
                className="rounded border border-slate-300 px-2 py-1 text-xs text-slate-700 hover:bg-slate-100"
              >
                Delete
              </button>
            </li>
          ))}
        </ul>
      )}
      {rows !== null && rows.length < total ? (
        <button
          type="button"
          onClick={() => {
            void showMore();
          }}
          className="rounded border border-slate-300 px-2 py-1 text-xs text-slate-700 hover:bg-slate-100"
        >
          Show more
        </button>
      ) : null}

      {asking !== null ? (
        <div
          role="dialog"
          aria-modal="true"
          aria-label="Confirm chat deletion"
          className="fixed inset-0 z-10 flex items-center justify-center bg-slate-900/60 px-4"
        >
          <div className="w-full max-w-md rounded-lg bg-white p-6 shadow-xl">
            <h2 className="text-lg font-semibold tracking-tight">
              {asking === "all" ? "Delete all your chats?" : "Delete this chat?"}
            </h2>
            <p className="mt-2 break-words text-sm text-slate-600">
              {asking === "all"
                ? "Every stored conversation of yours will be deleted, also those that still wait for a forgotten password."
                : (asking.title ?? UNREADABLE)}{" "}
              This cannot be undone.
            </p>
            <div className="mt-4 flex justify-end gap-2">
              <button
                type="button"
                onClick={() => {
                  setAsking(null);
                }}
                disabled={deleting}
                className="rounded border border-slate-300 px-3 py-1.5 text-sm text-slate-700 hover:bg-slate-100 disabled:opacity-50"
              >
                Keep
              </button>
              <button
                type="button"
                onClick={() => {
                  void handleDelete();
                }}
                disabled={deleting}
                className="rounded bg-red-600 px-3 py-1.5 text-sm font-medium text-white hover:bg-red-500 disabled:opacity-50"
              >
                {deleting ? "Deleting…" : "Delete for good"}
              </button>
            </div>
          </div>
        </div>
      ) : null}
    </section>
  );
}

/** Hand the person a file. Not encrypted: it is theirs to keep. */
function saveAsFile(text: string, name: string): void {
  const url = URL.createObjectURL(new Blob([text], { type: "application/json" }));
  const link = document.createElement("a");
  link.href = url;
  link.download = name;
  link.click();
  setTimeout(() => {
    URL.revokeObjectURL(url);
  }, 60_000);
}

function failure(what: string, exc: unknown): string {
  return exc instanceof ApiError ? `${what} ${exc.message}` : what;
}
