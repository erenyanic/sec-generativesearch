// "I remember my old password": the chats that a forgotten password locked (D10, D65).
//
// Shown only while something waits. The old password goes no further than the key it
// makes (`restoreFormerChats`); the field is emptied the moment it is used.

import { useEffect, useId, useState, type FormEvent, type JSX } from "react";

import { ConfirmDialog } from "@/components/confirm-dialog";
import {
  deleteFormerChats,
  listFormerChats,
  restoreFormerChats,
  type FormerChats,
} from "@/lib/chat-history";
import { describeError } from "@/lib/describe-error";

const turnsOf = (n: number): string => `${n.toString()} ${n === 1 ? "turn" : "turns"}`;

export function FormerChatsPanel({
  version,
  onChanged,
}: {
  /** Changes when the server has to be asked again. */
  version: number;
  /** Called when chats came back. */
  onChanged: () => void;
}): JSX.Element | null {
  const [waiting, setWaiting] = useState<FormerChats[]>([]);
  const [attempt, setAttempt] = useState(0);
  const [result, setResult] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    listFormerChats().then(
      (found) => {
        if (!cancelled) {
          setWaiting(found);
        }
      },
      () => {
        // The list of chats beside this one says what is wrong.
      },
    );
    return () => {
      cancelled = true;
    };
  }, [version, attempt]);

  if (waiting.length === 0 && result === null) {
    return null;
  }
  return (
    <section
      aria-label="Chats from before your password was reset"
      className="space-y-3 rounded-lg border border-amber-200 bg-amber-50 p-4 shadow"
    >
      <h2 className="text-sm font-semibold text-amber-900">
        Chats from before your password was reset
      </h2>
      {result !== null ? (
        <p role="status" className="text-sm text-amber-900">
          {result}
        </p>
      ) : null}
      {waiting.map((former) => (
        <Waiting
          key={former.id}
          former={former}
          onDone={(message, restored) => {
            setResult(message);
            setAttempt((n) => n + 1);
            if (restored) {
              onChanged();
            }
          }}
        />
      ))}
    </section>
  );
}

function Waiting({
  former,
  onDone,
}: {
  former: FormerChats;
  onDone: (message: string, restored: boolean) => void;
}): JSX.Element {
  const [password, setPassword] = useState("");
  const [busy, setBusy] = useState(false);
  const [done, setDone] = useState(0);
  const [problem, setProblem] = useState<string | null>(null);
  const [asking, setAsking] = useState(false);
  const id = useId();
  const until = new Date(former.delete_at).toLocaleString();

  const handleSubmit = async (event: FormEvent<HTMLFormElement>): Promise<void> => {
    event.preventDefault();
    if (busy) {
      return;
    }
    const old = password;
    setPassword("");
    setProblem(null);
    setDone(0);
    setBusy(true);
    let restored = 0;
    try {
      const unreadable = await restoreFormerChats(former, old, (n) => {
        restored = n;
        setDone(n);
      });
      onDone(
        unreadable === 0
          ? "Your old chats are back in the list."
          : `Your old chats are back in the list, except ${turnsOf(unreadable)} that cannot be read.`,
        true,
      );
    } catch (exc) {
      if (restored > 0) {
        onDone(
          `${turnsOf(restored)} came back, then it stopped. ${describeError(exc)} Enter the old password again to go on.`,
          true,
        );
      } else {
        setProblem(`Nothing came back. ${describeError(exc)}`);
      }
    } finally {
      setBusy(false);
    }
  };

  const handleDelete = async (): Promise<void> => {
    setBusy(true);
    try {
      await deleteFormerChats(former);
      onDone("Those old chats are deleted.", false);
    } catch (exc) {
      setProblem(`Nothing was deleted. ${describeError(exc)}`);
    } finally {
      setBusy(false);
      setAsking(false);
    }
  };

  return (
    <form
      aria-label="Bring old chats back"
      onSubmit={(event) => {
        void handleSubmit(event);
      }}
      className="space-y-2"
    >
      <p className="text-sm text-amber-900">
        {turnsOf(former.turns)} can only be opened with the password you had
        then. <strong>They will be deleted on {until}.</strong> If you remember
        that password, enter it to bring them back.
      </p>
      <div className="flex flex-wrap items-end gap-2">
        <div className="space-y-1">
          <label
            htmlFor={id}
            className="block text-sm font-medium text-amber-900"
          >
            Old password
          </label>
          <input
            id={id}
            type="password"
            value={password}
            onChange={(event) => {
              setPassword(event.target.value);
            }}
            // Not "current-password": a browser would fill in the new one.
            autoComplete="off"
            required
            disabled={busy}
            className="rounded border border-amber-300 bg-white px-3 py-1.5 text-sm focus:border-amber-500 focus:outline-none"
          />
        </div>
        <button
          type="submit"
          disabled={busy || password === ""}
          className="rounded bg-slate-900 px-3 py-1.5 text-sm font-medium text-white hover:bg-slate-800 disabled:opacity-50"
        >
          {busy && !asking ? "Bringing them back…" : "Bring them back"}
        </button>
        <button
          type="button"
          disabled={busy}
          onClick={() => {
            setAsking(true);
          }}
          className="rounded border border-amber-300 bg-white px-3 py-1.5 text-sm text-amber-900 hover:bg-amber-100 disabled:opacity-50"
        >
          Delete them now
        </button>
      </div>
      {busy && done > 0 ? (
        <p role="status" className="text-sm text-amber-900">
          {done.toString()} of {turnsOf(former.turns)}. Keep this page open.
        </p>
      ) : null}
      {problem !== null ? (
        <p role="alert" className="text-sm text-red-700">
          {problem}
        </p>
      ) : null}
      {asking ? (
        <ConfirmDialog
          title="Delete these old chats?"
          confirmLabel="Delete for good"
          busy={busy}
          onConfirm={() => {
            void handleDelete();
          }}
          onCancel={() => {
            setAsking(false);
          }}
        >
          <p>
            {turnsOf(former.turns)} from before your password was reset. This
            cannot be undone, even with the old password.
          </p>
        </ConfirmDialog>
      ) : null}
    </form>
  );
}
