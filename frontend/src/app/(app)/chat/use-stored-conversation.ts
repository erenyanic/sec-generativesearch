// The conversation on the chat page and its stored copy (D10).
//
// A committed turn appears at once and is stored behind it, in order. If storing
// fails, the turn stays on the page, the page says so, and the next turn or a click
// tries again. The address holds the conversation's random ID (`?c=…`), so a reload
// opens it again.
//
// A conversation deleted in another tab or browser does not come back: the server
// refuses its next turn, and from then on nothing of it is stored.

import { useCallback, useEffect, useRef, useState } from "react";

import { ApiError } from "@/lib/api";
import { readConversation, storeTurn, type ChatTurn } from "@/lib/chat-history";
import { isUnlocked } from "@/lib/user-vault";

const PARAM = "c";

export interface ChatProblem {
  message: string;
  /** Whether trying again can help. */
  retry: boolean;
}

/** One conversation. Replaced, never reused, so a late answer finds its own. */
interface Current {
  readonly id: string;
  /** The server has it, so the next turn does not start it. */
  stored: boolean;
  /** Turns on the page that are not stored yet, in order. */
  readonly waiting: ChatTurn[];
  storing: boolean;
  /** Deleted, or the organisation stores no chats: store nothing more of it. */
  closed: boolean;
}

function conversation(id: string = crypto.randomUUID(), stored = false): Current {
  return { id, stored, waiting: [], storing: false, closed: false };
}

/** The conversation a reload has to open again. */
function idInAddress(): string | null {
  if (typeof window === "undefined" || !isUnlocked()) {
    return null;
  }
  return new URL(window.location.href).searchParams.get(PARAM);
}

function showInAddress(id: string | null): void {
  const url = new URL(window.location.href);
  if (id === null) {
    url.searchParams.delete(PARAM);
  } else {
    url.searchParams.set(PARAM, id);
  }
  if (url.href !== window.location.href) {
    window.history.replaceState(null, "", url);
  }
}

function reason(exc: unknown): string {
  return exc instanceof ApiError ? exc.message : "The server did not answer.";
}

export interface StoredConversation {
  /** Its ID once the server has it, else `null`. */
  id: string | null;
  turns: ChatTurn[];
  /** How many older turns are stored but not on the page. */
  earlier: number;
  loading: boolean;
  /** Whether a question may be asked: not before the open conversation is shown. */
  ready: boolean;
  problem: ChatProblem | null;
  /** Counts what was stored, so the list of conversations knows when to look again. */
  version: number;
  commit: (turn: ChatTurn) => void;
  retry: () => void;
  open: (id: string) => void;
  showEarlier: () => void;
  /** Leave this conversation. `deleted`: store nothing more of it either. */
  startNew: (deleted?: boolean) => void;
}

export function useStoredConversation(): StoredConversation {
  const [wanted] = useState(idInAddress);
  const current = useRef<Current | null>(null);
  current.current ??=
    wanted === null ? conversation() : conversation(wanted, true);
  const [id, setId] = useState<string | null>(wanted);
  const [turns, setTurns] = useState<ChatTurn[]>([]);
  const [earlier, setEarlier] = useState(0);
  const [loading, setLoading] = useState(wanted !== null);
  const [ready, setReady] = useState(wanted === null);
  const [problem, setProblem] = useState<ChatProblem | null>(null);
  const [version, setVersion] = useState(0);

  const show = useCallback((next: Current) => {
    current.current = next;
    setId(next.stored ? next.id : null);
    setTurns([]);
    setEarlier(0);
    setLoading(false);
    setReady(!next.stored);
    setProblem(null);
  }, []);

  const store = useCallback(async (it: Current): Promise<void> => {
    if (it.storing || it.closed || !isUnlocked()) {
      return;
    }
    it.storing = true;
    let failed: ChatProblem | null = null;
    try {
      for (let next = it.waiting[0]; next !== undefined; next = it.waiting[0]) {
        await storeTurn(it.id, next, !it.stored);
        it.stored = true;
        it.waiting.shift();
      }
    } catch (exc) {
      const code = exc instanceof ApiError ? exc.code : null;
      if (code === "conversation_not_found") {
        it.closed = true;
        failed = {
          message:
            "This conversation was deleted in another tab or browser. New turns in it are not stored.",
          retry: false,
        };
      } else if (code === "chat_history_off") {
        it.closed = true;
        failed = {
          message: `${reason(exc)} This conversation is gone when you leave the page.`,
          retry: false,
        };
      } else {
        failed = {
          message: `The latest turn is not stored yet. ${reason(exc)}`,
          retry: true,
        };
      }
    } finally {
      it.storing = false;
    }
    setVersion((n) => n + 1);
    if (current.current === it) {
      setProblem(failed);
      if (it.stored && !it.closed) {
        setId(it.id);
        showInAddress(it.id);
      }
    }
  }, []);

  const commit = useCallback(
    (turn: ChatTurn) => {
      const it = current.current;
      if (it !== null) {
        setTurns((prev) => [...prev, turn]);
        it.waiting.push(turn);
        void store(it);
      }
    },
    [store],
  );

  const load = useCallback(
    async (it: Current): Promise<void> => {
      try {
        const page = await readConversation(it.id);
        if (current.current === it) {
          setTurns(page.turns);
          setEarlier(page.total - page.turns.length);
          setLoading(false);
          setReady(true);
        }
      } catch (exc) {
        if (current.current !== it) {
          return;
        }
        const gone =
          exc instanceof ApiError && (exc.status === 404 || exc.status === 422);
        if (gone) {
          show(conversation());
          showInAddress(null);
        }
        setLoading(false);
        setProblem({
          message: gone
            ? "There is no such conversation. It may have been deleted."
            : `The conversation could not be opened. ${reason(exc)}`,
          retry: !gone,
        });
      }
    },
    [show],
  );

  const open = useCallback(
    (id: string) => {
      const it = conversation(id, true);
      show(it);
      setLoading(true);
      showInAddress(id);
      void load(it);
    },
    [load, show],
  );

  const retry = useCallback(() => {
    const it = current.current;
    if (it !== null) {
      if (ready) {
        void store(it);
      } else {
        open(it.id);
      }
    }
  }, [open, ready, store]);

  const showEarlier = useCallback(() => {
    const it = current.current;
    if (it === null) {
      return;
    }
    void (async () => {
      try {
        const page = await readConversation(it.id, turns.length - it.waiting.length);
        if (current.current !== it) {
          return;
        }
        // Another tab may have added turns, so pages can overlap.
        const known = new Set(turns.map((turn) => turn.id));
        const older = page.turns.filter((turn) => !known.has(turn.id));
        setTurns((prev) => [...older, ...prev]);
        setEarlier((n) => (older.length === 0 ? 0 : Math.max(0, n - older.length)));
      } catch (exc) {
        if (current.current === it) {
          setProblem({
            message: `The earlier turns could not be loaded. ${reason(exc)}`,
            retry: false,
          });
        }
      }
    })();
  }, [turns]);

  const startNew = useCallback(
    (deleted = false) => {
      if (deleted && current.current !== null) {
        current.current.closed = true;
      }
      show(conversation());
      showInAddress(null);
    },
    [show],
  );

  useEffect(() => {
    if (wanted !== null && current.current?.id === wanted) {
      void load(current.current);
    }
  }, [load, wanted]);

  return {
    id,
    turns,
    earlier,
    loading,
    ready,
    problem,
    version,
    commit,
    retry,
    open,
    showEarlier,
    startNew,
  };
}
