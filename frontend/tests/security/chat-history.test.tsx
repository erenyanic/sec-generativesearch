// Stored chats (D10, D134): what leaves the browser, and what the chat page does with it.
//
// The page runs against `FakeBackend`, which keeps the encrypted turns like the real
// routes do. "A reload" here takes the page away and brings it back at its address;
// that the vault itself survives one is in `user-vault.test.ts` and the end-to-end test.

import {
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import ChatPage from "@/app/(app)/chat/page";
import {
  exportConversations,
  listConversations,
  readConversation,
  storeTurn,
  type ChatTurn,
} from "@/lib/chat-history";
import { loginUser, resetLocalState } from "@/lib/user-vault";
import { base64UrlToBytes } from "@/lib/vault-crypto";
import { finalFrame, sseFrame, streamingResponse } from "./_sse-harness";
import { FakeBackend, installIndexedDb, makeAccount } from "./_vault-harness";

const PASSWORD = "seven quiet grey harbours"; // pragma: allowlist secret

const PLAN = {
  raw_query: "q",
  detected_language: "en",
  query_en: "q",
  tickers: ["AAPL"],
  form_types: ["10-K"],
  date_range: null,
  intent: "lookup",
  suggested_answer_mode: "concise",
};

const CITATION = {
  chunk_id: "c1",
  ticker: "AAPL",
  form_type: "10-K",
  filing_date: "2025-10-31",
  accession_number: "0000320193-25-000079",
  section_path: "Item 1A",
  text_span: "The quoted passage.",
  similarity: 0.9,
  display_index: 1,
};

/** Also answers questions: "answer to <question>". */
class ChatBackend extends FakeBackend {
  private asked = "";

  protected override handle(url: string, init: RequestInit): Response {
    if (url === "/api/admin/rag/plan") {
      this.asked = (JSON.parse(init.body as string) as { query: string }).query;
      return new Response(
        JSON.stringify({ plan: PLAN, provider: "openai", model: "gpt-test" }),
      );
    }
    if (url === "/api/admin/rag/stream") {
      this.sent.push({
        route: "POST rag/stream",
        body: JSON.parse(init.body as string) as Record<string, unknown>,
      });
      return streamingResponse([
        sseFrame("citation", CITATION),
        finalFrame(`answer to ${this.asked}`),
      ]);
    }
    return super.handle(url, init);
  }

  stored(username = "pat"): number[] {
    return [...(this.chats.get(username)?.values() ?? [])].map((t) => t.length);
  }
}

function turn(query: string, change: Partial<ChatTurn> = {}): ChatTurn {
  return {
    id: crypto.randomUUID(),
    query,
    answer: `answer to ${query}`,
    citations: [CITATION],
    provider: "openai",
    model: "gpt-test",
    tokenTotal: 3,
    costUsd: 0.01,
    refused: false,
    ...change,
  };
}

let backend: ChatBackend;

beforeEach(async () => {
  window.history.replaceState(null, "", "/chat");
  installIndexedDb();
  backend = new ChatBackend();
  backend.add(await makeAccount(PASSWORD));
  await loginUser("pat", PASSWORD);
});

afterEach(() => {
  cleanup();
  resetLocalState();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

async function ask(question: string): Promise<void> {
  const user = userEvent.setup();
  await user.type(screen.getByLabelText(/your message/i), question);
  await user.click(screen.getByRole("button", { name: /^Send$/ }));
  await screen.findByText(`answer to ${question}`);
}

const chats = (): HTMLElement => screen.getByRole("region", { name: "Your chats" });

function reload(): void {
  cleanup();
  render(<ChatPage />);
}

describe("what leaves the browser", () => {
  it("[D10] sends a turn only encrypted, and only its owner's key opens it", async () => {
    const id = crypto.randomUUID();
    const one = turn("SECRET-QUESTION");
    await storeTurn(id, one, true);
    const [body] = backend.bodies(`POST chats/${id}/turns`);
    expect(Object.keys(body ?? {}).sort()).toEqual([
      "answer",
      "question",
      "starts",
      "turn_id",
    ]);
    for (const field of ["question", "answer"]) {
      const text = new TextDecoder("latin1").decode(
        base64UrlToBytes(body?.[field] as string),
      );
      expect(text).not.toMatch(/SECRET|answer to|AAPL|openai/);
    }
    expect((await readConversation(id)).turns).toEqual([one]);

    // The same records in somebody else's hands.
    backend.add(await makeAccount(PASSWORD, undefined, { userId: 2, username: "sam" }));
    backend.chats.set("sam", backend.chats.get("pat")!);
    resetLocalState();
    await loginUser("sam", PASSWORD);
    const { conversations } = await listConversations();
    expect(conversations[0]?.title).toBeNull();
    const [unreadable] = (await readConversation(id)).turns;
    expect(unreadable).toMatchObject({ unreadable: true, query: "", answer: "" });
  });

  it("[D10] a turn moved to another conversation or swapped on the server does not open", async () => {
    const [a, b] = [crypto.randomUUID(), crypto.randomUUID()];
    await storeTurn(a, turn("one"), true);
    await storeTurn(a, turn("two"), false);
    const own = backend.chats.get("pat")!;
    const [one, two] = own.get(a)!;
    own.set(b, [one!]);
    own.set(a, [{ ...one!, answer: two!.answer }, two!]);
    expect((await readConversation(b)).turns[0]?.unreadable).toBe(true);
    const [mixed, intact] = (await readConversation(a)).turns;
    expect([mixed?.unreadable, intact?.query]).toEqual([true, "two"]);
  });

  it("[D10] shortens quoted passages, never the answer, when a turn is too large", async () => {
    const id = crypto.randomUUID();
    const passage = { ...CITATION, text_span: "é".repeat(60_000) };
    const large = turn("large", {
      answer: "a".repeat(40_000),
      citations: [CITATION, ...Array.from({ length: 49 }, () => passage)],
    });
    await storeTurn(id, large, true);
    const [body] = backend.bodies(`POST chats/${id}/turns`);
    expect(base64UrlToBytes(body?.answer as string).length).toBeLessThanOrEqual(512 * 1024);
    const [back] = (await readConversation(id)).turns;
    expect(back?.answer).toBe(large.answer);
    expect(back?.citations).toHaveLength(50);
    expect(back?.citations[0]).toEqual(CITATION);
    expect(back?.citations[1]?.text_span).toMatch(/^é+…$/);
  });

  it("[D8] stores and reads nothing once the vault is locked", async () => {
    resetLocalState();
    const before = backend.sent.length;
    await expect(storeTurn(crypto.randomUUID(), turn("x"), true)).rejects.toThrow(/locked/);
    expect(backend.sent).toHaveLength(before);
  });
});

describe("the export", () => {
  it("[D65] holds every conversation in clear and in order, and says what did not open", async () => {
    const [long, short] = [crypto.randomUUID(), crypto.randomUUID()];
    for (let i = 1; i <= 23; i += 1) {
      await storeTurn(long, turn(`q${i.toString()}`), i === 1);
    }
    await storeTurn(short, turn("other"), true);
    backend.chats.get("pat")!.get(long)![22]!.answer = "AQ";
    const progress = vi.fn();
    backend.sent.length = 0;
    const { conversations } = await exportConversations(progress);
    const byId = new Map(conversations.map((c) => [c.id, c.turns]));
    expect(byId.get(long)?.map((t) => t.query)).toEqual([
      ...Array.from({ length: 22 }, (_, i) => `q${(i + 1).toString()}`),
      undefined,
    ]);
    expect(byId.get(long)?.at(-1)).toEqual({
      asked_at: "2026-12-28T12:00:00Z",
      unreadable: true,
    });
    expect(byId.get(short)).toEqual([
      {
        asked_at: "2026-12-28T12:00:00Z",
        query: "other",
        answer: "answer to other",
        citations: [CITATION],
        provider: "openai",
        model: "gpt-test",
        tokenTotal: 3,
        costUsd: 0.01,
        refused: false,
      },
    ]);
    expect(progress).toHaveBeenLastCalledWith(1, 2);
    // Reading is all it does: nothing in clear goes back to the server.
    expect(backend.sent.filter((r) => !r.route.startsWith("GET chats"))).toEqual([]);
    expect(backend.sent.filter((r) => JSON.stringify(r.body) !== "{}")).toEqual([]);
  });

  it("[D65] waits when the server asks to slow down, and goes on", async () => {
    await storeTurn(crypto.randomUUID(), turn("one"), true);
    vi.useFakeTimers();
    try {
      backend.down = { status: 429, error: "rate_limited" };
      const exported = exportConversations(vi.fn());
      await vi.advanceTimersByTimeAsync(10_500);
      backend.down = null;
      await vi.advanceTimersByTimeAsync(10_000);
      expect((await exported).conversations).toHaveLength(1);
    } finally {
      vi.useRealTimers();
    }
  });

  it("[D65] the button saves a file and leaves no address of it behind", async () => {
    await storeTurn(crypto.randomUUID(), turn("saved"), true);
    const files: Blob[] = [];
    const create = vi.spyOn(URL, "createObjectURL").mockImplementation((file) => {
      files.push(file as Blob);
      return "blob:chats";
    });
    const revoke = vi.spyOn(URL, "revokeObjectURL").mockReturnValue(undefined);
    const names: string[] = [];
    vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(function (
      this: HTMLAnchorElement,
    ) {
      names.push(`${this.download} ${this.href}`);
    });
    const timers = vi.spyOn(globalThis, "setTimeout");
    render(<ChatPage />);
    fireEvent.click(await within(chats()).findByRole("button", { name: "Export all" }));
    await waitFor(() => {
      expect(create).toHaveBeenCalledOnce();
    });
    expect(names).toEqual([
      expect.stringMatching(/^chats-\d{4}-\d\d-\d\d\.json blob:chats$/),
    ]);
    const saved = JSON.parse(await files[0]!.text()) as { conversations: unknown[] };
    expect(saved.conversations).toHaveLength(1);
    const later = timers.mock.calls.find(([, ms]) => ms === 60_000)?.[0] as () => void;
    later();
    expect(revoke).toHaveBeenCalledWith("blob:chats");
  });
});

describe("the chat page", () => {
  it("[D10] a conversation survives a reload and goes on where it was", async () => {
    render(<ChatPage />);
    await ask("first");
    await ask("second");
    await waitFor(() => {
      expect(backend.stored()).toEqual([2]);
    });
    const address = window.location.search;
    expect(address).toMatch(/^\?c=[0-9a-f-]{36}$/);

    reload();
    await screen.findByText("answer to second");
    expect(screen.getAllByText("answer to first")).toHaveLength(1);
    expect(screen.getAllByText(/Sources \(1\)/)).toHaveLength(2);
    await ask("third");
    const history = backend.bodies("POST rag/stream").at(-1)?.history;
    expect(history).toEqual([
      { query: "first", answer: "answer to first" },
      { query: "second", answer: "answer to second" },
    ]);
    await waitFor(() => {
      expect(backend.stored()).toEqual([3]);
    });
    expect(window.location.search).toBe(address);
  });

  it("[D10] lists conversations by their first question and opens one", async () => {
    render(<ChatPage />);
    const user = userEvent.setup();
    await ask("about apples");
    await within(chats()).findByText("about apples");
    await user.click(screen.getByRole("button", { name: "New chat" }));
    expect(window.location.search).toBe("");
    await ask("about pears");
    await within(chats()).findByText("about pears");
    expect(backend.stored()).toEqual([1, 1]);

    await user.click(within(chats()).getByRole("button", { name: /^about apples/ }));
    await screen.findByText("answer to about apples");
    expect(screen.queryByText("answer to about pears")).not.toBeInTheDocument();
  });

  it("[D10] a deleted conversation is gone from the page, the list and the server", async () => {
    render(<ChatPage />);
    const user = userEvent.setup();
    await ask("delete me");
    const remove = await within(chats()).findByRole("button", { name: /^Delete “delete me”/ });
    await user.click(remove);
    await user.click(screen.getByRole("button", { name: "Keep" }));
    expect(backend.stored()).toEqual([1]);

    await user.click(remove);
    await user.click(screen.getByRole("button", { name: "Delete for good" }));
    await within(chats()).findByText("No stored chats.");
    expect(backend.stored()).toEqual([]);
    expect(screen.queryByText("answer to delete me")).not.toBeInTheDocument();
    expect(window.location.search).toBe("");
  });

  it("[D10] deletes all conversations after a confirmation", async () => {
    await storeTurn(crypto.randomUUID(), turn("one"), true);
    await storeTurn(crypto.randomUUID(), turn("two"), true);
    render(<ChatPage />);
    const user = userEvent.setup();
    await user.click(await within(chats()).findByRole("button", { name: "Delete all" }));
    expect(backend.stored()).toEqual([1, 1]);
    await user.click(screen.getByRole("button", { name: "Delete for good" }));
    await within(chats()).findByText("No stored chats.");
    expect(backend.stored()).toEqual([]);
  });

  it("[D10] does not bring back a conversation that another tab deleted", async () => {
    render(<ChatPage />);
    await ask("first");
    await waitFor(() => {
      expect(backend.stored()).toEqual([1]);
    });
    backend.chats.get("pat")!.clear();
    await ask("second");
    await screen.findByText(/deleted in another tab or browser/);
    const sent = backend.sent.filter((r) => r.route.endsWith("/turns")).length;
    await ask("third");
    expect(backend.stored()).toEqual([]);
    // The page stops trying: nothing of it leaves the browser any more.
    expect(backend.sent.filter((r) => r.route.endsWith("/turns"))).toHaveLength(sent);
    expect(screen.getByText(/New turns in it are not stored/)).toBeInTheDocument();
  });

  it("[D74] says when a turn is not stored, and stores all of them, in order, later", async () => {
    render(<ChatPage />);
    const user = userEvent.setup();
    const real = backend.chats;
    const broken = vi
      .spyOn(real, "get")
      .mockImplementation(() => {
        throw new TypeError("network");
      });
    await ask("first");
    await screen.findByText(/The latest turn is not stored yet/);
    await ask("second");
    broken.mockRestore();
    await user.click(screen.getByRole("button", { name: "Try again" }));
    await waitFor(() => {
      expect(backend.stored()).toEqual([2]);
    });
    await waitFor(() => {
      expect(screen.queryByText(/not stored yet/)).not.toBeInTheDocument();
    });
    const [id] = [...real.get("pat")!.keys()];
    expect((await readConversation(id!)).turns.map((t) => t.query)).toEqual([
      "first",
      "second",
    ]);
  });

  it("[D134] with the mode off it says so, stores nothing, and still deletes", async () => {
    await storeTurn(crypto.randomUUID(), turn("from before"), true);
    backend.chatsOff = true;
    render(<ChatPage />);
    await within(chats()).findByText("Your organisation does not store new chats.");
    await ask("unstored");
    await screen.findByText(/gone when you leave the page/);
    expect(backend.stored()).toEqual([1]);
    const user = userEvent.setup();
    await user.click(within(chats()).getByRole("button", { name: /^Delete “from before”/ }));
    await user.click(screen.getByRole("button", { name: "Delete for good" }));
    await waitFor(() => {
      expect(backend.stored()).toEqual([]);
    });
  });

  it("[D10] an address with a made-up conversation opens an empty page", async () => {
    window.history.replaceState(null, "", "/chat?c=not-an-id");
    render(<ChatPage />);
    await screen.findByText(/There is no such conversation/);
    expect(window.location.search).toBe("");
    await ask("works");
  });

  it("[D74] asks nothing in a conversation it could not open, and tries again", async () => {
    const id = crypto.randomUUID();
    await storeTurn(id, turn("first"), true);
    window.history.replaceState(null, "", `/chat?c=${id}`);
    backend.down = { status: 503, error: "database_unavailable" };
    render(<ChatPage />);
    await screen.findByText(/could not be opened/);
    const user = userEvent.setup();
    await user.type(screen.getByLabelText(/your message/i), "x");
    expect(screen.getByRole("button", { name: /^Send$/ })).toBeDisabled();
    backend.down = null;
    await user.click(screen.getByRole("button", { name: "Try again" }));
    await screen.findByText("answer to first");
    expect(screen.getByRole("button", { name: /^Send$/ })).toBeEnabled();
    // The same from the list, where the page was ready a moment ago.
    await user.click(screen.getByRole("button", { name: "Load the list again" }));
    await within(chats()).findByRole("button", { name: /^first/ });
    backend.down = { status: 503, error: "database_unavailable" };
    await user.click(within(chats()).getByRole("button", { name: /^first/ }));
    await screen.findByText(/could not be opened/);
    expect(screen.getByRole("button", { name: /^Send$/ })).toBeDisabled();
  });

  it("[D10] shows a long conversation from its end, with the rest a click away", async () => {
    const id = crypto.randomUUID();
    for (let i = 1; i <= 23; i += 1) {
      await storeTurn(id, turn(`q${i.toString()}`), i === 1);
    }
    // One record that no longer opens is shown as such, not left out.
    backend.chats.get("pat")!.get(id)![22]!.question = "AQ";
    window.history.replaceState(null, "", `/chat?c=${id}`);
    render(<ChatPage />);
    await screen.findByText("answer to q22");
    expect(screen.queryByText("answer to q3")).not.toBeInTheDocument();
    expect(screen.getByRole("listitem", { name: "Turn 23" })).toHaveTextContent(
      "This stored turn cannot be read.",
    );
    const user = userEvent.setup();
    await user.click(screen.getByRole("button", { name: "Show earlier turns (3)" }));
    await screen.findByText("answer to q1");
    expect(screen.getByRole("listitem", { name: "Turn 1" })).toHaveTextContent("q1");
    expect(screen.queryByRole("button", { name: /Show earlier/ })).not.toBeInTheDocument();
    await ask("next");
    const history = backend.bodies("POST rag/stream").at(-1)?.history as unknown[];
    expect(history).toHaveLength(10);
    expect(history.at(-1)).toEqual({ query: "q22", answer: "answer to q22" });
  });
});
