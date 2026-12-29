// "I remember my old password" (D10, D65; WI-2.8): what the browser asks for, what it
// sends, and what the chat page says while old chats wait.

import { cleanup, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import ChatPage from "@/app/(app)/chat/page";
import {
  listConversations,
  listFormerChats,
  readConversation,
  restoreFormerChats,
  storeTurn,
  type ChatTurn,
} from "@/lib/chat-history";
import { loginUser, resetLocalState } from "@/lib/user-vault";
import {
  base64UrlToBytes,
  decryptChatText,
  DOMAINS,
  importKey,
} from "@/lib/vault-crypto";
import { FakeBackend, installIndexedDb, makeAccount } from "./_vault-harness";

const OLD = "seven quiet grey harbours"; // pragma: allowlist secret
const NEW = "nine loud orange mountains"; // pragma: allowlist secret

function turn(query: string, answer = `answer to ${query}`): ChatTurn {
  return {
    id: crypto.randomUUID(),
    query,
    answer,
    citations: [],
    provider: "openai",
    model: "gpt-test",
    tokenTotal: 3,
    costUsd: null,
    refused: false,
  };
}

let backend: FakeBackend;
let conversation: string;

/** Two conversations under the old password, then a reset and a sign-in. */
beforeEach(async () => {
  window.history.replaceState(null, "", "/chat");
  installIndexedDb();
  backend = new FakeBackend();
  backend.add(await makeAccount(OLD));
  await loginUser("pat", OLD);
  conversation = crypto.randomUUID();
  await storeTurn(conversation, turn("SECRET-one"), true);
  await storeTurn(conversation, turn("SECRET-two"), false);
  await storeTurn(crypto.randomUUID(), turn("SECRET-three"), true);
  resetLocalState();
  backend.recover(await makeAccount(NEW));
  await loginUser("pat", NEW);
  backend.sent.length = 0;
});

afterEach(() => {
  cleanup();
  resetLocalState();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

const everythingSent = (): string => JSON.stringify(backend.sent);

describe("bringing old chats back", () => {
  it("[D65] encrypts them under the present key, and no password or key leaves", async () => {
    const [former] = await listFormerChats();
    const old = backend.former[0]!.account;
    const progress = vi.fn();
    expect(await restoreFormerChats(former!, OLD, progress)).toBe(0);
    expect(progress).toHaveBeenLastCalledWith(3);
    expect(await listFormerChats()).toEqual([]);
    expect((await readConversation(conversation)).turns.map((t) => t.query)).toEqual([
      "SECRET-one",
      "SECRET-two",
    ]);

    const [sent] = backend.bodies("POST chats/former/1/turns");
    const [first] = sent?.turns as { turn_id: string; question: string }[];
    const place = { conversationId: conversation, turnId: first!.turn_id };
    const opens = async (key: Uint8Array): Promise<string | null> =>
      decryptChatText(
        await importKey(key),
        DOMAINS.chatQuestion,
        place,
        base64UrlToBytes(first!.question),
      ).catch(() => null);
    expect(await opens(backend.account().dataKey)).toBe("SECRET-one");
    expect(await opens(old.dataKey)).toBeNull();
    for (const secret of ["SECRET", OLD, NEW, btoa(OLD)]) {
      expect(everythingSent()).not.toContain(secret);
    }
    expect(backend.bodies("POST chats/former/1/unlock")).toEqual([
      { auth_proof: old.proof },
    ]);
  });

  it("[D65] a wrong password brings nothing back and asks for no turn", async () => {
    const [former] = await listFormerChats();
    await expect(restoreFormerChats(former!, NEW, vi.fn())).rejects.toMatchObject({
      code: "old_password_refused",
    });
    expect(backend.sent.map((r) => r.route)).toEqual([
      "GET chats/former",
      "POST chats/former/1/unlock",
    ]);
  });

  it("[D65] leaves behind what does not open, and only that, over many pages", async () => {
    const waiting = backend.former[0]!;
    const [bad, ...good] = waiting.turns;
    // 49 turns, the 1st and the 26th altered on the server.
    const more = Array.from({ length: 46 }, () => good[0]!);
    waiting.turns = [{ ...bad!, answer: "AQ" }, ...good, ...more];
    waiting.turns[25] = { ...good[0]!, question: "AQ", turn_id: crypto.randomUUID() };
    // The copies share one ID, so the server would drop them all at once.
    waiting.turns = waiting.turns.map((t, i) => ({ ...t, index: i }));
    const kept: number[] = [];
    vi.stubGlobal("fetch", (url: string, init: RequestInit = {}) => {
      const path = url.replace("/api/admin/chats/former/1/", "");
      const rows = waiting.turns as ((typeof waiting.turns)[number] & { index: number })[];
      if (path === "unlock") {
        return Promise.resolve(
          Response.json({ locked_data_key: waiting.account.login.locked_data_key }),
        );
      }
      if (init.method === "POST") {
        const back = (JSON.parse(init.body as string) as { turns: typeof rows }).turns;
        kept.push(...back.map((t) => t.index));
        waiting.turns = rows.filter((t) => !back.some((b) => b.index === t.index));
        return Promise.resolve(Response.json({ left: waiting.turns.length }));
      }
      const from = Number(path.split("offset=")[1]);
      return Promise.resolve(
        Response.json({ turns: rows.slice(from, from + 20), total: rows.length }),
      );
    });
    const former = { id: 1, turns: 49, delete_at: "", ...waiting.account.params };
    expect(await restoreFormerChats(former, OLD, vi.fn())).toBe(2);
    const all = Array.from({ length: 49 }, (_, i) => i);
    expect(kept).toEqual(all.filter((i) => i !== 0 && i !== 25));
    expect(waiting.turns).toHaveLength(2);
  });

  it("[D65] keeps every request below the server's limit", async () => {
    resetLocalState();
    backend.recover(await makeAccount(OLD));
    await loginUser("pat", OLD);
    const large = "é".repeat(200_000);
    for (let i = 0; i < 3; i += 1) {
      await storeTurn(crypto.randomUUID(), turn(`q${i.toString()}`, large), true);
    }
    resetLocalState();
    backend.recover(await makeAccount(NEW));
    await loginUser("pat", NEW);
    const former = (await listFormerChats()).at(-1)!;
    expect(former.turns).toBe(3);
    expect(await restoreFormerChats(former, OLD, vi.fn())).toBe(0);
    const bodies = backend.bodies(`POST chats/former/${former.id.toString()}/turns`);
    expect(bodies.map((b) => (b.turns as unknown[]).length)).toEqual([1, 1, 1]);
    for (const body of bodies) {
      expect(JSON.stringify(body).length).toBeLessThan(1024 * 1024);
    }
  });

  it("[D8] does nothing more once somebody else signs in in this tab", async () => {
    const [former] = await listFormerChats();
    backend.add(await makeAccount(NEW, undefined, { userId: 2, username: "sam" }));
    const theirs = restoreFormerChats(former!, OLD, vi.fn());
    await loginUser("sam", NEW);
    await theirs.catch(() => undefined);
    expect((await listConversations()).conversations).toEqual([]);
    expect(backend.chats.get("sam")?.size ?? 0).toBe(0);
  });
});

describe("the chat page", () => {
  const panel = (): Promise<HTMLElement> =>
    screen.findByRole("region", { name: /before your password was reset/ });

  it("[D65] says what waits and until when, and brings it back", async () => {
    render(<ChatPage />);
    const user = userEvent.setup();
    const box = within(await panel());
    const until = new Date("2027-01-20T12:00:00Z").toLocaleString();
    expect(box.getByText(`They will be deleted on ${until}.`)).toBeInTheDocument();
    const field = box.getByLabelText<HTMLInputElement>("Old password");
    expect([field.type, field.autocomplete]).toEqual(["password", "off"]);

    await user.type(field, "not the one");
    await user.click(box.getByRole("button", { name: "Bring them back" }));
    expect(await box.findByRole("alert")).toHaveTextContent("That is not the old password.");
    expect(field.value).toBe("");

    await user.type(field, OLD);
    await user.click(box.getByRole("button", { name: "Bring them back" }));
    await box.findByText("Your old chats are back in the list.");
    await waitFor(() => {
      expect(box.queryByLabelText("Old password")).not.toBeInTheDocument();
    });
    const list = within(screen.getByRole("region", { name: "Your chats" }));
    await list.findByText("SECRET-one");
    await list.findByText("SECRET-three");
  });

  it("[D65] deletes them at once, after asking; Escape is no and stays on the page", async () => {
    const back = vi.spyOn(window.history, "back").mockReturnValue(undefined);
    render(<ChatPage />);
    const user = userEvent.setup();
    const box = within(await panel());
    await user.click(box.getByRole("button", { name: "Delete them now" }));
    expect(screen.getByRole("button", { name: "Cancel" })).toHaveFocus();
    await user.keyboard("{Escape}");
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    expect(back).not.toHaveBeenCalled();
    expect(backend.former).toHaveLength(1);
    await user.click(box.getByRole("button", { name: "Delete them now" }));
    await user.click(screen.getByRole("button", { name: "Delete for good" }));
    await box.findByText("Those old chats are deleted.");
    expect(backend.former).toEqual([]);
  });

  it("[D65] shows nothing when nothing waits", async () => {
    backend.former.length = 0;
    render(<ChatPage />);
    await screen.findByText("No stored chats.");
    await waitFor(() => {
      expect(backend.bodies("GET chats/former")).toHaveLength(1);
    });
    expect(screen.queryByLabelText("Old password")).not.toBeInTheDocument();
  });
});
