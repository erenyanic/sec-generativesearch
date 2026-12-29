// One browser and its server, for the vault's tests.
//
// `FakeBackend` answers `fetch` like the real routes do (accounts, one session per
// browser, the unlocking piece, the check of the replaced nonce) and records every
// request body. `installIndexedDb` is a browser database that outlives a page.
// `openTab` loads the modules afresh: a page load, or a second tab, with nothing
// left of the last one's memory.

import { vi } from "vitest";

import {
  bytesToBase64Url,
  derivePasswordMaterial,
  DOMAINS,
  EMPTY_VAULT,
  encryptVault,
  importKey,
  lockDataKey,
  newDataKey,
  randomBytes,
  type VaultCleartext,
} from "@/lib/vault-crypto";

// PBKDF2 at 600 000 iterations is too slow for tests. The production code reads
// the count from the server's login-params response, so the fake one says 1 000.
export const TEST_ITERATIONS = 1_000;

export interface Account {
  readonly dataKey: Uint8Array;
  readonly params: {
    salt_m: string;
    kdf_algo: string;
    pbkdf2_iterations: number;
  };
  readonly proof: string;
  /** The answer to a sign-in. */
  readonly login: {
    user_id: number;
    username: string;
    ciphertext_vault: string;
    locked_data_key: string;
    vault_unlock: string;
    recovery_public_key: string | null;
  };
}

/** An enrolled account as the server knows it, and its data key as nobody does. */
export async function makeAccount(
  password: string,
  vault: VaultCleartext = EMPTY_VAULT,
  { userId = 1, username = "pat" } = {},
): Promise<Account> {
  const salt = randomBytes(16);
  const { authProof, kek } = await derivePasswordMaterial(
    password,
    salt,
    TEST_ITERATIONS,
  );
  const dataKey = newDataKey();
  return {
    dataKey,
    params: {
      salt_m: bytesToBase64Url(salt),
      kdf_algo: "pbkdf2-sha256",
      pbkdf2_iterations: TEST_ITERATIONS,
    },
    proof: bytesToBase64Url(authProof),
    login: {
      user_id: userId,
      username,
      ciphertext_vault: bytesToBase64Url(
        await encryptVault(await importKey(dataKey), vault),
      ),
      locked_data_key: bytesToBase64Url(
        await lockDataKey(kek, DOMAINS.passwordCopy, dataKey),
      ),
      vault_unlock: bytesToBase64Url(randomBytes(32)),
      recovery_public_key: null,
    },
  };
}

function answer(status: number, body: unknown): Response {
  return new Response(JSON.stringify(body), { status });
}

const nonceOf = (vault: string): string => vault.slice(0, 18);

export interface StoredTurn {
  turn_id: string;
  created_at: string;
  question: string;
  answer: string;
}

/** Chats that a forgotten password set aside, with the credential that opens them. */
export interface SetAside {
  id: number;
  username: string;
  account: Account;
  turns: (Omit<StoredTurn, "created_at"> & { conversation_id: string })[];
}

export class FakeBackend {
  private readonly accounts = new Map<string, Account>();
  /** Stored chat turns, by username and conversation. */
  readonly chats = new Map<string, Map<string, StoredTurn[]>>();
  readonly former: SetAside[] = [];
  /** The organisation-wide mode is Off. */
  chatsOff = false;
  /** This browser's session. `null`: signed out, expired, ended by an admin. */
  session: { username: string; piece: string } | null = null;
  /** Answers every request with this status and code while set. */
  down: { status: number; error: string } | null = null;
  readonly sent: { route: string; body: Record<string, unknown> }[] = [];

  constructor() {
    vi.stubGlobal("fetch", (url: string, init: RequestInit = {}) =>
      Promise.resolve(this.handle(url, init)),
    );
  }

  add(account: Account): Account {
    this.accounts.set(account.login.username, account);
    return account;
  }

  account(username = "pat"): Account {
    const found = this.accounts.get(username);
    if (found === undefined) {
      throw new Error(`no account ${username}`);
    }
    return found;
  }

  /** The person used a reset link: *account* replaces theirs, and the chats wait. */
  recover(account: Account): void {
    const { username } = account.login;
    const chats = this.chats.get(username) ?? new Map<string, StoredTurn[]>();
    this.former.push({
      id: this.former.length + 1,
      username,
      account: this.account(username),
      turns: [...chats].flatMap(([conversation_id, turns]) =>
        turns.map(({ turn_id, question, answer: reply }) => ({
          conversation_id,
          turn_id,
          question,
          answer: reply,
        })),
      ),
    });
    chats.clear();
    this.add(account);
    this.session = null;
  }

  /** What another browser of the same person does to the stored account. */
  store(username: string, change: Partial<Account["login"]>): void {
    const old = this.account(username);
    this.accounts.set(username, { ...old, login: { ...old.login, ...change } });
  }

  bodies(route: string): Record<string, unknown>[] {
    return this.sent.filter((r) => r.route === route).map((r) => r.body);
  }

  private open(username: string): string {
    const piece = bytesToBase64Url(randomBytes(32));
    this.session = { username, piece };
    return piece;
  }

  protected handle(url: string, init: RequestInit): Response {
    const route = `${init.method ?? "GET"} ${url.replace("/api/admin/", "")}`;
    const body = JSON.parse((init.body as string | undefined) ?? "{}") as Record<
      string,
      unknown
    >;
    this.sent.push({ route, body });
    if (this.down !== null) {
      return answer(this.down.status, { error: this.down.error, message: "down" });
    }
    if (route === "POST auth/login-params") {
      const known = this.accounts.get(body.username as string);
      return answer(200, known?.params ?? [...this.accounts.values()][0]?.params);
    }
    if (route === "POST auth/login") {
      const account = this.accounts.get(body.username as string);
      if (account?.proof !== body.auth_proof) {
        return answer(401, { error: "login_refused", message: "Login refused." });
      }
      return answer(200, {
        ...account?.login,
        vault_unlock: this.open(body.username as string),
      });
    }
    if (route === "DELETE auth/session") {
      this.session = null;
      return answer(200, { cleared: true });
    }
    if (this.session === null) {
      return answer(401, { error: "session_required", message: "No session." });
    }
    const { username, piece } = this.session;
    const own = this.account(username);
    if (/^\w+ chats\/former\b/.test(route)) {
      return this.handleFormer(username, route, body);
    }
    if (/^\w+ chats\b/.test(route)) {
      return this.handleChats(username, route, body);
    }
    switch (route) {
      case "GET auth/vault":
        return answer(200, {
          user_id: own.login.user_id,
          username,
          ciphertext_vault: own.login.ciphertext_vault,
          vault_unlock: piece,
        });
      case "POST auth/vault": {
        const stored = atob(
          nonceOf(own.login.ciphertext_vault).replace(/-/g, "+").replace(/_/g, "/") + "AA",
        ).slice(1, 13);
        const replaced = atob(
          (body.replaces as string).replace(/-/g, "+").replace(/_/g, "/"),
        );
        if (stored !== replaced) {
          return answer(409, { error: "vault_changed", message: "Changed." });
        }
        this.store(username, { ciphertext_vault: body.ciphertext_vault as string });
        return answer(200, { updated: true });
      }
      case "POST auth/password": {
        if (own.proof !== body.auth_proof_old) {
          return answer(401, { error: "password_change_refused", message: "No." });
        }
        this.accounts.set(username, {
          dataKey: own.dataKey,
          params: {
            salt_m: body.salt_m as string,
            kdf_algo: "pbkdf2-sha256",
            pbkdf2_iterations: body.pbkdf2_iterations as number,
          },
          proof: body.auth_proof_new as string,
          login: { ...own.login, locked_data_key: body.locked_data_key as string },
        });
        return answer(200, { rotated: true, vault_unlock: this.open(username) });
      }
      case "POST auth/escrow":
        return answer(200, { stored: true });
      default:
        return answer(404, { error: "not_found", message: route });
    }
  }

  private handleFormer(
    username: string,
    route: string,
    body: Record<string, unknown>,
  ): Response {
    const own = this.former.filter((f) => f.username === username);
    if (route === "GET chats/former") {
      return answer(200, {
        former: own.map(({ id, account, turns }) => ({
          id,
          turns: turns.length,
          delete_at: "2027-01-20T12:00:00Z",
          ...account.params,
        })),
      });
    }
    const [, id, action = "", offset = "0"] =
      /former\/(\d+)(?:\/(\w+))?(?:\?offset=(\d+))?$/.exec(route) ?? [];
    const found = own.find((f) => f.id === Number(id));
    const forget = (): void => {
      if (found !== undefined) {
        this.former.splice(this.former.indexOf(found), 1);
      }
    };
    if (route.startsWith("DELETE")) {
      forget();
      return answer(200, { deleted_turns: found?.turns.length ?? 0 });
    }
    if (route.startsWith("GET")) {
      const from = Number(offset);
      return answer(200, {
        turns: found?.turns.slice(from, from + 20) ?? [],
        total: found?.turns.length ?? 0,
      });
    }
    if (found === undefined) {
      return answer(404, { error: "former_chats_gone", message: "Gone." });
    }
    if (action === "unlock") {
      return found.account.proof === body.auth_proof
        ? answer(200, { locked_data_key: found.account.login.locked_data_key })
        : answer(401, {
            error: "old_password_refused",
            message: "That is not the old password.",
          });
    }
    const chats = this.chats.get(username) ?? new Map<string, StoredTurn[]>();
    this.chats.set(username, chats);
    for (const { conversation_id, ...turn } of body.turns as SetAside["turns"]) {
      found.turns = found.turns.filter((t) => t.turn_id !== turn.turn_id);
      chats.set(conversation_id, [
        ...(chats.get(conversation_id) ?? []),
        { ...turn, created_at: "2026-11-01T12:00:00Z" },
      ]);
    }
    if (found.turns.length === 0) {
      forget();
    }
    return answer(200, { left: found.turns.length });
  }

  private handleChats(
    username: string,
    route: string,
    body: Record<string, unknown>,
  ): Response {
    const own = this.chats.get(username) ?? new Map<string, StoredTurn[]>();
    this.chats.set(username, own);
    const { pathname, searchParams } = new URL(
      route.slice(route.indexOf(" ") + 1),
      "http://test/",
    );
    const [, , id = ""] = pathname.split("/");
    const offset = Number(searchParams.get("offset"));
    const gone = answer(404, { error: "conversation_not_found", message: "Gone." });
    if (route.startsWith("GET") && id === "") {
      const rows = [...own].reverse().map(([conversation, turns]) => ({
        conversation_id: conversation,
        first_turn_id: turns[0]?.turn_id,
        question: turns[0]?.question,
        turns: turns.length,
        last_turn_at: turns.at(-1)?.created_at,
      }));
      return answer(200, {
        storing: !this.chatsOff,
        conversations: rows.slice(offset, offset + 50),
        total: rows.length,
      });
    }
    if (route.startsWith("GET")) {
      const turns = own.get(id) ?? [];
      const end = turns.length - offset;
      return turns.length === 0
        ? gone
        : answer(200, {
            turns: turns.slice(Math.max(0, end - 20), Math.max(0, end)),
            total: turns.length,
          });
    }
    if (route.startsWith("DELETE")) {
      const deleted = id === "" ? own.size : Number(own.has(id));
      if (id === "" && searchParams.get("confirm") !== "true") {
        return answer(400, { error: "confirmation_required", message: "No." });
      }
      if (id === "") {
        own.clear();
      } else {
        own.delete(id);
      }
      return answer(200, { deleted_turns: deleted });
    }
    if (this.chatsOff) {
      return answer(409, {
        error: "chat_history_off",
        message: "Your organisation does not store chats.",
      });
    }
    if (body.starts !== true && !own.has(id)) {
      return gone;
    }
    const turns = own.get(id) ?? [];
    if (!turns.some((turn) => turn.turn_id === body.turn_id)) {
      own.delete(id); // Last used, last in the map.
      own.set(id, [
        ...turns,
        {
          turn_id: body.turn_id as string,
          created_at: "2026-12-28T12:00:00Z",
          question: body.question as string,
          answer: body.answer as string,
        },
      ]);
    }
    return answer(201, { stored: true });
  }
}

export type BrowserDatabases = Map<string, Map<string, Map<string, unknown>>>;

/** A minimal IndexedDB: databases, stores, get, put and delete. */
export function installIndexedDb(): BrowserDatabases {
  const databases: BrowserDatabases = new Map();
  const later = (action: () => void): void => {
    setTimeout(action, 0);
  };
  vi.stubGlobal("indexedDB", {
    open(name: string) {
      const request: Record<string, unknown> & { result?: unknown } = {};
      later(() => {
        const isNew = !databases.has(name);
        const stores = databases.get(name) ?? new Map<string, Map<string, unknown>>();
        databases.set(name, stores);
        request.result = {
          createObjectStore: (store: string) => stores.set(store, new Map()),
          close: () => undefined,
          transaction(store: string) {
            const records = stores.get(store);
            if (records === undefined) {
              throw new Error("NotFoundError");
            }
            const transaction: { oncomplete?: () => void } = {};
            const done = (result: unknown): { result: unknown } => {
              later(() => transaction.oncomplete?.());
              return { result };
            };
            return Object.assign(transaction, {
              objectStore: () => ({
                get: (key: string) => done(records.get(key)),
                put: (value: unknown, key: string) =>
                  done(records.set(key, structuredClone(value))),
                delete: (key: string) => done(records.delete(key)),
              }),
            });
          },
        };
        if (isNew) {
          (request.onupgradeneeded as () => void)();
        }
        (request.onsuccess as () => void)();
      });
      return request;
    },
  });
  return databases;
}

type Tab = typeof import("@/lib/user-vault");

/** A page load: fresh modules, the same browser. */
export async function openTab(): Promise<Tab> {
  vi.resetModules();
  // `api` first: `user-vault`, `api` and `provider-keys` import each other.
  await import("@/lib/api");
  return import("@/lib/user-vault");
}
