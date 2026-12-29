// The signed-in person's stored chats (D10, D134).
//
// The server keeps one record per turn, a question and an answer, each encrypted here
// with the person's data key and bound to its conversation and turn. It sees who
// chatted, when, how often and how much, and none of the words. The formats are in
// `vault-crypto.ts`.
//
// A record that does not open (another data key, or altered on the server) is shown as
// unreadable, never left out silently, and can still be deleted.
//
// After a forgotten password the old chats wait on the server for it. Whoever still
// knows it brings them back here: opened with the old data key, encrypted again with
// the present one (`restoreFormerChats`).

import {
  addChatTurnRequest,
  ApiError,
  deleteAllChatsRequest,
  deleteChatRequest,
  deleteFormerChatsRequest,
  listChatsRequest,
  listFormerChatsRequest,
  readChatRequest,
  readFormerTurnsRequest,
  restoreFormerTurnsRequest,
  unlockFormerChatsRequest,
} from "@/lib/api";
import type {
  ChatTurnSchema,
  CitationSchema,
  FormerChatsSchema,
  FormerTurnSchema,
} from "@/lib/api-types";
import { chatKey } from "@/lib/user-vault";
import {
  base64UrlToBytes,
  bytesToBase64Url,
  decryptChatText,
  derivePasswordMaterial,
  DOMAINS,
  encryptChatText,
  importKey,
  openDataKey,
  type ChatPlace,
} from "@/lib/vault-crypto";

/** What is stored of an answer, encrypted, besides the question. */
interface StoredAnswer {
  answer: string;
  citations: CitationSchema[];
  provider: string;
  model: string;
  tokenTotal: number;
  /** Estimated cost in USD, or `null` when the model's price is unknown. */
  costUsd: number | null;
  refused: boolean;
}

/** One committed turn of a conversation. Never changed afterwards. */
export interface ChatTurn extends StoredAnswer {
  id: string;
  query: string;
  /** The stored record did not open; `query` and `answer` are empty. */
  unreadable?: boolean;
}

export interface ConversationSummary {
  id: string;
  /** Its oldest question, or `null` if that does not open. */
  title: string | null;
  turns: number;
  lastTurnAt: string;
}

/** The server's limit for an encrypted answer (`core/vault_formats.py`), less 29. */
const MAX_ANSWER_BYTES = 512 * 1024 - 29;

/**
 * The answer as stored text. An answer that cites very long tables can be larger than
 * the server takes; then the longest quoted passages are shortened, never the answer.
 */
function encodeAnswer(turn: ChatTurn): string {
  const { answer, citations, provider, model, tokenTotal, costUsd, refused } =
    turn;
  let text = "";
  for (const longest of [Infinity, 32_768, 8_192, 2_048, 512, 0]) {
    text = JSON.stringify({
      answer,
      citations: citations.map((c) =>
        c.text_span.length > longest
          ? { ...c, text_span: `${c.text_span.slice(0, longest)}…` }
          : c,
      ),
      provider,
      model,
      tokenTotal,
      costUsd,
      refused,
    } satisfies StoredAnswer);
    if (new TextEncoder().encode(text).length <= MAX_ANSWER_BYTES) {
      break;
    }
  }
  return text;
}

const UNREADABLE = {
  query: "",
  answer: "",
  citations: [],
  provider: "",
  model: "",
  tokenTotal: 0,
  costUsd: null,
  refused: false,
  unreadable: true,
} satisfies Omit<ChatTurn, "id">;

/** `null` if the record does not open. */
async function open(
  domain: typeof DOMAINS.chatQuestion | typeof DOMAINS.chatAnswer,
  place: ChatPlace,
  blob: string,
  key: CryptoKey = chatKey(),
): Promise<string | null> {
  try {
    return await decryptChatText(key, domain, place, base64UrlToBytes(blob));
  } catch {
    return null;
  }
}

/** A page of the conversations, the last used first. `offset` skips that many. */
export async function listConversations(offset = 0): Promise<{
  storing: boolean;
  conversations: ConversationSummary[];
  total: number;
}> {
  const page = await listChatsRequest(offset);
  const conversations = await Promise.all(
    page.conversations.map(async (row) => ({
      id: row.conversation_id,
      title: await open(
        DOMAINS.chatQuestion,
        { conversationId: row.conversation_id, turnId: row.first_turn_id },
        row.question,
      ),
      turns: row.turns,
      lastTurnAt: row.last_turn_at,
    })),
  );
  return { storing: page.storing, conversations, total: page.total };
}

async function openTurn(
  conversationId: string,
  row: ChatTurnSchema,
): Promise<ChatTurn> {
  const place = { conversationId, turnId: row.turn_id };
  const query = await open(DOMAINS.chatQuestion, place, row.question);
  const answer = await open(DOMAINS.chatAnswer, place, row.answer);
  if (query === null || answer === null) {
    return { ...UNREADABLE, id: row.turn_id };
  }
  // It opened, so this product wrote it: only this person's key could have.
  return { ...(JSON.parse(answer) as StoredAnswer), id: row.turn_id, query };
}

/** The newest turns of a conversation in the order asked. `offset` skips the newest. */
export async function readConversation(
  conversationId: string,
  offset = 0,
): Promise<{ turns: ChatTurn[]; total: number }> {
  const page = await readChatRequest(conversationId, offset);
  const turns = await Promise.all(
    page.turns.map((row) => openTurn(conversationId, row)),
  );
  return { turns, total: page.total };
}

/**
 * Store a turn. `starts` says that it is the first of its conversation; any other turn
 * is refused (`conversation_not_found`) if the conversation was deleted meanwhile.
 * Storing the same turn again changes nothing, so a failed call can be repeated.
 */
export async function storeTurn(
  conversationId: string,
  turn: ChatTurn,
  starts: boolean,
): Promise<void> {
  const key = chatKey();
  const place = { conversationId, turnId: turn.id };
  const [question, answer] = await Promise.all([
    encryptChatText(key, DOMAINS.chatQuestion, place, turn.query),
    encryptChatText(key, DOMAINS.chatAnswer, place, encodeAnswer(turn)),
  ]);
  await addChatTurnRequest(conversationId, {
    turn_id: turn.id,
    question: bytesToBase64Url(question),
    answer: bytesToBase64Url(answer),
    starts,
  });
}

export async function deleteConversation(conversationId: string): Promise<void> {
  await deleteChatRequest(conversationId);
}

export async function deleteAllConversations(): Promise<void> {
  await deleteAllChatsRequest();
}

// ---------------------------------------------------------------------------
// Many requests in a row
// ---------------------------------------------------------------------------

/** How long to wait when the server asks to slow down, and how often to ask again. */
const PAUSE_MS = 10_000;
const MAX_PAUSES = 30;

/** A long history takes more requests than a minute allows: wait and go on. */
async function patiently<T>(request: () => Promise<T>): Promise<T> {
  for (let pauses = 0; ; pauses += 1) {
    try {
      return await request();
    } catch (exc) {
      const slowDown = exc instanceof ApiError && exc.code === "rate_limited";
      if (!slowDown || pauses === MAX_PAUSES) {
        throw exc;
      }
      await new Promise((resolve) => setTimeout(resolve, PAUSE_MS));
    }
  }
}

// ---------------------------------------------------------------------------
// Export: everything a person has stored, in clear, for a file of their own (D65)
// ---------------------------------------------------------------------------

interface ExportedTurn extends Partial<Omit<ChatTurn, "id">> {
  asked_at: string;
}

export interface ChatExport {
  exported_at: string;
  conversations: { id: string; turns: ExportedTurn[] }[];
}

/**
 * All stored conversations, decrypted in this browser. A turn that does not open is
 * in it, marked `unreadable`. Chats that wait for a forgotten password are not.
 */
export async function exportConversations(
  onProgress: (done: number, total: number) => void,
): Promise<ChatExport> {
  const ids = new Set<string>();
  for (let offset = 0; ; ) {
    const page = await patiently(() => listChatsRequest(offset));
    page.conversations.forEach((row) => ids.add(row.conversation_id));
    offset += page.conversations.length;
    if (page.conversations.length === 0 || offset >= page.total) {
      break;
    }
  }
  const conversations: ChatExport["conversations"] = [];
  for (const id of ids) {
    onProgress(conversations.length, ids.size);
    const turns = new Map<string, ExportedTurn>();
    for (let offset = 0; ; ) {
      const page = await patiently(() => readOrNothing(id, offset));
      // The newest page comes first, each page in the order asked.
      const older = new Map<string, ExportedTurn>();
      for (const row of page.turns) {
        const { id: turnId, ...turn } = await openTurn(id, row);
        older.set(
          turnId,
          turn.unreadable === true
            ? { asked_at: row.created_at, unreadable: true }
            : { asked_at: row.created_at, ...turn },
        );
      }
      for (const [turnId, turn] of [...turns]) {
        turns.delete(turnId);
        older.set(turnId, turn);
      }
      older.forEach((turn, turnId) => turns.set(turnId, turn));
      offset += page.turns.length;
      if (page.turns.length === 0 || offset >= page.total) {
        break;
      }
    }
    if (turns.size > 0) {
      conversations.push({ id, turns: [...turns.values()] });
    }
  }
  return { exported_at: new Date().toISOString(), conversations };
}

/** A conversation deleted in another tab since it was listed has no turns. */
async function readOrNothing(
  id: string,
  offset: number,
): Promise<{ turns: ChatTurnSchema[]; total: number }> {
  try {
    return await readChatRequest(id, offset);
  } catch (exc) {
    if (exc instanceof ApiError && exc.code === "conversation_not_found") {
      return { turns: [], total: 0 };
    }
    throw exc;
  }
}

// ---------------------------------------------------------------------------
// Chats that wait for a forgotten password (D10, D65)
// ---------------------------------------------------------------------------

export type FormerChats = FormerChatsSchema;

/** What waits, the first to be deleted first. Empty for almost everybody. */
export async function listFormerChats(): Promise<FormerChats[]> {
  return (await listFormerChatsRequest()).former;
}

export async function deleteFormerChats(former: FormerChats): Promise<void> {
  await deleteFormerChatsRequest(former.id);
}

/** Below the server's limit for one request (`_RESTORE_BODY` in `api/policies.py`). */
const MAX_BATCH_CHARS = 1_000_000;
const MAX_BATCH_TURNS = 20;

function inBatches(turns: FormerTurnSchema[]): FormerTurnSchema[][] {
  const batches: FormerTurnSchema[][] = [];
  let chars = Infinity;
  for (const turn of turns) {
    const size = JSON.stringify(turn).length + 1;
    const last = batches.at(-1);
    if (
      last === undefined ||
      last.length === MAX_BATCH_TURNS ||
      chars + size > MAX_BATCH_CHARS
    ) {
      batches.push([turn]);
      chars = size;
    } else {
      last.push(turn);
      chars += size;
    }
  }
  return batches;
}

/** The old data key, for whoever knows the old password. No script can read it back. */
async function openFormerKey(
  former: FormerChats,
  oldPassword: string,
): Promise<CryptoKey> {
  const { authProof, kek } = await derivePasswordMaterial(
    oldPassword,
    base64UrlToBytes(former.salt_m),
    former.pbkdf2_iterations,
  );
  const { locked_data_key: locked } = await unlockFormerChatsRequest(former.id, {
    auth_proof: bytesToBase64Url(authProof),
  });
  const dataKey = await openDataKey(
    kek,
    DOMAINS.passwordCopy,
    base64UrlToBytes(locked),
  );
  try {
    return await importKey(dataKey);
  } finally {
    dataKey.fill(0);
  }
}

/**
 * Bring the chats of a forgotten password back: open each turn with the old data key
 * and store it encrypted with the present one, in its old place and with its date.
 * Stopped halfway, what is done is done and the rest still waits.
 *
 * Resolves to how many turns did not open. They stay behind until their time is up.
 *
 * Throws `ApiError` `old_password_refused` for a wrong password.
 */
export async function restoreFormerChats(
  former: FormerChats,
  oldPassword: string,
  onProgress: (done: number) => void,
): Promise<number> {
  const oldKey = await openFormerKey(former, oldPassword);
  let done = 0;
  let unreadable = 0;
  try {
    for (;;) {
      // What came back is gone from the list, so only the unreadable are skipped.
      const page = await patiently(() =>
        readFormerTurnsRequest(former.id, unreadable),
      );
      if (page.turns.length === 0) {
        return unreadable;
      }
      const renewed: FormerTurnSchema[] = [];
      for (const row of page.turns) {
        const turn = await encryptAgain(row, oldKey);
        if (turn === null) {
          unreadable += 1;
        } else {
          renewed.push(turn);
        }
      }
      for (const turns of inBatches(renewed)) {
        await patiently(() => restoreFormerTurnsRequest(former.id, { turns }));
        done += turns.length;
        onProgress(done);
      }
    }
  } catch (exc) {
    if (exc instanceof ApiError && exc.code === "former_chats_gone") {
      return unreadable; // Another tab finished first.
    }
    throw exc;
  }
}

async function encryptAgain(
  row: FormerTurnSchema,
  oldKey: CryptoKey,
): Promise<FormerTurnSchema | null> {
  const place = { conversationId: row.conversation_id, turnId: row.turn_id };
  const renew = async (
    domain: typeof DOMAINS.chatQuestion | typeof DOMAINS.chatAnswer,
    blob: string,
  ): Promise<string | null> => {
    const text = await open(domain, place, blob, oldKey);
    return text === null
      ? null
      : bytesToBase64Url(await encryptChatText(chatKey(), domain, place, text));
  };
  const question = await renew(DOMAINS.chatQuestion, row.question);
  const answer = await renew(DOMAINS.chatAnswer, row.answer);
  return question === null || answer === null ? null : { ...row, question, answer };
}
