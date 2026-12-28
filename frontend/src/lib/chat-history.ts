// The signed-in person's stored chats (D10, D134).
//
// The server keeps one record per turn, a question and an answer, each encrypted here
// with the person's data key and bound to its conversation and turn. It sees who
// chatted, when, how often and how much, and none of the words. The formats are in
// `vault-crypto.ts`.
//
// A record that does not open (another data key, or altered on the server) is shown as
// unreadable, never left out silently, and can still be deleted.

import {
  addChatTurnRequest,
  deleteAllChatsRequest,
  deleteChatRequest,
  listChatsRequest,
  readChatRequest,
} from "@/lib/api";
import type { CitationSchema } from "@/lib/api-types";
import { chatKey } from "@/lib/user-vault";
import {
  base64UrlToBytes,
  bytesToBase64Url,
  decryptChatText,
  DOMAINS,
  encryptChatText,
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
): Promise<string | null> {
  const key = chatKey();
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

/** The newest turns of a conversation in the order asked. `offset` skips the newest. */
export async function readConversation(
  conversationId: string,
  offset = 0,
): Promise<{ turns: ChatTurn[]; total: number }> {
  const page = await readChatRequest(conversationId, offset);
  const turns = await Promise.all(
    page.turns.map(async (row): Promise<ChatTurn> => {
      const place = { conversationId, turnId: row.turn_id };
      const query = await open(DOMAINS.chatQuestion, place, row.question);
      const answer = await open(DOMAINS.chatAnswer, place, row.answer);
      if (query === null || answer === null) {
        return { ...UNREADABLE, id: row.turn_id };
      }
      // It opened, so this product wrote it: only this person's key could have.
      return { ...(JSON.parse(answer) as StoredAnswer), id: row.turn_id, query };
    }),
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
