// Typed browser-side client for the SEC-GenerativeSearch backend.
//
// Every call but enrolment routes through the Next.js admin proxy at
// `/api/admin/*` (until WI-2.9).
// The proxy strips inbound auth headers and injects the operator's
// server-held keys; the browser never sees `X-API-Key` / `X-Admin-Key`.
//
// Error contract
// --------------
// Non-2xx responses surface as `ApiError`. The error message NEVER
// contains user-supplied input (form values, query strings) — it is
// either the backend's canned `message` or a generic fallback. Pages
// that need to render fields-with-errors must surface a field-agnostic
// notice; the offending value is intentionally not propagated.

import type {
  ChatConversationResponse,
  ChatDeleteResponse,
  ChatListResponse,
  ChatTurnRequest,
  ChatTurnResponse,
  AdminUserCreateRequest,
  AdminUserCreateResponse,
  AdminUserDeleteResponse,
  AdminUserDisabledResponse,
  AdminUserListResponse,
  AdminUserRoleRequest,
  AdminUserRoleResponse,
  AdminUserUnlockResponse,
  CatalogueRefreshResponse,
  CitationSchema,
  DeleteByIdsRequest,
  DeleteByIdsResponse,
  DeleteResponse,
  EdgarIdentityClearResponse,
  EdgarIdentityRegisterResponse,
  EdgarIdentityRequest,
  EnrolmentCompleteRequest,
  EnrolmentCompleteResponse,
  EscrowCopyRequest,
  EscrowCopyResponse,
  FilingListResponse,
  FormerChatsResponse,
  FormerChatsUnlockRequest,
  FormerChatsUnlockResponse,
  FormerTurnsResponse,
  FormerTurnsRestoreRequest,
  FormerTurnsRestoreResponse,
  IngestCancelResponse,
  IngestRequest,
  IngestTaskResponse,
  LoginParamsRequest,
  LoginParamsResponse,
  LoginRequest,
  LoginResponse,
  MachineTokenCreateRequest,
  MachineTokenCreateResponse,
  MachineTokenListResponse,
  MachineTokenRevokeResponse,
  PasswordChangeRequest,
  PasswordChangeResponse,
  ProviderListResponse,
  ProviderModelsResponse,
  ProviderValidateRequest,
  ProviderValidateResponse,
  RagPlanRequest,
  RagPlanResponse,
  RagQueryRequest,
  RagQueryResponse,
  SignOutEverywhereResponse,
  StatusResponse,
  TaskListResponse,
  TaskStatusResponse,
  VaultResponse,
  VaultUpdateRequest,
  VaultUpdateResponse,
  paths,
} from "@/lib/api-types";
import { providerKeyHeaders } from "@/lib/provider-keys";
import { resetLocalState } from "@/lib/user-vault";

// Wire types come from `api-types.ts`, generated from the backend's OpenAPI
// schema (D34): never hand-write one here. The next three are the shapes the
// schema does not name.

/** The answer modes. The schema states them as a pattern, so it says `string`. */
export type AnswerMode =
  | "concise"
  | "analytical"
  | "extractive"
  | "comparative";

/**
 * The SSE `final` event: the non-streaming response without its citations,
 * which arrive as their own events. The schema does not describe event bodies;
 * `tests/api/test_openapi_schema.py` holds the backend to this shape.
 */
export type RagStreamFinalPayload = Omit<RagQueryResponse, "citations">;

/** `DELETE /api/auth/session` answers with an unnamed map. */
type AuthSignOutResponse =
  paths["/api/auth/session"]["delete"]["responses"]["200"]["content"]["application/json"];

/** Error raised on any non-2xx response from the admin proxy. */
export class ApiError extends Error {
  readonly status: number;
  readonly code: string;
  readonly hint?: string;

  constructor(status: number, code: string, message: string, hint?: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
    this.hint = hint;
  }
}

interface ErrorEnvelope {
  error?: string;
  message?: string;
  hint?: string;
}

/**
 * The `ApiError` for a failed response.
 *
 * A "too many requests" answer becomes one plain sentence, whatever limit was
 * reached and whoever sent it (the API or nginx). Another `429` with a code of
 * its own, such as a full ingest queue, keeps its message.
 */
function toApiError(res: Response, body: unknown): ApiError {
  const env =
    body !== null && typeof body === "object" ? (body as ErrorEnvelope) : {};
  const code = typeof env.error === "string" ? env.error : "request_failed";
  if (
    res.status === 429 &&
    (code === "rate_limited" || code === "request_failed")
  ) {
    const seconds = Number(res.headers.get("Retry-After"));
    const wait =
      Number.isInteger(seconds) && seconds > 0
        ? `in ${seconds} ${seconds === 1 ? "second" : "seconds"}`
        : "in a minute";
    return new ApiError(
      429,
      "rate_limited",
      `Too many requests. Please slow down and try again ${wait}.`,
    );
  }
  return new ApiError(
    res.status,
    code,
    typeof env.message === "string"
      ? env.message
      : `Request failed with status ${res.status}`,
    typeof env.hint === "string" ? env.hint : undefined,
  );
}

/**
 * The error to throw for a failed response. When the session has ended, whoever
 * ended it, the open vault goes with it (D8): the page then shows the sign-in form.
 */
function failure(res: Response, body: unknown): ApiError {
  const error = toApiError(res, body);
  if (error.code === "session_required") {
    resetLocalState();
  }
  return error;
}

const PROXY_PREFIX = "/api/admin/";

function buildProxyUrl(path: string): string {
  // Strip a leading `/api/` from the caller so both `/api/filings/` and
  // `filings/` work. A leading `/` without `api/` is treated as a raw
  // backend path. Trailing slashes are preserved — FastAPI is sensitive.
  let rel = path;
  if (rel.startsWith("/api/")) {
    rel = rel.slice("/api/".length);
  } else if (rel.startsWith("/")) {
    rel = rel.slice(1);
  }
  return PROXY_PREFIX + rel;
}

interface ApiFetchOptions extends RequestInit {
  /**
   * Attach `X-Provider-Key-{provider}` headers from the browser-side
   * vault. Default `false` — most endpoints are
   * server-side admin proxy routes that do not need a downstream
   * provider call. Set to `true` for the RAG / search / validation
   * paths that actually invoke an upstream provider so the backend
   * resolver picks the per-request tier first.
   */
  attachProviderKeys?: boolean;
  /**
   * Call the backend at `/api/…` without the proxy. For enrolment only: a new
   * user has no operator session, and the backend must see each caller's own
   * address, or strangers would use up the rate limit every proxied browser
   * shares.
   */
  direct?: boolean;
}

async function apiFetch<T>(
  path: string,
  init: ApiFetchOptions = {},
): Promise<T> {
  const { attachProviderKeys, direct, ...rest } = init;
  const providerHeaders =
    attachProviderKeys === true ? providerKeyHeaders() : {};
  const url = direct === true ? `/api/${path}` : buildProxyUrl(path);
  const res = await fetch(url, {
    credentials: "same-origin",
    cache: "no-store",
    ...rest,
    headers: {
      Accept: "application/json",
      ...(rest.body !== undefined && rest.body !== null
        ? { "Content-Type": "application/json" }
        : {}),
      ...providerHeaders,
      ...(rest.headers ?? {}),
    },
  });
  if (res.status === 204) {
    return undefined as T;
  }
  const text = await res.text();
  let body: unknown = null;
  if (text !== "") {
    try {
      body = JSON.parse(text);
    } catch {
      // Body was not JSON — fall through to status-only handling.
    }
  }
  if (!res.ok) {
    throw failure(res, body);
  }
  return body as T;
}

// ---------------------------------------------------------------------------
// Status — read-tier deployment snapshot
// ---------------------------------------------------------------------------

export function getStatus(): Promise<StatusResponse> {
  return apiFetch<StatusResponse>("status/");
}

// ---------------------------------------------------------------------------
// EDGAR identity — per-session SEC name + email
// ---------------------------------------------------------------------------

export function registerEdgarIdentity(
  body: EdgarIdentityRequest,
): Promise<EdgarIdentityRegisterResponse> {
  return apiFetch<EdgarIdentityRegisterResponse>("session/edgar", {
    method: "POST",
    body: JSON.stringify(body),
  });
}

export function clearEdgarIdentity(): Promise<EdgarIdentityClearResponse> {
  return apiFetch<EdgarIdentityClearResponse>("session/edgar", {
    method: "DELETE",
  });
}

// ---------------------------------------------------------------------------
// Filings — list / detail / delete
// ---------------------------------------------------------------------------

export interface FilingsListParams {
  ticker?: string;
  form_type?: string;
  limit?: number;
  offset?: number;
}

export function listFilings(
  params: FilingsListParams = {},
): Promise<FilingListResponse> {
  const qs = new URLSearchParams();
  if (params.ticker !== undefined) qs.set("ticker", params.ticker);
  if (params.form_type !== undefined) qs.set("form_type", params.form_type);
  if (params.limit !== undefined) qs.set("limit", String(params.limit));
  if (params.offset !== undefined) qs.set("offset", String(params.offset));
  const query = qs.toString();
  return apiFetch<FilingListResponse>(
    `filings/${query !== "" ? `?${query}` : ""}`,
  );
}

export function deleteFiling(accession: string): Promise<DeleteResponse> {
  return apiFetch(`filings/${encodeURIComponent(accession)}`, {
    method: "DELETE",
  });
}

export function deleteFilingsByIds(
  accessionNumbers: string[],
): Promise<DeleteByIdsResponse> {
  const body: DeleteByIdsRequest = { accession_numbers: accessionNumbers };
  return apiFetch("filings/delete-by-ids", {
    method: "POST",
    body: JSON.stringify(body),
  });
}

// ---------------------------------------------------------------------------
// Chat history — encrypted turns; `chat-history.ts` encrypts and decrypts them
// ---------------------------------------------------------------------------

export function listChatsRequest(offset: number): Promise<ChatListResponse> {
  return apiFetch<ChatListResponse>(`chats?offset=${offset.toString()}`);
}

export function readChatRequest(
  conversationId: string,
  offset: number,
): Promise<ChatConversationResponse> {
  return apiFetch<ChatConversationResponse>(
    `chats/${encodeURIComponent(conversationId)}?offset=${offset.toString()}`,
  );
}

export function addChatTurnRequest(
  conversationId: string,
  body: ChatTurnRequest,
): Promise<ChatTurnResponse> {
  return apiFetch<ChatTurnResponse>(
    `chats/${encodeURIComponent(conversationId)}/turns`,
    { method: "POST", body: JSON.stringify(body) },
  );
}

export function deleteChatRequest(
  conversationId: string,
): Promise<ChatDeleteResponse> {
  return apiFetch<ChatDeleteResponse>(
    `chats/${encodeURIComponent(conversationId)}`,
    { method: "DELETE" },
  );
}

export function deleteAllChatsRequest(): Promise<ChatDeleteResponse> {
  return apiFetch<ChatDeleteResponse>("chats?confirm=true", {
    method: "DELETE",
  });
}

// Chats that wait for a forgotten password (WI-2.8).

export function listFormerChatsRequest(): Promise<FormerChatsResponse> {
  return apiFetch<FormerChatsResponse>("chats/former");
}

/** Prove the old password; the answer is the old data key, still locked with it. */
export function unlockFormerChatsRequest(
  keyId: number,
  body: FormerChatsUnlockRequest,
): Promise<FormerChatsUnlockResponse> {
  return apiFetch<FormerChatsUnlockResponse>(
    `chats/former/${keyId.toString()}/unlock`,
    { method: "POST", body: JSON.stringify(body) },
  );
}

export function readFormerTurnsRequest(
  keyId: number,
  offset: number,
): Promise<FormerTurnsResponse> {
  return apiFetch<FormerTurnsResponse>(
    `chats/former/${keyId.toString()}/turns?offset=${offset.toString()}`,
  );
}

export function restoreFormerTurnsRequest(
  keyId: number,
  body: FormerTurnsRestoreRequest,
): Promise<FormerTurnsRestoreResponse> {
  return apiFetch<FormerTurnsRestoreResponse>(
    `chats/former/${keyId.toString()}/turns`,
    { method: "POST", body: JSON.stringify(body) },
  );
}

export function deleteFormerChatsRequest(
  keyId: number,
): Promise<ChatDeleteResponse> {
  return apiFetch<ChatDeleteResponse>(`chats/former/${keyId.toString()}`, {
    method: "DELETE",
  });
}

// ---------------------------------------------------------------------------
// Ingest — submit task, poll status
// ---------------------------------------------------------------------------

export function submitIngestAdd(
  body: IngestRequest,
): Promise<IngestTaskResponse> {
  return apiFetch<IngestTaskResponse>("ingest/add", {
    method: "POST",
    body: JSON.stringify(body),
  });
}

export function submitIngestBatch(
  body: IngestRequest,
): Promise<IngestTaskResponse> {
  return apiFetch<IngestTaskResponse>("ingest/batch", {
    method: "POST",
    body: JSON.stringify(body),
  });
}

export function getIngestTask(taskId: string): Promise<TaskStatusResponse> {
  return apiFetch<TaskStatusResponse>(
    `ingest/tasks/${encodeURIComponent(taskId)}`,
  );
}

export function listIngestTasks(): Promise<TaskListResponse> {
  return apiFetch<TaskListResponse>("ingest/tasks");
}

export function cancelIngestTask(
  taskId: string,
): Promise<IngestCancelResponse> {
  return apiFetch(`ingest/tasks/${encodeURIComponent(taskId)}`, {
    method: "DELETE",
  });
}

// ---------------------------------------------------------------------------
// Providers — catalogue + key validation
// ---------------------------------------------------------------------------

export function listProviders(): Promise<ProviderListResponse> {
  return apiFetch<ProviderListResponse>("providers/");
}

/**
 * Fetch one provider's catalogued LLM models + pricing tiers via
 * `GET /api/providers/{provider}/models`. The backend catalogue is the
 * single source of truth for the tier; this read needs
 * no provider key, so it goes through the default `apiFetch` (no
 * `X-Provider-Key-*` headers). OpenRouter returns an empty `models` list
 * with `supports_arbitrary_models: true`.
 *
 * `provider` is encoded so a stray character can never break out of the
 * path segment; the backend re-validates the slug shape and 404s an
 * unknown provider.
 */
export function listProviderModels(
  provider: string,
): Promise<ProviderModelsResponse> {
  return apiFetch<ProviderModelsResponse>(
    `providers/${encodeURIComponent(provider)}/models`,
  );
}

/**
 * Round-trip a candidate provider key against the upstream provider via
 * `POST /api/providers/validate`. Returns the verdict as
 * `ProviderValidateResponse.valid` — `false` is reserved for an
 * explicit auth rejection; transient failures propagate as `ApiError`
 * 502 / 503 so callers do not interpret a network blip as "wrong key".
 *
 * The key is sent in the JSON body, never on a URL or query string.
 * It is also attached as `X-Provider-Key-{provider}` so the backend's
 * audit-log entry pins lineage to the per-request header tier — this
 * is the documented happy path when a tenant validates their own key.
 */
export function validateProvider(
  body: ProviderValidateRequest,
): Promise<ProviderValidateResponse> {
  return apiFetch<ProviderValidateResponse>("providers/validate", {
    method: "POST",
    body: JSON.stringify(body),
    attachProviderKeys: true,
  });
}

/**
 * Trigger an admin-gated model-catalogue refresh via
 * `POST /api/providers/catalogue/refresh`. The backend fetches the
 * configured upstream metadata source, re-validates it as untrusted input,
 * and writes an additive overlay; the handling worker reloads it in place.
 *
 * Admin-tier: the admin proxy injects the operator's `X-Admin-Key`. A
 * non-admin caller (or a deployment with a configured admin key the proxy
 * lacks) surfaces as `ApiError` 403. Fetch / validation failures surface as
 * `ApiError` 502 — the refresh is fail-closed, so the prior catalogue keeps
 * serving. No request body: source / URL / overlay-path are server config.
 */
export function refreshModelCatalogue(): Promise<CatalogueRefreshResponse> {
  return apiFetch<CatalogueRefreshResponse>("providers/catalogue/refresh", {
    method: "POST",
  });
}

// ---------------------------------------------------------------------------
// Provider-key propagation — used by RAG / search flows
// ---------------------------------------------------------------------------

/**
 * Helper for downstream callers that need to attach the browser-tier
 * provider keys to a single request. Wraps `apiFetch` with
 * `attachProviderKeys: true`. Exposed so future RAG / search modules
 * can plug into the same propagation pipeline without re-implementing
 * the header build.
 */
export function apiFetchWithProviderKeys<T>(
  path: string,
  init: RequestInit = {},
): Promise<T> {
  return apiFetch<T>(path, { ...init, attachProviderKeys: true });
}

// ---------------------------------------------------------------------------
// User-tier authentication
// ---------------------------------------------------------------------------
//
// Every request flows through the admin proxy at `/api/admin/auth/*` so the
// operator's `X-API-Key` is injected server-side — these routes are
// auth-gated at the backend.

/**
 * Resolve `salt_M` + KDF params for a username. The backend returns a
 * deterministic decoy for unknown usernames (same shape, same timing,
 * same `Cache-Control: no-store`) so the wire never enumerates them.
 */
export function loginParamsRequest(
  username: string,
): Promise<LoginParamsResponse> {
  // In the body, never the query: access logs record every address.
  const body: LoginParamsRequest = { username };
  return apiFetch<LoginParamsResponse>("auth/login-params", {
    method: "POST",
    body: JSON.stringify(body),
  });
}

/**
 * The encrypted vault and the piece that opens this browser's copy of its key.
 * A page load calls it; the answer renews the session cookie.
 */
export function readVaultRequest(): Promise<VaultResponse> {
  return apiFetch<VaultResponse>("auth/vault");
}

/**
 * Submit the derived `auth_proof` to mint a session + receive the
 * encrypted vault and the locked data key. The password itself is NEVER on the wire —
 * `auth_proof` is the HKDF output the browser already derived.
 */
export function loginRequest(
  body: LoginRequest,
): Promise<LoginResponse> {
  return apiFetch<LoginResponse>("auth/login", {
    method: "POST",
    body: JSON.stringify(body),
  });
}

/**
 * Close the enrolment loop: the user has visited `/enrol#token=…`,
 * derived their material client-side, encrypted an empty vault, and
 * ships the artefacts in one POST. The server uses up the link and
 * creates the account. The one call that needs no operator session.
 */
export function enrolUserRequest(
  body: EnrolmentCompleteRequest,
): Promise<EnrolmentCompleteResponse> {
  return apiFetch<EnrolmentCompleteResponse>("auth/enrol", {
    method: "POST",
    body: JSON.stringify(body),
    direct: true,
  });
}

/**
 * Atomic password change. Validates `auth_proof_old`, then replaces `salt_M`,
 * `auth_hash` and the copy of the data key that the password locks.
 */
export function changePasswordRequest(
  body: PasswordChangeRequest,
): Promise<PasswordChangeResponse> {
  return apiFetch<PasswordChangeResponse>("auth/password", {
    method: "POST",
    body: JSON.stringify(body),
  });
}

/**
 * Replace the vault. `replaces` names the vault the change was made from; if
 * another tab or browser was faster, the answer is `409 vault_changed`.
 */
export function updateVaultRequest(
  body: VaultUpdateRequest,
): Promise<VaultUpdateResponse> {
  return apiFetch<VaultUpdateResponse>("auth/vault", {
    method: "POST",
    body: JSON.stringify(body),
  });
}

/** Store the copy of the data key that only the organisation can open (D61). */
export function storeEscrowCopyRequest(
  body: EscrowCopyRequest,
): Promise<EscrowCopyResponse> {
  return apiFetch<EscrowCopyResponse>("auth/escrow", {
    method: "POST",
    body: JSON.stringify(body),
  });
}

/**
 * Revoke the active session in lockstep with the cookie. Idempotent —
 * a request with no cookie still emits an expired cookie and returns
 * `{cleared: false}`.
 */
export function signOutRequest(): Promise<AuthSignOutResponse> {
  return apiFetch<AuthSignOutResponse>("auth/session", {
    method: "DELETE",
  });
}

/** End every session of the signed-in account, this browser's included. */
export function signOutEverywhereRequest(): Promise<SignOutEverywhereResponse> {
  return apiFetch<SignOutEverywhereResponse>("auth/sessions", {
    method: "DELETE",
  });
}

// ---------------------------------------------------------------------------
// Admin user management — admin-tier surface
// ---------------------------------------------------------------------------

export function listUsers(): Promise<AdminUserListResponse> {
  return apiFetch<AdminUserListResponse>("admin/users");
}

/**
 * Mint a single-use enrolment token bound to `username`. The token is
 * HMAC'd under the deployment pepper and expires after 72 hours. Admin
 * shares the resulting URL out-of-band.
 */
export function createUserEnrolment(
  body: AdminUserCreateRequest,
): Promise<AdminUserCreateResponse> {
  return apiFetch<AdminUserCreateResponse>("admin/users", {
    method: "POST",
    body: JSON.stringify(body),
  });
}

/** Hard-delete a user row + its encrypted vault. */
export function deleteUserEnrolment(
  userId: number,
): Promise<AdminUserDeleteResponse> {
  return apiFetch<AdminUserDeleteResponse>(
    `admin/users/${encodeURIComponent(String(userId))}`,
    { method: "DELETE" },
  );
}

/** Clear the lockout state for a user (operator-driven early-clear). */
export function unlockUserEnrolment(
  userId: number,
): Promise<AdminUserUnlockResponse> {
  return apiFetch<AdminUserUnlockResponse>(
    `admin/users/${encodeURIComponent(String(userId))}/unlock`,
    { method: "POST" },
  );
}

export function changeUserRole(
  userId: number,
  body: AdminUserRoleRequest,
): Promise<AdminUserRoleResponse> {
  return apiFetch<AdminUserRoleResponse>(
    `admin/users/${userId.toString()}/role`,
    { method: "POST", body: JSON.stringify(body) },
  );
}

/** Keep an account from signing in, or let it again (D65). */
export function setUserDisabled(
  userId: number,
  disabled: boolean,
): Promise<AdminUserDisabledResponse> {
  return apiFetch<AdminUserDisabledResponse>(
    `admin/users/${userId.toString()}/${disabled ? "disable" : "enable"}`,
    { method: "POST" },
  );
}

/** A one-time link to set a forgotten password again. Using it empties the vault. */
export function issueResetLink(
  userId: number,
): Promise<AdminUserCreateResponse> {
  return apiFetch<AdminUserCreateResponse>(
    `admin/users/${userId.toString()}/reset-link`,
    { method: "POST" },
  );
}

// ---------------------------------------------------------------------------
// Access tokens for machines — admin-tier surface
// ---------------------------------------------------------------------------

export function listMachineTokens(): Promise<MachineTokenListResponse> {
  return apiFetch<MachineTokenListResponse>("admin/tokens");
}

/** The answer holds the token's value, this once. */
export function createMachineToken(
  body: MachineTokenCreateRequest,
): Promise<MachineTokenCreateResponse> {
  return apiFetch<MachineTokenCreateResponse>("admin/tokens", {
    method: "POST",
    body: JSON.stringify(body),
  });
}

export function revokeMachineToken(
  tokenId: number,
): Promise<MachineTokenRevokeResponse> {
  return apiFetch<MachineTokenRevokeResponse>(
    `admin/tokens/${tokenId.toString()}`,
    { method: "DELETE" },
  );
}

// ---------------------------------------------------------------------------
// RAG — plan + streaming generation
// ---------------------------------------------------------------------------

/**
 * Run query-understanding for the editable chip UI. The raw query
 * travels in the body — never the URL — so it does not land in proxy
 * access logs. `X-Provider-Key-*` headers attach so the backend's
 * resolver chain hits the per-request tier first.
 */
export function planRagQuery(
  body: RagPlanRequest,
): Promise<RagPlanResponse> {
  return apiFetch<RagPlanResponse>("rag/plan", {
    method: "POST",
    body: JSON.stringify(body),
    attachProviderKeys: true,
  });
}

/**
 * Callback set for `streamRagAnswer`. Every callback fires on the
 * browser's main thread inside an async iterator — keep their bodies
 * non-blocking.
 *
 * - `onDelta` carries one streamed text fragment per call. Callers
 *   append these to render the incrementally-built answer.
 * - `onCitation` fires for each source chunk the model leaned on; the
 *   citation panel renders these as they arrive between the last delta
 *   and the final event.
 * - `onFinal` fires once with the fully-assembled answer and
 *   traceability (provider, model, token usage, refused-flag).
 * - `onError` fires when the SSE stream itself emits an `error` event
 *   after the response is already open — maybe-retry semantics.
 * - `onHeartbeat` is optional; the page can use it to gate a
 *   "still working" spinner.
 */
export interface RagStreamHandlers {
  onDelta?: (text: string) => void;
  onCitation?: (citation: CitationSchema) => void;
  onFinal?: (payload: RagStreamFinalPayload) => void;
  onError?: (error: { error: string; message: string; hint?: string }) => void;
  onHeartbeat?: () => void;
}

interface StreamEventFrame {
  event: string;
  data: string;
}

function parseSseFrames(buffer: string): {
  frames: StreamEventFrame[];
  remainder: string;
} {
  // SSE frames are delimited by a blank line. The backend always emits
  // `event:` then `data:` then a blank line — but we still parse
  // defensively so a stray comment line cannot derail the loop.
  const frames: StreamEventFrame[] = [];
  let cursor = 0;
  while (true) {
    const boundary = buffer.indexOf("\n\n", cursor);
    if (boundary === -1) {
      break;
    }
    const block = buffer.slice(cursor, boundary);
    cursor = boundary + 2;
    let eventName = "message";
    const dataLines: string[] = [];
    for (const line of block.split("\n")) {
      if (line.startsWith(":")) {
        // SSE comment — ignore.
        continue;
      }
      if (line.startsWith("event:")) {
        eventName = line.slice("event:".length).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice("data:".length).trim());
      }
    }
    frames.push({ event: eventName, data: dataLines.join("\n") });
  }
  return { frames, remainder: buffer.slice(cursor) };
}

/**
 * Open the RAG SSE stream and dispatch each event to the supplied
 * handlers. Returns when the server closes the stream or the supplied
 * `AbortSignal` fires.
 *
 * Error contract
 * --------------
 * - Pre-stream HTTP errors (unknown provider / 400 / 401 / 5xx) surface
 *   as `ApiError` so the caller can treat them as do-not-retry. The
 *   error envelope shape mirrors `apiFetch`.
 * - In-stream `error` events fire `onError` and the promise resolves
 *   normally — callers treat these as maybe-retry.
 * - `AbortError` from the supplied signal propagates as a rejection
 *   with `name === "AbortError"` so the caller can distinguish "user
 *   cancelled" from "backend failed".
 *
 * EventSource is NOT used because (a) it only supports GET and our
 * route is POST (query in body, never URL — backend contract), and
 * (b) EventSource cannot attach custom headers, so the
 * `X-Provider-Key-*` audit-log lineage would be lost.
 */
export async function streamRagAnswer(
  body: RagQueryRequest,
  handlers: RagStreamHandlers,
  signal?: AbortSignal,
): Promise<void> {
  const providerHeaders = providerKeyHeaders();
  const res = await fetch(buildProxyUrl("rag/stream"), {
    method: "POST",
    credentials: "same-origin",
    cache: "no-store",
    signal,
    headers: {
      Accept: "text/event-stream",
      "Content-Type": "application/json",
      ...providerHeaders,
    },
    body: JSON.stringify(body),
  });

  if (!res.ok) {
    // Pre-stream error — read the JSON envelope and raise as ApiError.
    const text = await res.text();
    let parsed: unknown = null;
    if (text !== "") {
      try {
        parsed = JSON.parse(text);
      } catch {
        // Body was not JSON — fall through to status-only envelope.
      }
    }
    throw failure(res, parsed);
  }

  if (res.body === null) {
    // No body — backend signalled an empty stream (degenerate case).
    return;
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) {
        break;
      }
      buffer += decoder.decode(value, { stream: true });
      const { frames, remainder } = parseSseFrames(buffer);
      buffer = remainder;
      for (const frame of frames) {
        dispatchFrame(frame, handlers);
      }
    }
  } finally {
    try {
      reader.releaseLock();
    } catch {
      // Reader may already be released if the response was cancelled.
    }
  }
}

function dispatchFrame(
  frame: StreamEventFrame,
  handlers: RagStreamHandlers,
): void {
  if (frame.event === "heartbeat") {
    handlers.onHeartbeat?.();
    return;
  }
  let payload: unknown = null;
  if (frame.data !== "") {
    try {
      payload = JSON.parse(frame.data);
    } catch {
      // Malformed frame — silently drop. The backend's contract is to
      // emit one JSON object per data line; a parse failure here is a
      // backend bug we do not want to escalate at the call site.
      return;
    }
  }
  if (payload === null || typeof payload !== "object") {
    return;
  }
  const record = payload as Record<string, unknown>;
  switch (frame.event) {
    case "delta": {
      const text = record.text;
      if (typeof text === "string" && handlers.onDelta !== undefined) {
        handlers.onDelta(text);
      }
      return;
    }
    case "citation": {
      handlers.onCitation?.(record as unknown as CitationSchema);
      return;
    }
    case "final": {
      handlers.onFinal?.(record as unknown as RagStreamFinalPayload);
      return;
    }
    case "error": {
      const errorCode = typeof record.error === "string" ? record.error : "stream_error";
      const message =
        typeof record.message === "string"
          ? record.message
          : "The stream ended with an error.";
      const hint = typeof record.hint === "string" ? record.hint : undefined;
      handlers.onError?.({ error: errorCode, message, hint });
      return;
    }
    default:
      // Unknown event — ignore (forward-compatible with future events).
      return;
  }
}
