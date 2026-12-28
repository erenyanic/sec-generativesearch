// The signed-in person's vault: their provider keys and EDGAR identity. Its data key
// also encrypts their chats (`chat-history.ts`).
//
// The cryptography and the formats are in `vault-crypto.ts`. This module holds the
// state of one tab and moves it: sign-in, page load, change, password change,
// sign-out. The server stores the encrypted vault and locked copies of the data
// key; it cannot open either, and the password never leaves the tab.
//
// Staying unlocked across reloads (D8)
// ------------------------------------
// At sign-in the browser locks the data key once more, with a random piece that the
// server keeps on the session's row, and stores that copy (`vault-copy.ts`). A page
// load fetches the piece with its session cookie and opens the copy. When the
// session ends, however it ends, the server deletes the piece and the copy is
// worth nothing.
//
// What stays in memory is the data key as a non-extractable `CryptoKey` and the
// opened vault. The key's bytes exist only while a copy is locked or opened. A
// script running in the page could fetch the piece and read the copy, so injected
// scripts are kept out by the CSP and the XSS rules, not by this module.
//
// Every end of a session reaches an open tab: signing out tells the browser's other
// tabs, and any request answered `session_required` locks the tab that sent it
// (`api.ts`).

import {
  ApiError,
  changePasswordRequest,
  enrolUserRequest,
  loginParamsRequest,
  loginRequest,
  readVaultRequest,
  signOutEverywhereRequest,
  signOutRequest,
  storeEscrowCopyRequest,
  updateVaultRequest,
} from "@/lib/api";
import type { VaultResponse } from "@/lib/api-types";
import {
  requireAcceptablePassword,
  usernameFromEnrolmentToken,
} from "@/lib/password-policy";
import { deleteCopy, readCopy, saveCopy } from "@/lib/vault-copy";
import {
  base64UrlToBytes,
  bytesToBase64Url,
  decryptVault,
  DEFAULT_KDF_ALGO,
  DEFAULT_PBKDF2_ITERATIONS,
  derivePasswordMaterial,
  DOMAINS,
  EMPTY_VAULT,
  encryptVault,
  importKey,
  InvalidPasswordError,
  lockDataKey,
  lockForOrganisation,
  newDataKey,
  openDataKey,
  randomBytes,
  SALT_BYTES,
  vaultNonce,
  type VaultCleartext,
  type VaultEdgarIdentity,
  type VaultProviderEntry,
} from "@/lib/vault-crypto";

export type { VaultCleartext, VaultEdgarIdentity, VaultProviderEntry };

export class VaultLockedError extends Error {
  constructor() {
    super("User vault is locked. Sign in to unlock.");
    this.name = "VaultLockedError";
  }
}

export interface VaultSessionInfo {
  readonly userId: number;
  readonly username: string;
}

export type VaultListener = (snapshot: VaultCleartext | null) => void;

// ---------------------------------------------------------------------------
// Module-level state — singleton bound to this tab
// ---------------------------------------------------------------------------

interface OpenVault {
  readonly key: CryptoKey;
  readonly map: VaultCleartext;
  /** The nonce of the stored vault `map` came from: what a change replaces. */
  readonly nonce: string;
  readonly session: VaultSessionInfo;
  /** The browser copy, for a browser that refuses to store it. */
  readonly copy: Uint8Array;
}

let live: OpenVault | null = null;

const listeners = new Set<VaultListener>();

function setLive(next: OpenVault | null): void {
  live = next;
  for (const listener of listeners) {
    try {
      listener(live?.map ?? null);
    } catch {
      // A subscriber that throws must not poison the rest of the chain.
    }
  }
}

// ---------------------------------------------------------------------------
// The browser's other tabs
// ---------------------------------------------------------------------------

// They share the session cookie, so they follow who is signed in: `userId`, or
// nobody. The message carries no secret. Not on the server, where an open channel
// would keep the process alive.
const tabs =
  typeof window === "undefined" || typeof BroadcastChannel === "undefined"
    ? null
    : new BroadcastChannel("sec-gs-signed-in");

if (tabs !== null) {
  tabs.onmessage = (event: MessageEvent<{ userId: number | null }>) => {
    if (live !== null && live.session.userId !== event.data.userId) {
      setLive(null);
    }
  };
}

function tellOtherTabs(userId: number | null): void {
  tabs?.postMessage({ userId });
}

// ---------------------------------------------------------------------------
// State queries
// ---------------------------------------------------------------------------

export function isUnlocked(): boolean {
  return live !== null;
}

export function snapshot(): VaultCleartext | null {
  return live?.map ?? null;
}

export function currentSession(): VaultSessionInfo | null {
  return live?.session ?? null;
}

/**
 * The data key, for the chats it encrypts as well. No script can read it back. Ask
 * again for every use and never keep it: another person may sign in in this tab.
 *
 * Throws `VaultLockedError` when nobody is signed in.
 */
export function chatKey(): CryptoKey {
  if (live === null) {
    throw new VaultLockedError();
  }
  return live.key;
}

export function subscribe(listener: VaultListener): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

// ---------------------------------------------------------------------------
// Opening the vault: at sign-in, and on a page load
// ---------------------------------------------------------------------------

/** Lock the data key with the session's piece and keep that copy in this browser. */
async function keepBrowserCopy(
  dataKey: Uint8Array,
  piece: string,
): Promise<Uint8Array> {
  const lock = await importKey(base64UrlToBytes(piece));
  const copy = await lockDataKey(lock, DOMAINS.browserCopy, dataKey);
  await saveCopy(copy);
  return copy;
}

/** Decrypt the vault an answer carries and make it this tab's. */
async function openVault(
  dataKey: Uint8Array,
  answer: Pick<VaultResponse, "user_id" | "username" | "ciphertext_vault">,
  copy: Uint8Array,
): Promise<VaultSessionInfo> {
  const key = await importKey(dataKey);
  const blob = base64UrlToBytes(answer.ciphertext_vault);
  const session = Object.freeze({
    userId: answer.user_id,
    username: answer.username,
  });
  setLive({
    key,
    map: await decryptVault(key, blob),
    nonce: vaultNonce(blob),
    session,
    copy,
  });
  return session;
}

/**
 * Resolve `salt_M` + KDF params for the supplied username. The server
 * returns a deterministic decoy for unknown usernames so the wire never
 * distinguishes them from real ones; the caller therefore cannot tell
 * (without attempting login) whether the username is enrolled.
 */
export async function fetchLoginParams(username: string): Promise<{
  saltM: Uint8Array;
  iterations: number;
  kdfAlgo: string;
}> {
  const params = await loginParamsRequest(username);
  return {
    saltM: base64UrlToBytes(params.salt_m),
    iterations: params.pbkdf2_iterations,
    kdfAlgo: params.kdf_algo,
  };
}

/**
 * Log the user in: derive `auth_proof` + KEK from the password, post to
 * `/api/auth/login`, open the locked data key and with it the vault, and keep
 * this browser's own copy for the next page load.
 *
 * The password is NOT retained — the caller MUST clear its React state
 * the moment this resolves (the LoginGate test net pins that contract).
 *
 * Throws:
 *   - `ApiError(401)` — login refused (unknown user / wrong password /
 *     locked account; the wire is intentionally opaque about which).
 *     The caller MUST surface a generic "login refused" notice.
 *   - `ApiError(429)` — too many failed sign-ins (this username or address).
 *   - `InvalidPasswordError` — server accepted the proof but the data key or
 *     the vault does not open: a corrupted vault cannot pretend to log in.
 */
export async function loginUser(
  username: string,
  password: string,
): Promise<VaultSessionInfo> {
  const params = await fetchLoginParams(username);
  const { authProof, kek } = await derivePasswordMaterial(
    password,
    params.saltM,
    params.iterations,
  );
  const response = await loginRequest({
    username,
    auth_proof: bytesToBase64Url(authProof),
  });
  const dataKey = await openDataKey(
    kek,
    DOMAINS.passwordCopy,
    base64UrlToBytes(response.locked_data_key),
  );
  try {
    const copy = await keepBrowserCopy(dataKey, response.vault_unlock);
    if (response.recovery_public_key !== null) {
      await giveOrganisationACopy(dataKey, response.recovery_public_key);
    }
    const session = await openVault(dataKey, response, copy);
    tellOtherTabs(session.userId);
    return session;
  } finally {
    dataKey.fill(0);
  }
}

/** The organisation-recoverable mode (D61). A failure is made good at the next sign-in. */
async function giveOrganisationACopy(
  dataKey: Uint8Array,
  publicKey: string,
): Promise<void> {
  try {
    const copy = await lockForOrganisation(
      base64UrlToBytes(publicKey),
      dataKey,
    );
    await storeEscrowCopyRequest({ escrow_data_key: bytesToBase64Url(copy) });
  } catch {
    // It must not keep the person out of their own vault.
  }
}

/**
 * Open the vault again after a page load, without a password. Resolves to
 * `false` when somebody has to sign in: this browser keeps no copy, the session
 * has ended, or the copy belongs to an earlier one. The request also renews the
 * session cookie's 400 days.
 *
 * Any other failure throws the `ApiError`: the session may well be alive, so the
 * caller must offer to try again, not a sign-in form.
 */
export async function restoreVault(): Promise<boolean> {
  if (live !== null) {
    return true;
  }
  const copy = await readCopy();
  if (copy === null) {
    return false;
  }
  try {
    const answer = await readVaultRequest();
    const lock = await importKey(base64UrlToBytes(answer.vault_unlock));
    const dataKey = await openDataKey(lock, DOMAINS.browserCopy, copy);
    try {
      await openVault(dataKey, answer, copy);
    } finally {
      dataKey.fill(0);
    }
    return true;
  } catch (exc) {
    if (exc instanceof InvalidPasswordError || sessionHasEnded(exc)) {
      return false;
    }
    throw exc;
  }
}

function sessionHasEnded(exc: unknown): boolean {
  return exc instanceof ApiError && exc.code === "session_required";
}

// ---------------------------------------------------------------------------
// Enrolment flow — token → data key → lock it → encrypt an empty vault → POST
// ---------------------------------------------------------------------------

/**
 * Complete enrolment with the operator-issued single-use token. Refuses a
 * password the rules do not allow (`PasswordRefusedError`). Makes the person's
 * data key, encrypts an empty vault with it, locks it with the password, and
 * posts. On success the user is NOT auto-logged-in — they redirect to the login
 * surface and complete a normal login round-trip. That keeps the
 * enrolment endpoint's response shape minimal and lets the login flow
 * remain the single seam that hydrates the in-memory cache.
 */
export async function enrolUser(
  token: string,
  password: string,
): Promise<{ user_id: number; username: string }> {
  requireAcceptablePassword(password, usernameFromEnrolmentToken(token));
  const saltM = randomBytes(SALT_BYTES);
  const iterations = DEFAULT_PBKDF2_ITERATIONS;
  const { authProof, kek } = await derivePasswordMaterial(
    password,
    saltM,
    iterations,
  );
  const dataKey = newDataKey();
  const locked = await lockDataKey(kek, DOMAINS.passwordCopy, dataKey);
  const vault = await encryptVault(await importKey(dataKey), EMPTY_VAULT);
  dataKey.fill(0);
  const response = await enrolUserRequest({
    token,
    salt_m: bytesToBase64Url(saltM),
    auth_proof: bytesToBase64Url(authProof),
    ciphertext_vault: bytesToBase64Url(vault),
    locked_data_key: bytesToBase64Url(locked),
    kdf_algo: DEFAULT_KDF_ALGO,
    pbkdf2_iterations: iterations,
  });
  return { user_id: response.user_id, username: response.username };
}

// ---------------------------------------------------------------------------
// Mutation seam — read live → mutate → re-encrypt → POST /api/auth/vault
// ---------------------------------------------------------------------------

/** How often a change starts again because another tab or browser was faster. */
const MAX_ATTEMPTS = 4;

/**
 * Apply `updater` to the vault, encrypt it with a fresh nonce and store it at
 * `/api/auth/vault`. The in-memory map is replaced only after the server stored
 * it; on failure the prior state is preserved.
 *
 * The vault stays open for months in several tabs and browsers. If one of them
 * changed it since this tab read it, the server refuses, and `updater` runs again
 * on the newer vault, so nobody's change is lost. It may therefore run more
 * than once.
 *
 * Throws `VaultLockedError` when the vault is locked (logged out).
 */
export async function mutateVault(
  updater: (current: VaultCleartext) => VaultCleartext,
): Promise<void> {
  for (let attempt = 1; ; attempt += 1) {
    const before = live;
    if (before === null) {
      throw new VaultLockedError();
    }
    const map = updater(before.map);
    const blob = await encryptVault(before.key, map);
    try {
      await updateVaultRequest({
        ciphertext_vault: bytesToBase64Url(blob),
        replaces: before.nonce,
      });
    } catch (exc) {
      const changed = exc instanceof ApiError && exc.code === "vault_changed";
      if (!changed || attempt === MAX_ATTEMPTS) {
        throw exc;
      }
      await rereadVault();
      continue;
    }
    // Signed out, or another change went through, while the request was out.
    if (live === before) {
      setLive({ ...before, map, nonce: vaultNonce(blob) });
    }
    return;
  }
}

/** The stored vault and the session's piece, if this tab's person is still signed in. */
async function readOwnVault(): Promise<VaultResponse> {
  const answer = await readVaultRequest();
  if (live === null || live.session.userId !== answer.user_id) {
    // Somebody else signed in on this browser: this tab is no longer theirs.
    setLive(null);
    throw new VaultLockedError();
  }
  return answer;
}

/** Take over the stored vault. Locks the tab if its data key no longer opens it. */
async function rereadVault(): Promise<void> {
  const before = live;
  const answer = await readOwnVault();
  if (before === null) {
    throw new VaultLockedError();
  }
  const blob = base64UrlToBytes(answer.ciphertext_vault);
  try {
    const map = await decryptVault(before.key, blob);
    setLive({ ...before, map, nonce: vaultNonce(blob) });
  } catch {
    // The account was recovered: it has a new data key.
    setLive(null);
    throw new VaultLockedError();
  }
}

// ---------------------------------------------------------------------------
// Password change — prove the old one, lock the same data key with the new one
// ---------------------------------------------------------------------------

/** The data key in clear, from this browser's copy. The caller wipes it. */
async function dataKeyFromCopy(): Promise<Uint8Array> {
  const { vault_unlock: piece } = await readOwnVault();
  const lock = await importKey(base64UrlToBytes(piece));
  // Another tab may have stored a newer copy; a browser that stores none has
  // only the one in memory.
  for (const copy of [await readCopy(), live?.copy ?? null]) {
    if (copy !== null) {
      try {
        return await openDataKey(lock, DOMAINS.browserCopy, copy);
      } catch {
        // Locked with an earlier session's piece.
      }
    }
  }
  throw new VaultLockedError();
}

/**
 * Change the password. Derives the old `auth_proof` to prove possession of the
 * current password, and locks the data key with a key made from the new one. The
 * vault is not sent: its key stays the same (D11).
 *
 * A new password the rules do not allow is refused before anything is sent
 * (`PasswordRefusedError`).
 *
 * The server ends every session of the account and gives this browser a new
 * one, so the caller stays signed in and everybody else's copy is useless.
 */
export async function changePassword(
  oldPassword: string,
  newPassword: string,
): Promise<void> {
  if (live === null) {
    throw new VaultLockedError();
  }
  const { username } = live.session;
  requireAcceptablePassword(newPassword, username);
  const oldParams = await fetchLoginParams(username);
  const { authProof: oldProof } = await derivePasswordMaterial(
    oldPassword,
    oldParams.saltM,
    oldParams.iterations,
  );
  // Mint a fresh salt for the new password — never reuse the old one.
  const salt = randomBytes(SALT_BYTES);
  const { authProof, kek } = await derivePasswordMaterial(
    newPassword,
    salt,
    DEFAULT_PBKDF2_ITERATIONS,
  );
  const dataKey = await dataKeyFromCopy();
  try {
    const locked = await lockDataKey(kek, DOMAINS.passwordCopy, dataKey);
    const response = await changePasswordRequest({
      auth_proof_old: bytesToBase64Url(oldProof),
      auth_proof_new: bytesToBase64Url(authProof),
      salt_m: bytesToBase64Url(salt),
      locked_data_key: bytesToBase64Url(locked),
      kdf_algo: DEFAULT_KDF_ALGO,
      pbkdf2_iterations: DEFAULT_PBKDF2_ITERATIONS,
    });
    const copy = await keepBrowserCopy(dataKey, response.vault_unlock);
    if (live !== null) {
      setLive({ ...live, copy });
    }
  } finally {
    dataKey.fill(0);
  }
}

// ---------------------------------------------------------------------------
// Sign-out — wipe local state + DELETE /api/auth/session
// ---------------------------------------------------------------------------

/**
 * Lock this browser's tabs, delete its copy of the data key and end the server
 * session, or every session of the account with `everywhere`. Everything local
 * goes before the request fires, so a slow or failed response cannot leave
 * secrets reachable from a stale render.
 *
 * Resolves to whether the server confirmed it. A session has no time limit by
 * default (D130), so after a failure it is still open: the caller must say so.
 */
export async function signOutUser(everywhere = false): Promise<boolean> {
  resetLocalState();
  tellOtherTabs(null);
  await deleteCopy();
  try {
    await (everywhere ? signOutEverywhereRequest() : signOutRequest());
    return true;
  } catch (exc) {
    // The session had already ended: what the person asked for.
    return sessionHasEnded(exc);
  }
}

/**
 * Lock this tab — drop the data key and the opened vault without a network
 * call. Also what `api.ts` does when the server says the session has ended.
 */
export function resetLocalState(): void {
  setLive(null);
}

// ---------------------------------------------------------------------------
// Convenience helpers exported for the provider-keys / EDGAR card cache
// ---------------------------------------------------------------------------

/**
 * Read a copy of the providers section of the live vault. Returns
 * `{}` when the vault is locked.
 */
export function readProviders(): Readonly<Record<string, VaultProviderEntry>> {
  return (live?.map ?? EMPTY_VAULT).providers;
}

/** Read the EDGAR identity slot or `null` if not set / vault locked. */
export function readEdgarIdentity(): VaultEdgarIdentity | null {
  return live?.map.edgar ?? null;
}
