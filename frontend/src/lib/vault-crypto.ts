// The vault's cryptography: keys, formats and nothing that keeps state.
//
// Each person has one random 256-bit data key (D11), which encrypts their vault and
// their chats (D10).
// It exists in clear only for a moment, as bytes, while a copy of it is locked or
// opened; the caller wipes them. What stays is a non-extractable `CryptoKey`.
//
//   password copy   the data key, locked with a key made from the password; the
//                   server stores it, and a password change replaces only this
//   browser copy    the data key, locked with the session's random piece; this
//                   browser stores it (`vault-copy.ts`), the server holds the piece
//   escrow copy     the data key, locked with the organisation's public key; only
//                   in the organisation-recoverable mode (D61, D134)
//
// From the password: PBKDF2-SHA256, then HKDF-SHA256 twice under DISTINCT `info`
// strings. `auth_proof` ("sec-gs/auth/v1") goes to the server and proves the
// password; the KEK ("sec-gs/kek/v1") never leaves the tab and locks the password
// copy. One string for both would let the server open the data key.
//
// Formats, version 1. Every blob starts with its version byte, and the domain in its
// associated data (or OAEP label) keeps one kind from opening as another:
//
//   vault, password copy, browser copy:
//     01 | nonce (12) | AES-256-GCM(key, plaintext) with its 16-byte tag
//     associated data: domain | 00 | 01
//   the question and the answer of a chat turn:
//     the same, with associated data domain | 00 | 01 | conversation ID | turn ID
//     (16 bytes each), so neither opens in another turn's place
//   escrow copy:
//     01 | SHA-256 of the public key's SPKI (32) | RSA-OAEP-SHA-256(data key)
//     label: domain | 00 | 01
//
// A changed format is a new version, never an edit of this one. The known-answer
// vectors in `tests/fixtures/vault-vectors.json` lock them here and in the server's
// tests; `core/vault_formats.py` checks the shapes before the server stores a blob.

/** PBKDF2 iteration count enforced on every fresh enrolment. */
export const DEFAULT_PBKDF2_ITERATIONS = 600_000;

/** Algorithm slug for fresh enrolments. Forward-only rotation seam. */
export const DEFAULT_KDF_ALGO = "pbkdf2-sha256" as const;

/** Salt size in bytes (`SALT_BYTES` on the backend). */
export const SALT_BYTES = 16;

const FORMAT_VERSION = 1;
const NONCE_BYTES = 12;
const KEY_BYTES = 32;

/** HKDF `info` for the auth proof — distinct from the KEK domain. */
export const HKDF_AUTH_INFO = "sec-gs/auth/v1";

/** HKDF `info` for the KEK — distinct from the auth-proof domain. */
export const HKDF_KEK_INFO = "sec-gs/kek/v1";

/** What a blob is. Part of its associated data, so no kind opens as another. */
export const DOMAINS = {
  vault: "sec-gs/vault/v1",
  passwordCopy: "sec-gs/vault-key/password/v1", // pragma: allowlist secret
  browserCopy: "sec-gs/vault-key/browser/v1",
  escrowCopy: "sec-gs/vault-key/escrow/v1",
  chatQuestion: "sec-gs/chat/question/v1",
  chatAnswer: "sec-gs/chat/answer/v1",
} as const;

/** Output width of both HKDF derivations (one PBKDF2 + one AES-GCM key). */
const HKDF_OUTPUT_BITS = 256;

export class CryptoUnavailableError extends Error {
  constructor() {
    super("WebCrypto subtle is unavailable in this runtime.");
    this.name = "CryptoUnavailableError";
  }
}

export class InvalidPasswordError extends Error {
  constructor() {
    super("Password is incorrect or the vault is corrupted.");
    this.name = "InvalidPasswordError";
  }
}

export interface VaultProviderEntry {
  /** Provider API key in clear. Stored only encrypted; sent only as a request header. */
  readonly value: string;
  /** ISO timestamp of the last mutation. Carried for operator triage. */
  readonly updated_at: string;
}

export interface VaultEdgarIdentity {
  readonly name: string;
  readonly email: string;
}

export interface VaultCleartext {
  readonly providers: Readonly<Record<string, VaultProviderEntry>>;
  readonly edgar: VaultEdgarIdentity | null;
}

export const EMPTY_VAULT: VaultCleartext = Object.freeze({
  providers: Object.freeze({}),
  edgar: null,
});

function subtle(): SubtleCrypto {
  const sub = globalThis.crypto?.subtle;
  if (sub === undefined) {
    throw new CryptoUnavailableError();
  }
  return sub;
}

export function randomBytes(length: number): Uint8Array {
  const buf = new Uint8Array(length);
  globalThis.crypto.getRandomValues(buf);
  return buf;
}

function utf8(value: string): Uint8Array {
  return new TextEncoder().encode(value);
}

// Base64url, the wire encoding of every binary field. The backend uses the same
// alphabet; padding is stripped in both directions.

export function bytesToBase64Url(bytes: Uint8Array): string {
  let binary = "";
  const CHUNK = 0x8000;
  for (let i = 0; i < bytes.length; i += CHUNK) {
    binary += String.fromCharCode(...bytes.subarray(i, i + CHUNK));
  }
  const b64 = btoa(binary);
  return b64.replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

export function base64UrlToBytes(value: string): Uint8Array {
  // Restore the standard alphabet and pad.
  let b64 = value.replace(/-/g, "+").replace(/_/g, "/");
  const padding = (4 - (b64.length % 4)) % 4;
  b64 += "=".repeat(padding);
  const binary = atob(b64);
  const out = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) {
    out[i] = binary.charCodeAt(i);
  }
  return out;
}

// ---------------------------------------------------------------------------
// From the password
// ---------------------------------------------------------------------------

export interface DerivedMaterial {
  /** 32-byte HKDF output for `/api/auth/login` and `/api/auth/enrol`. */
  readonly authProof: Uint8Array;
  /** Non-extractable AES-GCM-256 key. Locks and opens the data key, nothing else. */
  readonly kek: CryptoKey;
}

/**
 * Derive `auth_proof` + `kek` from a user-supplied password and salt.
 *
 * Iterations are taken from the parameter — production code passes the
 * value the server returned from `/api/auth/login-params`, tests pass a
 * low value so the suite stays fast.
 *
 * Both outputs are produced under DISTINCT HKDF `info` strings. The
 * `auth_proof` is harmless to ship over the wire — it cannot be reversed
 * to the password (PBKDF2 cost) and it cannot open the data key (the
 * KEK uses a different HKDF context). Collapsing the two contexts would
 * break the model — the test net pins this invariant.
 */
export async function derivePasswordMaterial(
  password: string,
  saltM: Uint8Array,
  iterations: number,
): Promise<DerivedMaterial> {
  if (password.length === 0) {
    throw new Error("Password must not be empty.");
  }
  if (iterations < 1) {
    throw new Error("PBKDF2 iterations must be positive.");
  }
  const sub = subtle();
  // 1) Import the password as a PBKDF2 base key. usages: deriveBits so
  //    we can feed the PBKDF2 output into a separate HKDF stage.
  const pbkdf2Base = await sub.importKey(
    "raw",
    utf8(password) as BufferSource,
    { name: "PBKDF2" },
    false,
    ["deriveBits"],
  );
  // 2) Derive 256 bits via PBKDF2 over (password, salt_m, iterations).
  const stretched = new Uint8Array(
    await sub.deriveBits(
      {
        name: "PBKDF2",
        salt: saltM as BufferSource,
        iterations,
        hash: "SHA-256",
      },
      pbkdf2Base,
      HKDF_OUTPUT_BITS,
    ),
  );
  // 3) Re-import the PBKDF2 output as an HKDF base key so we can run
  //    two independent HKDF derivations against it.
  const hkdfBase = await sub.importKey(
    "raw",
    stretched as BufferSource,
    { name: "HKDF" },
    false,
    ["deriveBits", "deriveKey"],
  );
  // 4) Derive the 32-byte `auth_proof` under the auth domain. We use
  //    `deriveBits` so we can ship the raw bytes on the wire.
  const authProofBuf = await sub.deriveBits(
    {
      name: "HKDF",
      hash: "SHA-256",
      // HKDF-Extract takes a salt; RFC 5869 §2.2 permits a zero-length
      // salt (it then collapses to a string of zero octets). The
      // `info` parameter is the contextual differentiator.
      salt: new Uint8Array(0) as BufferSource,
      info: utf8(HKDF_AUTH_INFO) as BufferSource,
    },
    hkdfBase,
    HKDF_OUTPUT_BITS,
  );
  const authProof = new Uint8Array(authProofBuf);
  // 5) Derive the KEK under the KEK domain. `deriveKey` returns a
  //    non-extractable AES-GCM CryptoKey — `exportKey` against it
  //    throws, so an XSS in the page cannot dump the raw bytes.
  const kek = await sub.deriveKey(
    {
      name: "HKDF",
      hash: "SHA-256",
      salt: new Uint8Array(0) as BufferSource,
      info: utf8(HKDF_KEK_INFO) as BufferSource,
    },
    hkdfBase,
    { name: "AES-GCM", length: 256 },
    false,
    ["encrypt", "decrypt"],
  );
  return { authProof, kek };
}

// ---------------------------------------------------------------------------
// Sealing and opening
// ---------------------------------------------------------------------------

type SealedDomain = (typeof DOMAINS)[Exclude<
  keyof typeof DOMAINS,
  "escrowCopy"
>];

const NO_PLACE = new Uint8Array(0);

/** `place`: where the blob belongs, for a kind of which a person has many. */
function associatedData(
  domain: string,
  place: Uint8Array = NO_PLACE,
): Uint8Array {
  return new Uint8Array([...utf8(domain), 0, FORMAT_VERSION, ...place]);
}

function concat(...parts: Uint8Array[]): Uint8Array {
  const out = new Uint8Array(parts.reduce((sum, part) => sum + part.length, 0));
  let at = 0;
  for (const part of parts) {
    out.set(part, at);
    at += part.length;
  }
  return out;
}

/** Encrypt under a fresh nonce. Reusing one with the same key would be catastrophic. */
async function seal(
  key: CryptoKey,
  domain: SealedDomain,
  plaintext: Uint8Array,
  place: Uint8Array = NO_PLACE,
): Promise<Uint8Array> {
  const nonce = randomBytes(NONCE_BYTES);
  const sealed = await subtle().encrypt(
    {
      name: "AES-GCM",
      iv: nonce as BufferSource,
      additionalData: associatedData(domain, place) as BufferSource,
    },
    key,
    plaintext as BufferSource,
  );
  return concat(new Uint8Array([FORMAT_VERSION]), nonce, new Uint8Array(sealed));
}

/** Every failure is the same `InvalidPasswordError`: wrong key, wrong kind, altered. */
async function open(
  key: CryptoKey,
  domain: SealedDomain,
  blob: Uint8Array,
  place: Uint8Array = NO_PLACE,
): Promise<Uint8Array> {
  if (blob[0] !== FORMAT_VERSION) {
    throw new InvalidPasswordError();
  }
  try {
    return new Uint8Array(
      await subtle().decrypt(
        {
          name: "AES-GCM",
          iv: blob.subarray(1, 1 + NONCE_BYTES) as BufferSource,
          additionalData: associatedData(domain, place) as BufferSource,
        },
        key,
        blob.subarray(1 + NONCE_BYTES) as BufferSource,
      ),
    );
  } catch {
    throw new InvalidPasswordError();
  }
}

// ---------------------------------------------------------------------------
// The data key and its locked copies
// ---------------------------------------------------------------------------

/** A new person's data key, in clear. Wipe it with `fill(0)` once it is locked. */
export function newDataKey(): Uint8Array {
  return randomBytes(KEY_BYTES);
}

/** 32 bytes as an AES-256-GCM key that no script can read back. */
export function importKey(bytes: Uint8Array): Promise<CryptoKey> {
  return subtle().importKey(
    "raw",
    bytes as BufferSource,
    { name: "AES-GCM" },
    false,
    ["encrypt", "decrypt"],
  );
}

type CopyDomain = (typeof DOMAINS)["passwordCopy" | "browserCopy"];

export function lockDataKey(
  key: CryptoKey,
  domain: CopyDomain,
  dataKey: Uint8Array,
): Promise<Uint8Array> {
  return seal(key, domain, dataKey);
}

/** The data key in clear. Wipe it with `fill(0)` as soon as it is imported. */
export async function openDataKey(
  key: CryptoKey,
  domain: CopyDomain,
  copy: Uint8Array,
): Promise<Uint8Array> {
  const dataKey = await open(key, domain, copy);
  if (dataKey.length !== KEY_BYTES) {
    throw new InvalidPasswordError();
  }
  return dataKey;
}

/** Lock a copy that only the organisation's private key opens (D61). */
export async function lockForOrganisation(
  publicKey: Uint8Array,
  dataKey: Uint8Array,
): Promise<Uint8Array> {
  const key = await subtle().importKey(
    "spki",
    publicKey as BufferSource,
    { name: "RSA-OAEP", hash: "SHA-256" },
    false,
    ["encrypt"],
  );
  const locked = await subtle().encrypt(
    {
      name: "RSA-OAEP",
      label: associatedData(DOMAINS.escrowCopy) as BufferSource,
    },
    key,
    dataKey as BufferSource,
  );
  const fingerprint = await subtle().digest("SHA-256", publicKey as BufferSource);
  return concat(
    new Uint8Array([FORMAT_VERSION]),
    new Uint8Array(fingerprint),
    new Uint8Array(locked),
  );
}

// ---------------------------------------------------------------------------
// The vault
// ---------------------------------------------------------------------------

export function encryptVault(
  dataKey: CryptoKey,
  plain: VaultCleartext,
): Promise<Uint8Array> {
  return seal(dataKey, DOMAINS.vault, utf8(JSON.stringify(plain)));
}

/** Malformed content is the same `InvalidPasswordError` as a wrong key. */
export async function decryptVault(
  dataKey: CryptoKey,
  blob: Uint8Array,
): Promise<VaultCleartext> {
  const plaintext = await open(dataKey, DOMAINS.vault, blob);
  let parsed: unknown;
  try {
    parsed = JSON.parse(new TextDecoder().decode(plaintext));
  } catch {
    throw new InvalidPasswordError();
  }
  return normaliseVault(parsed);
}

/** A vault's nonce, as the server compares it: it names that one write. */
export function vaultNonce(blob: Uint8Array): string {
  return bytesToBase64Url(blob.subarray(1, 1 + NONCE_BYTES));
}

// ---------------------------------------------------------------------------
// Chat turns
// ---------------------------------------------------------------------------

type ChatDomain = (typeof DOMAINS)["chatQuestion" | "chatAnswer"];

/** Which turn of which conversation a chat blob belongs to: two UUIDs. */
export interface ChatPlace {
  readonly conversationId: string;
  readonly turnId: string;
}

const UUID = /^[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}$/i;

function placeBytes({ conversationId, turnId }: ChatPlace): Uint8Array {
  if (!UUID.test(conversationId) || !UUID.test(turnId)) {
    throw new Error("A chat turn is named by two UUIDs.");
  }
  const hex = (conversationId + turnId).replace(/-/g, "");
  return Uint8Array.from({ length: 32 }, (_, i) =>
    parseInt(hex.slice(2 * i, 2 * i + 2), 16),
  );
}

export function encryptChatText(
  dataKey: CryptoKey,
  domain: ChatDomain,
  place: ChatPlace,
  text: string,
): Promise<Uint8Array> {
  return seal(dataKey, domain, utf8(text), placeBytes(place));
}

export async function decryptChatText(
  dataKey: CryptoKey,
  domain: ChatDomain,
  place: ChatPlace,
  blob: Uint8Array,
): Promise<string> {
  return new TextDecoder().decode(
    await open(dataKey, domain, blob, placeBytes(place)),
  );
}

// ---------------------------------------------------------------------------
// Reading a vault's content
// ---------------------------------------------------------------------------

function normaliseVault(value: unknown): VaultCleartext {
  if (typeof value !== "object" || value === null) {
    throw new InvalidPasswordError();
  }
  const record = value as Record<string, unknown>;
  // Providers — accept either the legacy `{name: value}` shape (in case
  // a server-side migration ever materialises one) or the documented
  // `{name: {value, updated_at}}` shape. We normalise to the latter.
  const providersIn =
    typeof record.providers === "object" && record.providers !== null
      ? (record.providers as Record<string, unknown>)
      : {};
  const providers: Record<string, VaultProviderEntry> = {};
  for (const [name, entry] of Object.entries(providersIn)) {
    if (typeof entry === "string") {
      providers[name] = Object.freeze({
        value: entry,
        updated_at: "1970-01-01T00:00:00Z",
      });
      continue;
    }
    if (typeof entry !== "object" || entry === null) {
      continue;
    }
    const obj = entry as Record<string, unknown>;
    if (typeof obj.value !== "string") {
      continue;
    }
    const updatedAt =
      typeof obj.updated_at === "string"
        ? obj.updated_at
        : "1970-01-01T00:00:00Z";
    providers[name] = Object.freeze({ value: obj.value, updated_at: updatedAt });
  }
  // EDGAR identity — explicit null means "never set". Reject anything else
  // shapeless rather than half-populating.
  let edgar: VaultEdgarIdentity | null = null;
  if (record.edgar !== undefined && record.edgar !== null) {
    if (typeof record.edgar !== "object") {
      throw new InvalidPasswordError();
    }
    const e = record.edgar as Record<string, unknown>;
    if (typeof e.name === "string" && typeof e.email === "string") {
      edgar = Object.freeze({ name: e.name, email: e.email });
    }
  }
  return Object.freeze({
    providers: Object.freeze(providers),
    edgar,
  });
}
