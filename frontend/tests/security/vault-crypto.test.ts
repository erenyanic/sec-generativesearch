// The vault's formats, against vectors the server's tests check as well
// (`tests/core/test_vault_formats.py`), and what each key can and cannot open.

import { afterEach, describe, expect, it, vi } from "vitest";

import vectors from "../fixtures/vault-vectors.json";
import {
  base64UrlToBytes,
  decryptChatText,
  decryptVault,
  DEFAULT_PBKDF2_ITERATIONS,
  derivePasswordMaterial,
  DOMAINS,
  encryptChatText,
  encryptVault,
  HKDF_AUTH_INFO,
  HKDF_KEK_INFO,
  importKey,
  lockDataKey,
  lockForOrganisation,
  newDataKey,
  openDataKey,
  vaultNonce,
  type VaultCleartext,
} from "@/lib/vault-crypto";

function bytes(hex: string): Uint8Array {
  return new Uint8Array((hex.match(/../g) ?? []).map((pair) => parseInt(pair, 16)));
}

function hex(value: Uint8Array): string {
  return Array.from(value, (byte) => byte.toString(16).padStart(2, "0")).join("");
}

/** The next random value the module asks for. */
function pinRandom(value: Uint8Array): void {
  vi.spyOn(globalThis.crypto, "getRandomValues").mockImplementationOnce((target) => {
    (target as Uint8Array).set(value);
    return target;
  });
}

afterEach(() => {
  vi.restoreAllMocks();
});

const plaintext = JSON.parse(vectors.vault.plaintext) as VaultCleartext;

describe("known-answer vectors", () => {
  it("[D115] derives the proof and the key-encryption key", async () => {
    const source = vectors.password;
    expect([HKDF_AUTH_INFO, HKDF_KEK_INFO, DEFAULT_PBKDF2_ITERATIONS]).toEqual([
      source.auth_info,
      source.kek_info,
      source.iterations,
    ]);
    const { authProof, kek } = await derivePasswordMaterial(
      source.password,
      bytes(source.salt),
      source.iterations,
    );
    expect(hex(authProof)).toBe(source.auth_proof);
    // The KEK cannot be read back, so it proves itself on the password copy.
    const copy = bytes(vectors.password_copy.blob);
    expect(hex(await openDataKey(kek, DOMAINS.passwordCopy, copy))).toBe(vectors.data_key);
  });

  it.each([
    ["password copy", DOMAINS.passwordCopy, vectors.password_copy, vectors.password.kek],
    ["browser copy", DOMAINS.browserCopy, vectors.browser_copy, vectors.browser_copy.piece],
  ] as const)("[D115] opens and makes the %s", async (_, domain, vector, key) => {
    expect(domain).toBe(vector.domain);
    const lock = await importKey(bytes(key));
    const opened = await openDataKey(lock, domain, bytes(vector.blob));
    expect(hex(opened)).toBe(vectors.data_key);
    pinRandom(bytes(vector.nonce));
    expect(hex(await lockDataKey(lock, domain, bytes(vectors.data_key)))).toBe(vector.blob);
  });

  it("[D115] opens and makes the vault", async () => {
    expect(DOMAINS.vault).toBe(vectors.vault.domain);
    const key = await importKey(bytes(vectors.data_key));
    const blob = bytes(vectors.vault.blob);
    expect(await decryptVault(key, blob)).toEqual(plaintext);
    expect(hex(base64UrlToBytes(vaultNonce(blob)))).toBe(vectors.vault.nonce);
    pinRandom(bytes(vectors.vault.nonce));
    expect(hex(await encryptVault(key, plaintext))).toBe(vectors.vault.blob);
  });

  it.each([
    ["question", DOMAINS.chatQuestion, vectors.chat.question],
    ["answer", DOMAINS.chatAnswer, vectors.chat.answer],
  ] as const)("[D10] opens and makes the %s of a chat turn", async (_, domain, vector) => {
    expect(domain).toBe(vector.domain);
    const key = await importKey(bytes(vectors.data_key));
    const place = {
      conversationId: vectors.chat.conversation_id,
      turnId: vectors.chat.turn_id,
    };
    expect(await decryptChatText(key, domain, place, bytes(vector.blob))).toBe(
      vector.plaintext,
    );
    pinRandom(bytes(vector.nonce));
    expect(hex(await encryptChatText(key, domain, place, vector.plaintext))).toBe(
      vector.blob,
    );
  });

  it("[D61] makes an escrow copy the private key opens, like the vector's", async () => {
    const source = vectors.escrow_copy;
    expect(DOMAINS.escrowCopy).toBe(source.domain);
    const spki = bytes(source.public_key_spki);
    const made = await lockForOrganisation(spki, bytes(vectors.data_key));
    const vector = bytes(source.blob);
    // The same version and key fingerprint; RSA-OAEP itself is random.
    expect(hex(made.subarray(0, 33))).toBe(hex(vector.subarray(0, 33)));
    expect(hex(made)).not.toBe(source.blob);
    const privateKey = await crypto.subtle.importKey(
      "pkcs8",
      bytes(source.private_key_pkcs8) as BufferSource,
      { name: "RSA-OAEP", hash: "SHA-256" },
      false,
      ["decrypt"],
    );
    const label = new Uint8Array([...new TextEncoder().encode(source.domain), 0, 1]);
    for (const copy of [made, vector]) {
      const opened = await crypto.subtle.decrypt(
        { name: "RSA-OAEP", label },
        privateKey,
        copy.subarray(33) as BufferSource,
      );
      expect(hex(new Uint8Array(opened))).toBe(vectors.data_key);
    }
  });
});

describe("what does not open", () => {
  it("[D11] keeps every kind of blob apart, under the very same key", async () => {
    expect(new Set(Object.values(DOMAINS)).size).toBe(6);
    const key = await importKey(newDataKey());
    const dataKey = newDataKey();
    const password = await lockDataKey(key, DOMAINS.passwordCopy, dataKey);
    const browser = await lockDataKey(key, DOMAINS.browserCopy, dataKey);
    const vault = await encryptVault(key, plaintext);
    // Started one at a time: a rejection that nobody awaits yet fails the whole run.
    for (const wrong of [
      () => openDataKey(key, DOMAINS.browserCopy, password),
      () => openDataKey(key, DOMAINS.passwordCopy, browser),
      () => openDataKey(key, DOMAINS.passwordCopy, vault),
      () => decryptVault(key, password),
    ]) {
      await expect(wrong()).rejects.toThrow("Password is incorrect or the vault is corrupted.");
    }
  });

  it("[D10] opens a chat turn as what it is and where it belongs, nowhere else", async () => {
    const key = await importKey(newDataKey());
    const place = { conversationId: crypto.randomUUID(), turnId: crypto.randomUUID() };
    const other = crypto.randomUUID();
    const blob = await encryptChatText(key, DOMAINS.chatQuestion, place, "hello");
    const stranger = await importKey(newDataKey());
    for (const wrong of [
      () => decryptChatText(key, DOMAINS.chatAnswer, place, blob),
      () => decryptChatText(key, DOMAINS.chatQuestion, { ...place, turnId: other }, blob),
      () => decryptChatText(key, DOMAINS.chatQuestion, { ...place, conversationId: other }, blob),
      () => decryptChatText(stranger, DOMAINS.chatQuestion, place, blob),
      () => decryptVault(key, blob),
    ]) {
      await expect(wrong()).rejects.toThrow(/corrupted/);
    }
    // Written like a UUID in capitals it is the same place; anything else is refused.
    const capitals = { ...place, turnId: place.turnId.toUpperCase() };
    expect(await decryptChatText(key, DOMAINS.chatQuestion, capitals, blob)).toBe("hello");
    const nowhere = { ...place, turnId: "1" };
    expect(() => encryptChatText(key, DOMAINS.chatQuestion, nowhere, "x")).toThrow(/UUID/);
  });

  it("[D115] refuses another format version, an altered blob and a cut one", async () => {
    const key = await importKey(newDataKey());
    const blob = await encryptVault(key, plaintext);
    const version = blob.slice();
    version[0] = 2;
    const altered = blob.slice();
    altered[altered.length - 1]! ^= 1;
    for (const bad of [version, altered, blob.slice(0, 20), new Uint8Array()]) {
      await expect(decryptVault(key, bad)).rejects.toThrow(/corrupted/);
    }
  });

  it("[D11] never hands out a key a script could read back", async () => {
    const key = await importKey(newDataKey());
    await expect(crypto.subtle.exportKey("raw", key)).rejects.toThrow();
  });
});
