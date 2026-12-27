// Pattern D crypto + state machine regression net.
//
// What this test file pins:
//
//   1. PBKDF2 + HKDF split — the same password + salt MUST produce the
//      same auth_proof + a KEK that round-trips a vault. Changing the
//      derivation breaks every enrolled user, so the test fixtures use
//      a deterministic vector.
//   2. `info` strings are LOAD-BEARING and DISTINCT — using either
//      string twice MUST yield different output. Collapsing them turns
//      `auth_hash` into a decryption-capable artefact.
//   3. KEK is non-extractable — `crypto.subtle.exportKey` MUST refuse.
//      A future XSS landing on the page cannot dump the raw key bytes.
//   4. Fresh nonce per write — two `encryptVault` calls against the same
//      cleartext MUST yield two different IVs (and two different
//      ciphertexts). AES-GCM IV reuse against the same key is
//      catastrophic.
//   5. base64url helpers round-trip arbitrary bytes (no alphabet drift).
//   6. login / enrol / sign-out wire shape — the network seams are
//      mocked; we assert what crosses the wire, never the password.
//   7. Sign-out wipes module-local state BEFORE the network call fires.
//   8. Across page loads, tabs and accounts (D8): the vault stays open for as
//      long as the session, and not a moment longer.

import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import openapi from "../../openapi.json";
import * as apiModule from "@/lib/api";
import { PasswordRefusedError } from "@/lib/password-policy";
import {
  changePassword,
  enrolUser,
  isUnlocked,
  loginUser,
  mutateVault,
  readEdgarIdentity,
  readProviders,
  resetLocalState,
  signOutUser,
  snapshot,
  subscribe,
  type VaultCleartext,
} from "@/lib/user-vault";
import {
  base64UrlToBytes,
  bytesToBase64Url,
  decryptVault,
  derivePasswordMaterial,
  DOMAINS,
  EMPTY_VAULT,
  encryptVault,
  HKDF_AUTH_INFO,
  HKDF_KEK_INFO,
  importKey,
  openDataKey,
} from "@/lib/vault-crypto";
import {
  FakeBackend,
  installIndexedDb,
  makeAccount,
  openTab,
  TEST_ITERATIONS,
  type BrowserDatabases,
} from "./_vault-harness";

afterEach(() => {
  resetLocalState();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe("derivePasswordMaterial", () => {
  it("is deterministic over (password, salt, iterations)", async () => {
    const salt = new Uint8Array(16).fill(0x41);
    const first = await derivePasswordMaterial("correct horse", salt, TEST_ITERATIONS);
    const second = await derivePasswordMaterial("correct horse", salt, TEST_ITERATIONS);
    expect(first.authProof).toEqual(second.authProof);
  });

  it("changes when the password changes", async () => {
    const salt = new Uint8Array(16).fill(0x42);
    const a = await derivePasswordMaterial("alpha", salt, TEST_ITERATIONS);
    const b = await derivePasswordMaterial("beta", salt, TEST_ITERATIONS);
    expect(a.authProof).not.toEqual(b.authProof);
  });

  it("changes when the salt changes", async () => {
    const a = await derivePasswordMaterial(
      "p", new Uint8Array(16).fill(0x01), TEST_ITERATIONS,
    );
    const b = await derivePasswordMaterial(
      "p", new Uint8Array(16).fill(0x02), TEST_ITERATIONS,
    );
    expect(a.authProof).not.toEqual(b.authProof);
  });

  it("produces a 32-byte auth_proof", async () => {
    const { authProof } = await derivePasswordMaterial(
      "x", new Uint8Array(16), TEST_ITERATIONS,
    );
    expect(authProof.byteLength).toBe(32);
  });

  it("refuses an empty password", async () => {
    await expect(
      derivePasswordMaterial("", new Uint8Array(16), TEST_ITERATIONS),
    ).rejects.toThrow(/password/i);
  });

  it("refuses zero iterations", async () => {
    await expect(
      derivePasswordMaterial("p", new Uint8Array(16), 0),
    ).rejects.toThrow();
  });
});

describe("HKDF info domain separation (load-bearing)", () => {
  it("authProof and KEK output do not collide for the same input", async () => {
    // The KEK is non-extractable, so we can't compare bytes. Instead
    // we round-trip a ciphertext encrypted under the KEK and then try
    // to "decrypt" the same blob under a fake KEK derived as if the
    // info string were the auth one. The fake decrypt MUST fail.
    const salt = new Uint8Array(16).fill(0x55);
    const { kek } = await derivePasswordMaterial("p", salt, TEST_ITERATIONS);
    const blob = await encryptVault(kek, EMPTY_VAULT);
    // Reconstruct a key as if HKDF was run with the AUTH info string
    // — by importing the 32-byte authProof as an AES-GCM key and
    // attempting to decrypt. The auth proof is the wrong domain; the
    // decrypt MUST throw (auth-tag mismatch).
    const { authProof } = await derivePasswordMaterial("p", salt, TEST_ITERATIONS);
    const fakeKek = await globalThis.crypto.subtle.importKey(
      "raw",
      authProof as BufferSource,
      { name: "AES-GCM" },
      false,
      ["decrypt"],
    );
    await expect(decryptVault(fakeKek, blob)).rejects.toThrow();
  });

  it("info constants are DISTINCT strings — collapsing them breaks the model", () => {
    expect(HKDF_AUTH_INFO).not.toBe(HKDF_KEK_INFO);
    expect(HKDF_AUTH_INFO).toMatch(/sec-gs\/auth/);
    expect(HKDF_KEK_INFO).toMatch(/sec-gs\/kek/);
  });
});

describe("KEK extractability", () => {
  it("refuses exportKey on the derived KEK", async () => {
    const salt = new Uint8Array(16).fill(0xaa);
    const { kek } = await derivePasswordMaterial("p", salt, TEST_ITERATIONS);
    await expect(
      globalThis.crypto.subtle.exportKey("raw", kek),
    ).rejects.toThrow();
  });
});

describe("encryptVault / decryptVault", () => {
  it("round-trips a vault under the same KEK", async () => {
    const salt = new Uint8Array(16).fill(0x11);
    const { kek } = await derivePasswordMaterial("p", salt, TEST_ITERATIONS);
    const plain: VaultCleartext = {
      providers: {
        openai: { value: "sk-test-key", updated_at: "2026-05-26T00:00:00Z" }, // pragma: allowlist secret
      },
      edgar: { name: "Pat", email: "pat@example.com" },
    };
    const blob = await encryptVault(kek, plain);
    const decoded = await decryptVault(kek, blob);
    expect(decoded.providers.openai?.value).toBe("sk-test-key"); // pragma: allowlist secret
    expect(decoded.edgar).toEqual({ name: "Pat", email: "pat@example.com" });
  });

  it("uses a fresh IV per write (AES-GCM IV reuse is catastrophic)", async () => {
    const salt = new Uint8Array(16);
    const { kek } = await derivePasswordMaterial("p", salt, TEST_ITERATIONS);
    const blobA = await encryptVault(kek, EMPTY_VAULT);
    const blobB = await encryptVault(kek, EMPTY_VAULT);
    expect(blobA.subarray(1, 13)).not.toEqual(blobB.subarray(1, 13));
    expect(blobA.subarray(13)).not.toEqual(blobB.subarray(13));
  });

  it("rejects a wrong KEK with InvalidPasswordError", async () => {
    const salt = new Uint8Array(16);
    const { kek: realKek } = await derivePasswordMaterial("right", salt, TEST_ITERATIONS);
    const { kek: wrongKek } = await derivePasswordMaterial("wrong", salt, TEST_ITERATIONS);
    const blob = await encryptVault(realKek, EMPTY_VAULT);
    await expect(decryptVault(wrongKek, blob)).rejects.toThrow(/password/i);
  });
});

describe("base64url helpers (wire encoding)", () => {
  it("round-trips arbitrary bytes including padding edges", () => {
    const cases = [
      new Uint8Array([]),
      new Uint8Array([0x00]),
      new Uint8Array([0xff, 0xfe, 0xfd]),
      new Uint8Array(32).map((_, i) => i & 0xff),
    ];
    for (const sample of cases) {
      const encoded = bytesToBase64Url(sample);
      const decoded = base64UrlToBytes(encoded);
      expect(decoded).toEqual(sample);
    }
  });

  it("uses the URL-safe alphabet (no + or / or =)", () => {
    const encoded = bytesToBase64Url(
      new Uint8Array([0xfb, 0xff, 0xfe]),
    );
    expect(encoded).not.toMatch(/[+/=]/);
  });
});

// ---------------------------------------------------------------------------
// Network seams — login / enrol / sign-out / mutate
// ---------------------------------------------------------------------------

/** Sign in to a fresh account over mocked requests. */
async function signIn(vault: VaultCleartext = EMPTY_VAULT) {
  const account = await makeAccount("pw", vault);
  vi.spyOn(apiModule, "loginParamsRequest").mockResolvedValue(account.params);
  vi.spyOn(apiModule, "loginRequest").mockResolvedValue(account.login);
  await loginUser("pat", "pw");
  return account;
}

describe("loginUser", () => {
  it("derives auth_proof + KEK, posts, decrypts, hydrates the cache", async () => {
    const cleartext: VaultCleartext = {
      providers: {
        anthropic: { value: "sk-ant-vault", updated_at: "2026-01-01T00:00:00Z" }, // pragma: allowlist secret
      },
      edgar: null,
    };
    const account = await makeAccount("correct horse", cleartext, { userId: 42 });
    const loginParamsSpy = vi
      .spyOn(apiModule, "loginParamsRequest")
      .mockResolvedValue(account.params);
    const loginSpy = vi
      .spyOn(apiModule, "loginRequest")
      .mockResolvedValue(account.login);

    const session = await loginUser("pat", "correct horse");

    expect(loginParamsSpy).toHaveBeenCalledWith("pat");
    expect(loginSpy).toHaveBeenCalledTimes(1);
    const sent = loginSpy.mock.calls[0]?.[0];
    expect(sent?.username).toBe("pat");
    // auth_proof is 32 raw bytes → 43 base64url chars (no padding).
    expect(sent?.auth_proof).toMatch(/^[A-Za-z0-9_-]+$/);
    expect(sent?.auth_proof.length).toBe(43);
    // The password MUST NOT appear anywhere on the wire payload.
    expect(JSON.stringify(sent)).not.toContain("correct horse");

    expect(session.userId).toBe(42);
    expect(session.username).toBe("pat");
    expect(isUnlocked()).toBe(true);
    expect(snapshot()?.providers.anthropic?.value).toBe("sk-ant-vault"); // pragma: allowlist secret
  });

  it("does not hydrate the cache on a refused login", async () => {
    vi.spyOn(apiModule, "loginParamsRequest").mockResolvedValue(
      (await makeAccount("pw")).params,
    );
    vi.spyOn(apiModule, "loginRequest").mockRejectedValue(
      new apiModule.ApiError(401, "login_refused", "Login refused."),
    );
    await expect(loginUser("pat", "wrong")).rejects.toBeInstanceOf(
      apiModule.ApiError,
    );
    expect(isUnlocked()).toBe(false);
    expect(snapshot()).toBeNull();
  });
});

describe("enrolUser", () => {
  it("ships fresh salt + ciphertext, never the password", async () => {
    const enrolSpy = vi.spyOn(apiModule, "enrolUserRequest").mockResolvedValue({
      enrolled: true,
      user_id: 7,
      username: "newcomer",
    });
    const result = await enrolUser("token-abc", "hunter2 hunter2");
    expect(result).toEqual({ user_id: 7, username: "newcomer" });
    const sent = enrolSpy.mock.calls[0]?.[0];
    expect(sent?.token).toBe("token-abc");
    expect(sent?.kdf_algo).toBe("pbkdf2-sha256");
    // Exactly what the server demands at least: less is refused with 422 (D4).
    expect(sent?.pbkdf2_iterations).toBe(
      openapi.components.schemas.EnrolmentCompleteRequest.properties
        .pbkdf2_iterations.minimum,
    );
    // 16-byte salt → 22 base64url chars (no padding).
    expect(sent?.salt_m.length).toBe(22);
    expect(sent?.auth_proof.length).toBe(43);
    // Version, nonce, key and tag: 61 bytes → 82 base64url chars.
    expect(sent?.locked_data_key.length).toBe(82);
    expect(JSON.stringify(sent)).not.toContain("hunter2 hunter2");
  });

  it("[D11] refuses a password the rules do not allow, and sends nothing", async () => {
    const enrolSpy = vi.spyOn(apiModule, "enrolUserRequest");
    await expect(enrolUser("token", "fourteen-chars")).rejects.toThrow(
      PasswordRefusedError,
    );
    expect(enrolSpy).not.toHaveBeenCalled();
  });

  it("does not hydrate the in-memory cache (login is the only seam)", async () => {
    vi.spyOn(apiModule, "enrolUserRequest").mockResolvedValue({
      enrolled: true,
      user_id: 1,
      username: "pat",
    });
    await enrolUser("token", "correct-horse-battery");
    expect(isUnlocked()).toBe(false);
  });
});

describe("mutateVault", () => {
  it("refuses when the vault is locked", async () => {
    await expect(
      mutateVault((v) => v),
    ).rejects.toThrow(/locked/i);
  });

  it("re-encrypts + posts; mutates the local cache on success", async () => {
    const account = await signIn();
    const updateSpy = vi
      .spyOn(apiModule, "updateVaultRequest")
      .mockResolvedValue({ updated: true });

    await mutateVault((current) => ({
      ...current,
      providers: {
        ...current.providers,
        openai: { value: "sk-fresh", updated_at: "2026-05-26T00:00:00Z" }, // pragma: allowlist secret
      },
    }));

    expect(updateSpy).toHaveBeenCalledTimes(1);
    const sent = updateSpy.mock.calls[0]?.[0];
    // It names the vault it replaces and brings a nonce of its own.
    const replaced = base64UrlToBytes(account.login.ciphertext_vault);
    expect(sent?.replaces).toBe(bytesToBase64Url(replaced.subarray(1, 13)));
    const stored = base64UrlToBytes(sent?.ciphertext_vault ?? "");
    expect(stored.subarray(1, 13)).not.toEqual(replaced.subarray(1, 13));
    expect(readProviders().openai?.value).toBe("sk-fresh"); // pragma: allowlist secret
  });

  it("rolls back the local cache when the upload fails", async () => {
    await signIn({
      providers: { keep: { value: "x", updated_at: "2026-01-01T00:00:00Z" } },
      edgar: null,
    });

    vi.spyOn(apiModule, "updateVaultRequest").mockRejectedValue(
      new apiModule.ApiError(500, "database_error", "fail"),
    );

    await expect(
      mutateVault((v) => ({ ...v, providers: {} })),
    ).rejects.toBeInstanceOf(apiModule.ApiError);
    // Original entry survives the failed update.
    expect(readProviders().keep?.value).toBe("x");
  });
});

describe("EDGAR identity slot", () => {
  it("is `null` while locked", () => {
    expect(readEdgarIdentity()).toBeNull();
  });

  it("flows through mutateVault unchanged", async () => {
    await signIn();

    vi.spyOn(apiModule, "updateVaultRequest").mockResolvedValue({ updated: true });
    await mutateVault((current) => ({
      ...current,
      edgar: { name: "Pat", email: "pat@example.com" },
    }));

    expect(readEdgarIdentity()).toEqual({ name: "Pat", email: "pat@example.com" });
  });
});

describe("signOutUser", () => {
  it("wipes local state BEFORE the network call (network failure cannot leak state)", async () => {
    await signIn();
    expect(isUnlocked()).toBe(true);

    let wasUnlockedDuringNetworkCall = true;
    vi.spyOn(apiModule, "signOutRequest").mockImplementation(async () => {
      wasUnlockedDuringNetworkCall = isUnlocked();
      return { cleared: true };
    });
    await signOutUser();
    expect(wasUnlockedDuringNetworkCall).toBe(false);
    expect(isUnlocked()).toBe(false);
    expect(snapshot()).toBeNull();
  });

  it("survives a 502 from the sign-out endpoint", async () => {
    await signIn();

    vi.spyOn(apiModule, "signOutRequest").mockRejectedValue(
      new apiModule.ApiError(502, "backend_unreachable", "x"),
    );
    // Wiped here, and honest that the server's session is still open.
    await expect(signOutUser()).resolves.toBe(false);
    expect(isUnlocked()).toBe(false);
  });
});

describe("signOutUser, the server's answer", () => {
  it("[D2] ends every session with everywhere, one without", async () => {
    const one = vi.spyOn(apiModule, "signOutRequest").mockResolvedValue({ cleared: true });
    const all = vi.spyOn(apiModule, "signOutEverywhereRequest").mockResolvedValue({ ended: 3 });
    await expect(signOutUser(true)).resolves.toBe(true);
    expect([one.mock.calls.length, all.mock.calls.length]).toEqual([0, 1]);
    await expect(signOutUser()).resolves.toBe(true);
    expect([one.mock.calls.length, all.mock.calls.length]).toEqual([1, 1]);
  });

  it("[D2] counts a session that had already ended as signed out", async () => {
    vi.spyOn(apiModule, "signOutEverywhereRequest").mockRejectedValue(
      new apiModule.ApiError(401, "session_required", "x"),
    );
    await expect(signOutUser(true)).resolves.toBe(true);
  });
});

describe("subscribe", () => {
  it("fires listeners on every mutation including sign-out", async () => {
    const seen: Array<VaultCleartext | null> = [];
    const unsub = subscribe((snap) => {
      seen.push(snap);
    });
    vi.spyOn(apiModule, "signOutRequest").mockResolvedValue({ cleared: true });
    await signIn();
    await signOutUser();
    unsub();
    // At minimum: one notify after login (snapshot is the new vault),
    // one after sign-out (snapshot is null).
    expect(seen.length).toBeGreaterThanOrEqual(2);
    expect(seen[seen.length - 1]).toBeNull();
  });
});

describe("changePassword", () => {
  it("rotates salt + KEK and ships the new ciphertext atomically", async () => {
    const account = await signIn({
      providers: { openai: { value: "keep-me", updated_at: "2026-01-01T00:00:00Z" } },
      edgar: null,
    });
    vi.spyOn(apiModule, "readVaultRequest").mockResolvedValue(account.login);
    const changeSpy = vi
      .spyOn(apiModule, "changePasswordRequest")
      .mockResolvedValue({
        rotated: true,
        vault_unlock: bytesToBase64Url(new Uint8Array(32).fill(7)),
      });
    // The rules for a new password hold here too; nothing is sent.
    for (const refused of ["fourteen-chars", "passwordpassword"]) {
      await expect(changePassword("pw", refused)).rejects.toThrow(
        PasswordRefusedError,
      );
    }
    expect(changeSpy).not.toHaveBeenCalled();
    await changePassword("pw", "new-horse-battery");

    const sent = changeSpy.mock.calls[0]?.[0];
    expect(sent?.auth_proof_old).toMatch(/^[A-Za-z0-9_-]+$/);
    expect(sent?.auth_proof_new).toMatch(/^[A-Za-z0-9_-]+$/);
    expect(sent?.auth_proof_old).not.toBe(sent?.auth_proof_new);
    // New salt is freshly minted — different from the old one.
    expect(sent?.salt_m).not.toBe(account.params.salt_m);
    expect(sent?.kdf_algo).toBe("pbkdf2-sha256");
    // Only the copy of the data key travels, and the new password opens it (D11).
    expect(sent).not.toHaveProperty("ciphertext_vault");
    const { kek } = await derivePasswordMaterial(
      "new-horse-battery",
      base64UrlToBytes(sent?.salt_m ?? ""),
      sent?.pbkdf2_iterations ?? 0,
    );
    const copy = base64UrlToBytes(sent?.locked_data_key ?? "");
    expect(await openDataKey(kek, DOMAINS.passwordCopy, copy)).toEqual(account.dataKey);
    // The person stays signed in, with the vault still open.
    expect(snapshot()?.providers.openai?.value).toBe("keep-me");

        expect(JSON.stringify(sent)).not.toContain("new-horse-battery");
  });
});

// ---------------------------------------------------------------------------
// Across page loads, tabs and accounts, against a fake server (D8, D11, D61)
// ---------------------------------------------------------------------------

const KEY = (value: string) => ({ value, updated_at: "2026-01-01T00:00:00Z" });

describe("the vault across page loads", () => {
  let backend: FakeBackend;
  let databases: BrowserDatabases;

  const record = (): unknown =>
    databases.get("sec-gs-vault")?.get("locked-data-key")?.get("current");

  beforeEach(async () => {
    backend = new FakeBackend();
    databases = installIndexedDb();
    backend.add(
      await makeAccount("pw", { providers: { openai: KEY("sk-kept") }, edgar: null }),
    );
  });

  async function signedInTab() {
    const tab = await openTab();
    await tab.loginUser("pat", "pw");
    return tab;
  }

  it("[D8] a reload keeps it unlocked, without a password", async () => {
    await signedInTab();
    const signIns = backend.bodies("POST auth/login").length;
    for (let load = 0; load < 2; load += 1) {
      const reloaded = await openTab();
      expect(reloaded.isUnlocked()).toBe(false);
      await expect(reloaded.restoreVault()).resolves.toBe(true);
      expect(reloaded.readProviders().openai?.value).toBe("sk-kept");
      expect(reloaded.currentSession()).toEqual({ userId: 1, username: "pat" });
    }
    expect(backend.bodies("POST auth/login").length).toBe(signIns);
  });

  it("[D8] stores one locked copy in this browser and nothing else", async () => {
    await signedInTab();
    expect([...databases.keys()]).toEqual(["sec-gs-vault"]);
    expect([...databases.get("sec-gs-vault")!.keys()]).toEqual(["locked-data-key"]);
    expect([...databases.get("sec-gs-vault")!.get("locked-data-key")!.keys()]).toEqual([
      "current",
    ]);
    const copy = record() as Uint8Array;
    expect(copy.length).toBe(61);
    expect(Buffer.from(copy).includes(Buffer.from(backend.account().dataKey))).toBe(false);
    expect(window.localStorage.length + window.sessionStorage.length).toBe(0);
    // The server never saw the copy, and the copy is not the server's either.
    const seen = JSON.stringify(backend.sent);
    expect(seen).not.toContain(bytesToBase64Url(copy));
    expect(seen).not.toContain(bytesToBase64Url(backend.account().dataKey));
    expect(bytesToBase64Url(copy)).not.toBe(backend.account().login.locked_data_key);
  });

  it("[D8] signing out deletes the copy and locks the other tabs", async () => {
    const other = await signedInTab();
    const tab = await openTab();
    await tab.restoreVault();
    await tab.signOutUser();
    expect(record()).toBeUndefined();
    await vi.waitFor(() => {
      expect(other.isUnlocked()).toBe(false);
    });
    await expect((await openTab()).restoreVault()).resolves.toBe(false);
  });

  it("[D8] a copy left behind is useless once the session has ended", async () => {
    // Signed out from another device, disabled, expired: the piece is gone.
    await signedInTab();
    backend.session = null;
    expect(record()).toBeInstanceOf(Uint8Array);
    await expect((await openTab()).restoreVault()).resolves.toBe(false);
    // Nor does a later session's piece open it.
    const old = record();
    await signedInTab();
    databases.get("sec-gs-vault")!.get("locked-data-key")!.set("current", old);
    const tab = await openTab();
    await expect(tab.restoreVault()).resolves.toBe(false);
    expect(tab.isUnlocked()).toBe(false);
  });

  it("[D8] an open tab locks when the server says the session has ended", async () => {
    const tab = await signedInTab();
    backend.session = null;
    await expect(tab.mutateVault((vault) => vault)).rejects.toMatchObject({
      code: "session_required",
    });
    expect(tab.isUnlocked()).toBe(false);
  });

  it("[D74] an outage on a page load is an error, never a sign-out", async () => {
    await signedInTab();
    backend.down = { status: 503, error: "database_unavailable" };
    const tab = await openTab();
    await expect(tab.restoreVault()).rejects.toMatchObject({ status: 503 });
    backend.down = null;
    await expect(tab.restoreVault()).resolves.toBe(true);
  });

  it("[D11] a password change re-locks one small copy, here and for later", async () => {
    const other = await signedInTab();
    const tab = await openTab();
    await tab.restoreVault();
    const before = record();
    const vault = backend.account().login.ciphertext_vault;
    await tab.changePassword("pw", "new-horse-battery");
    expect(backend.account().login.ciphertext_vault).toBe(vault);
    expect(record()).not.toEqual(before);
    // This browser goes on, its other tab included; the old copy opens nothing.
    await expect((await openTab()).restoreVault()).resolves.toBe(true);
    await other.mutateVault((v) => ({ ...v, edgar: { name: "Pat", email: "p@x.org" } }));
    databases.get("sec-gs-vault")!.get("locked-data-key")!.set("current", before);
    await expect((await openTab()).restoreVault()).resolves.toBe(false);
    // The new password opens the vault; the old one does not sign in.
    const later = await openTab();
    await expect(later.loginUser("pat", "pw")).rejects.toMatchObject({ status: 401 });
    await later.loginUser("pat", "new-horse-battery");
    expect(later.readProviders().openai?.value).toBe("sk-kept");
  });

  it("[D11] a refused password change leaves everything as it was", async () => {
    const tab = await signedInTab();
    await expect(tab.changePassword("wrong", "new-horse-battery")).rejects.toMatchObject({
      code: "password_change_refused",
    });
    expect(tab.isUnlocked()).toBe(true);
    await expect((await openTab()).restoreVault()).resolves.toBe(true);
  });

  it("[D8] works for one tab when the browser refuses to store", async () => {
    vi.stubGlobal("indexedDB", {
      open: () => {
        throw new Error("SecurityError");
      },
    });
    const tab = await signedInTab();
    expect(tab.readProviders().openai?.value).toBe("sk-kept");
    await tab.changePassword("pw", "new-horse-battery");
    await expect((await openTab()).restoreVault()).resolves.toBe(false);
    await expect(tab.signOutUser()).resolves.toBe(true);
  });

  it("[D8] keeps what two tabs changed at the same time", async () => {
    const first = await signedInTab();
    const second = await openTab();
    await second.restoreVault();
    const add = (name: string) => (vault: VaultCleartext) => ({
      ...vault,
      providers: { ...vault.providers, [name]: KEY(name) },
    });
    await first.mutateVault(add("anthropic"));
    // `second` still shows the vault from before.
    await second.mutateVault(add("gemini"));
    expect(Object.keys(second.readProviders())).toEqual(["openai", "anthropic", "gemini"]);
    // Within one tab as well.
    await Promise.all([first.mutateVault(add("a")), first.mutateVault(add("b"))]);
    const reloaded = await openTab();
    await reloaded.restoreVault();
    expect(Object.keys(reloaded.readProviders()).sort()).toEqual(
      ["a", "anthropic", "b", "gemini", "openai"],
    );
  });

  it("[D3] a tab locks when somebody else signs in on this browser", async () => {
    backend.add(await makeAccount("bobs", EMPTY_VAULT, { userId: 2, username: "bob" }));
    const pats = await signedInTab();
    // Without the message between tabs, the first write finds out.
    vi.stubGlobal("BroadcastChannel", undefined);
    const bobs = await openTab();
    await bobs.loginUser("bob", "bobs");
    const before = backend.account("bob").login.ciphertext_vault;
    await expect(pats.mutateVault((vault) => vault)).rejects.toThrow(/locked/i);
    expect(pats.isUnlocked()).toBe(false);
    expect(backend.account("bob").login.ciphertext_vault).toBe(before);
  });

  it("[D3] never changes a password from a tab of somebody else's", async () => {
    // The copy in this browser is Bob's by then, and it opens with Bob's piece.
    backend.add(await makeAccount("bobs", EMPTY_VAULT, { userId: 2, username: "bob" }));
    const pats = await signedInTab();
    vi.stubGlobal("BroadcastChannel", undefined);
    await (await openTab()).loginUser("bob", "bobs");
    await expect(pats.changePassword("pw", "new-horse-battery")).rejects.toThrow(/locked/i);
    expect(backend.bodies("POST auth/password")).toEqual([]);
    expect(pats.isUnlocked()).toBe(false);
  });

  it("[D3] tells the other tabs who signed in", async () => {
    backend.add(await makeAccount("bobs", EMPTY_VAULT, { userId: 2, username: "bob" }));
    const pats = await signedInTab();
    const again = await signedInTab();
    await new Promise((resolve) => setTimeout(resolve, 20));
    expect([pats.isUnlocked(), again.isUnlocked()]).toEqual([true, true]);
    await (await openTab()).loginUser("bob", "bobs");
    await vi.waitFor(() => {
      expect([pats.isUnlocked(), again.isUnlocked()]).toEqual([false, false]);
    });
  });

  it("[D11] locks when the account was recovered with a new data key", async () => {
    const tab = await signedInTab();
    const recovered = await makeAccount("other");
    backend.store("pat", { ciphertext_vault: recovered.login.ciphertext_vault });
    await expect(tab.mutateVault((vault) => vault)).rejects.toThrow(/locked/i);
    expect(tab.isUnlocked()).toBe(false);
    expect(backend.account().login.ciphertext_vault).toBe(recovered.login.ciphertext_vault);
  });

  it("[D11] leaves no readable data key behind", async () => {
    const imported: { bytes: Uint8Array; extractable: boolean }[] = [];
    const original = crypto.subtle.importKey.bind(crypto.subtle);
    vi.spyOn(crypto.subtle, "importKey").mockImplementation(((
      ...args: Parameters<SubtleCrypto["importKey"]>
    ) => {
      imported.push({ bytes: args[1] as unknown as Uint8Array, extractable: args[3] });
      return original(...args);
    }) as SubtleCrypto["importKey"]);
    const { dataKey } = backend.account();
    const tab = await signedInTab();
    const reloaded = await openTab();
    await reloaded.restoreVault();
    await tab.changePassword("pw", "new-horse-battery");
    expect(imported.length).toBeGreaterThan(6);
    expect(imported.filter((key) => key.extractable)).toEqual([]);
    // The bytes were wiped after use, in every flow.
    const zeros = imported.filter((key) => key.bytes.every((byte) => byte === 0));
    expect(zeros.length).toBeGreaterThanOrEqual(2);
    expect(
      imported.filter((key) => bytesToBase64Url(key.bytes) === bytesToBase64Url(dataKey)),
    ).toEqual([]);
  });

  it("[D11] enrols with a data key of its own that the password opens", async () => {
    const sent: { ciphertext_vault: string; locked_data_key: string; salt_m: string }[] = [];
    vi.spyOn(apiModule, "enrolUserRequest").mockImplementation(async (body) => {
      sent.push(body);
      return { enrolled: true, user_id: 7, username: "new" };
    });
    const opened: string[] = [];
    for (let i = 0; i < 2; i += 1) {
      await enrolUser("token", "correct-horse-battery");
      const { salt_m, locked_data_key, ciphertext_vault } = sent[i]!;
      const { kek } = await derivePasswordMaterial(
        "correct-horse-battery",
        base64UrlToBytes(salt_m),
        600_000,
      );
      const copy = base64UrlToBytes(locked_data_key);
      const dataKey = await openDataKey(kek, DOMAINS.passwordCopy, copy);
      const vault = base64UrlToBytes(ciphertext_vault);
      expect(await decryptVault(await importKey(dataKey), vault)).toEqual(EMPTY_VAULT);
      // The password's own key opens the copy and nothing else.
      await expect(decryptVault(kek, vault)).rejects.toThrow();
      opened.push(bytesToBase64Url(dataKey));
    }
    expect(opened[0]).not.toBe(opened[1]);
  });

  it("[D61] [D134] gives the organisation a copy only when the server asks", async () => {
    await signedInTab();
    expect(backend.bodies("POST auth/escrow")).toEqual([]);

    const pair = await crypto.subtle.generateKey(
      {
        name: "RSA-OAEP",
        modulusLength: 3072,
        publicExponent: new Uint8Array([1, 0, 1]),
        hash: "SHA-256",
      },
      true,
      ["encrypt", "decrypt"],
    );
    const spki = new Uint8Array(await crypto.subtle.exportKey("spki", pair.publicKey));
    backend.store("pat", { recovery_public_key: bytesToBase64Url(spki) });
    await signedInTab();
    const [body] = backend.bodies("POST auth/escrow");
    const copy = base64UrlToBytes(body?.escrow_data_key as string);
    const label = new Uint8Array([
      ...new TextEncoder().encode(DOMAINS.escrowCopy),
      0,
      1,
    ]);
    const opened = await crypto.subtle.decrypt(
      { name: "RSA-OAEP", label },
      pair.privateKey,
      copy.subarray(33) as BufferSource,
    );
    expect(new Uint8Array(opened)).toEqual(backend.account().dataKey);

    // A key the browser cannot use must not keep the person out.
    backend.store("pat", { recovery_public_key: "bm90LWEta2V5" });
    expect((await signedInTab()).isUnlocked()).toBe(true);
  });
});
