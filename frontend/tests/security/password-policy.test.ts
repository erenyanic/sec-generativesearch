// The rules for a new password (D11). The server never sees a password, so these
// checks in the browser are the only ones there are.

import { describe, expect, it } from "vitest";

import { COMMON_PASSWORDS } from "@/lib/common-passwords";
import {
  MIN_PASSWORD_LENGTH,
  passwordProblem,
  usernameFromEnrolmentToken,
} from "@/lib/password-policy";

describe("passwordProblem", () => {
  it("[D11] wants 15 characters, counted as a person counts them", () => {
    expect(MIN_PASSWORD_LENGTH).toBe(15);
    expect(passwordProblem("fourteen-chars", null)).toMatch(/at least 15/);
    expect(passwordProblem("fifteen-letters", null)).toBeNull();
    // Eight emoji are sixteen UTF-16 units.
    expect(passwordProblem("🐎".repeat(8), null)).toMatch(/at least 15/);
  });

  it.each(["123456789012345", "passwordpassword", "QwertyuiopAsdfgh"])(
    "[D11] refuses the well-known %s in any case",
    (password) => {
      expect(passwordProblem(password, null)).toMatch(/too common/);
    },
  );

  it.each([
    ["ada.lovelace@example.com", "Ada.Lovelace2026"],
    ["ada.lovelace@example.com", "ada-lovelace@example.com!"],
    ["ada.lovelace+sec@example.com", "Ada.Lovelace2026"], // without the tag
    ["ada.lovelace@example.com", "LovelaceLovelace1"], // one word of it
    ["bob", "bob-bob-bob-bob-bob"],
    ["bob", "SecGenerativeSearch1"],
  ])("[D11] refuses one built from a name: %s, %s", (username, password) => {
    expect(passwordProblem(password, username)).toMatch(/mostly your username/);
  });

  it.each([
    ["ada.lovelace@example.com", "lovelace wrote programs"],
    ["ada", "adamantine mountain goat"], // a short name inside longer words
    ["al", "always almonds albeit"], // too short a name to mean anything
    ["bob", "correct horse battery"],
    ["bob", "----------------"], // no letters, and no name in it either
  ])("[D11] accepts an unrelated one: %s, %s", (username, password) => {
    expect(passwordProblem(password, username)).toBeNull();
  });

  it("[D11] the list holds only what the length rule lets through, in lower case", () => {
    expect(COMMON_PASSWORDS.size).toBeGreaterThan(200);
    for (const entry of COMMON_PASSWORDS) {
      expect(entry.length).toBeGreaterThanOrEqual(MIN_PASSWORD_LENGTH);
      expect(entry).toBe(entry.toLowerCase());
    }
  });
});

describe("usernameFromEnrolmentToken", () => {
  it("[D11] reads the name from the link, and gives null for anything else", () => {
    const payload = btoa("ada@example.com|user|1900000000|n").replace(/=+$/, "");
    expect(usernameFromEnrolmentToken(`v2.${payload}.sig`)).toBe("ada@example.com");
    for (const token of ["", "valid-token", "v2.%%%.sig", `v2.${btoa("no name")}.s`]) {
      expect(usernameFromEnrolmentToken(token)).toBeNull();
    }
  });
});
