// The rules for a new password (D11).
//
// They run here and nowhere else: the server never sees a password, so it cannot
// check one. `user-vault.ts` calls them on both paths that set a password. They
// guard people against a weak choice; they are not a control against a person who
// changes their own browser's code, whose own vault is all that would suffer.
//
// The password also locks the vault. Somebody who steals the database and the
// server's secret files can guess at both offline, so length is the protection that
// counts.
// There are no rules about digits or symbols.

import { COMMON_PASSWORDS } from "@/lib/common-passwords";

export const MIN_PASSWORD_LENGTH = 15;

/** What must be left of a password once the names below are taken out of it. */
const MIN_OWN_CHARACTERS = 8;

/** The names an attacker tries first for this product, longest first. */
const PRODUCT_WORDS = ["secgenerativesearch", "generativesearch"] as const;

/** A new password that the rules refuse. The message is safe to show. */
export class PasswordRefusedError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "PasswordRefusedError";
  }
}

const lettersAndDigits = (text: string): string =>
  text.toLowerCase().replace(/[^\p{L}\p{N}]/gu, "");

/** Why *password* cannot be used, in words for its owner, or `null` if it can. */
export function passwordProblem(
  password: string,
  username: string | null,
): string | null {
  // Characters as a person counts them, not UTF-16 units.
  if (Array.from(password).length < MIN_PASSWORD_LENGTH) {
    return `Password must be at least ${MIN_PASSWORD_LENGTH} characters.`;
  }
  if (COMMON_PASSWORDS.has(password.toLowerCase())) {
    return "This password is too common. Choose another.";
  }
  // The username, the part of an e-mail address before the "@", and that part's
  // words, longest first so that a word never breaks up the name it is in.
  const whole = username ?? "";
  const local = whole.split("@")[0] ?? "";
  const names = [whole, local, ...local.split(/[._+-]/)]
    .map(lettersAndDigits)
    .filter((name) => name.length >= 3)
    .sort((a, b) => b.length - a.length);
  const plain = lettersAndDigits(password);
  const own = [...names, ...PRODUCT_WORDS].reduce(
    (rest, name) => rest.replaceAll(name, ""),
    plain,
  );
  if (own !== plain && own.length < MIN_OWN_CHARACTERS) {
    return "This password is mostly your username or the product's name. Choose another.";
  }
  return null;
}

/** Throws `PasswordRefusedError` for a password the rules do not allow. */
export function requireAcceptablePassword(
  password: string,
  username: string | null,
): void {
  const problem = passwordProblem(password, username);
  if (problem !== null) {
    throw new PasswordRefusedError(problem);
  }
}

/**
 * The username an enrolment link is for, read from its token without checking
 * the signature: only the password rules use it, and the server decides whether
 * the link is good. `null` when the token does not have the expected shape.
 */
export function usernameFromEnrolmentToken(token: string): string | null {
  const payload = token.split(".")[1];
  if (payload === undefined) {
    return null;
  }
  try {
    const text = atob(payload.replaceAll("-", "+").replaceAll("_", "/"));
    return text.includes("|") ? (text.split("|")[0] ?? null) : null;
  } catch {
    return null;
  }
}
