// Signing out, and what the page shows meanwhile (D130).
//
// Signing out locks the vault before it asks the server, and a locked vault closes the
// app. So the state lives here and `LoginGate` shows it: a component inside the app is
// gone by the time the answer arrives (SV-F20).

import { isUnlocked, signOutUser, subscribe } from "@/lib/user-vault";

/** `failed`: the server did not confirm, so the session may still be open. */
export type SignOutState = "none" | "running" | "failed";

let state: SignOutState = "none";
let everywhere = false;
const listeners = new Set<() => void>();

function set(next: SignOutState): void {
  state = next;
  for (const listener of listeners) {
    listener();
  }
}

// Somebody signed in again, here or in another tab: the old sign-out is history.
subscribe(() => {
  if (state !== "none" && isUnlocked()) {
    set("none");
  }
});

export function signOutState(): SignOutState {
  return state;
}

export function onSignOutChange(listener: () => void): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

/** End this browser's session, or every one of the account, and load the page anew. */
export async function signOut(all: boolean): Promise<void> {
  if (state === "running") {
    return;
  }
  everywhere = all;
  set("running");
  if (!(await signOutUser(everywhere))) {
    // The session has no time limit by default, so it is still open. Say so
    // instead of showing a sign-in form that looks like a sign-out.
    set("failed");
    return;
  }
  // The HARD navigation is load-bearing and must NOT become `router.push()`.
  // `user-vault.ts` held the data key and the decrypted provider-key map in MODULE
  // MEMORY; only a full document teardown is sure to discard them. A soft client-side
  // navigation keeps the module graph alive, so they could survive "sign out" in the
  // tab's JS heap.
  // eslint-disable-next-line @next/next/no-location-assign-relative-destination -- see above: full teardown of in-memory vault state
  window.location.assign("/");
}

/** Try the failed sign-out again, as the person asked for it. */
export function signOutAgain(): Promise<void> {
  return signOut(everywhere);
}
