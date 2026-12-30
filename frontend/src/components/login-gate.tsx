"use client";

// User-tier login gate.
//
// The one way into the app: a personal account (D1). Signing in also opens
// the person's vault.
//
// Lifecycle
// ---------
//   - Mount: open the vault again with this browser's copy of its key
//     (`restoreVault`, D8). If that takes a sign-in, probe it by hitting
//     `/api/auth/login-params` for `__probe__`. A failure shows its message
//     above the form. The app never opens without an account, because the
//     backend refuses every page's requests without one (rule A).
//   - Retry: the server answered "too many requests" (D4), or could not say
//     whether the session is alive (D74). Asks to try again instead of showing
//     a sign-in form to somebody who may be signed in.
//   - Locked: render the username + password form. Submission derives
//     `auth_proof` + KEK in the tab, POSTs `/api/auth/login`, opens the
//     data key and the vault, and hydrates the in-memory cache. The password
//     React state is wiped the moment `loginUser` resolves. The form also
//     comes back when the session ends while the page is open.
//   - Signing out: says so until the server has confirmed it, and says when it
//     did not, with a way to try again. Never the sign-in form, which would look
//     like a sign-out (D130).
//   - Unlocked: render children. The unlocked status is derived from
//     the user-vault subscription at render time — no shadow state.
//
// What never crosses the wire
// ---------------------------
// The password is consumed once by `loginUser` (which feeds it into
// PBKDF2 client-side) and then dropped — both via the cleared React
// state AND by the function never holding a long-lived reference. The
// derived KEK lives only as long as that call.

import Link from "next/link";
import {
  useCallback,
  useEffect,
  useId,
  useState,
  useSyncExternalStore,
  type FormEvent,
  type JSX,
  type ReactNode,
} from "react";

import { ApiError, loginParamsRequest } from "@/lib/api";
import { onSignOutChange, signOutAgain, signOutState } from "@/lib/sign-out";
import {
  isUnlocked,
  loginUser,
  restoreVault,
  snapshot,
  subscribe,
} from "@/lib/user-vault";

// `unlocked` is derived from the vault subscription at render time,
// so this enum carries only the states that come from the probe.
type ProbeStatus = "probing" | "retry" | "locked";

interface LoginGateProps {
  children: ReactNode;
}

function getSnapshot(): boolean {
  return isUnlocked();
}

/** What went wrong, and a button to try the same again. */
function TryAgain({
  children,
  onClick,
}: {
  children: ReactNode;
  onClick: () => void;
}): JSX.Element {
  return (
    <main className="flex min-h-screen items-center justify-center px-6">
      <div className="w-full max-w-md space-y-4 rounded-lg border border-slate-200 bg-white p-6 shadow">
        <p className="text-sm text-slate-700" role="alert">
          {children}
        </p>
        <button
          type="button"
          onClick={onClick}
          className="w-full rounded bg-slate-900 px-3 py-2 text-sm font-medium text-white hover:bg-slate-800"
        >
          Try again
        </button>
      </div>
    </main>
  );
}

export function LoginGate({ children }: LoginGateProps): JSX.Element {
  // Subscribe to vault state so a successful login (or sign-out from
  // AppShell) re-renders without prop drilling. The bool comes from
  // `isUnlocked()` and flips synchronously with module-level state.
  const vaultUnlocked = useSyncExternalStore(
    (listener) => subscribe(() => listener()),
    getSnapshot,
    () => false,
  );

  const signingOut = useSyncExternalStore(
    onSignOutChange,
    signOutState,
    () => "none" as const,
  );

  const [probe, setProbe] = useState<ProbeStatus>("probing");
  const [attempt, setAttempt] = useState(0);
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const usernameFieldId = useId();
  const passwordFieldId = useId();

  // ---------------------------------------------------------------------
  // Open the vault again, or figure out whether signing in is available.
  // ---------------------------------------------------------------------
  useEffect(() => {
    let cancelled = false;
    const fail = (status: ProbeStatus, exc: unknown): void => {
      if (cancelled) {
        return;
      }
      setProbe(status);
      setErrorMessage(
        exc instanceof ApiError ? exc.message : "Could not reach the backend.",
      );
    };
    void (async () => {
      try {
        if (await restoreVault()) {
          // Behind the open app: what to show if the vault locks later.
          if (!cancelled) {
            setProbe("locked");
          }
          return;
        }
      } catch (exc) {
        fail("retry", exc);
        return;
      }
      try {
        // Username is the literal "__probe__"; the backend returns a
        // deterministic decoy salt for unknown usernames, so a 200 is
        // the "sign-in works" signal regardless of any real user.
        await loginParamsRequest("__probe__");
        if (!cancelled) {
          setProbe("locked");
        }
      } catch (exc) {
        // Locked, with the reason, so the operator can see what is wrong.
        fail(
          exc instanceof ApiError && exc.status === 429 ? "retry" : "locked",
          exc,
        );
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [attempt]);

  const handleSubmit = useCallback(
    async (event: FormEvent<HTMLFormElement>) => {
      event.preventDefault();
      if (submitting) {
        return;
      }
      setSubmitting(true);
      setErrorMessage(null);
      // Capture password into a local const, then clear React state
      // immediately so the React render tree never re-snapshots the
      // raw password value after this point. The local const is
      // garbage-collected at function exit.
      const pwd = password;
      setPassword("");
      try {
        await loginUser(username, pwd);
        // `useSyncExternalStore` picks up the vault unlock on the next
        // tick; we also clear the username field so a screenshot taken
        // on the dashboard does not leak it back into the gate state.
        setUsername("");
      } catch (exc) {
        if (exc instanceof ApiError) {
          // The backend's `login_refused` envelope is intentionally
          // opaque (no enumeration of unknown user vs wrong proof vs
          // locked). Surface it verbatim — never echo the username.
          setErrorMessage(
            exc.hint !== undefined && exc.hint !== ""
              ? `${exc.message} ${exc.hint}`
              : exc.message,
          );
        } else {
          setErrorMessage("Network error — backend unreachable");
        }
      } finally {
        setSubmitting(false);
      }
    },
    [password, submitting, username],
  );

  if (vaultUnlocked) {
    return <>{children}</>;
  }

  if (signingOut === "failed") {
    return (
      <TryAgain
        onClick={() => {
          void signOutAgain();
        }}
      >
        The server did not confirm the sign-out, so you may still be signed in on
        this browser.
      </TryAgain>
    );
  }

  if (signingOut === "running" || probe === "probing") {
    return (
      <div className="flex min-h-screen items-center justify-center">
        <p className="text-sm text-slate-500" role="status">
          {signingOut === "running" ? "Signing out…" : "Checking authentication…"}
        </p>
      </div>
    );
  }

  if (probe === "retry") {
    return (
      <TryAgain
        onClick={() => {
          setErrorMessage(null);
          setProbe("probing");
          setAttempt((count) => count + 1);
        }}
      >
        {errorMessage}
      </TryAgain>
    );
  }

  // probe === "locked"
  return (
    <main className="flex min-h-screen items-center justify-center px-6">
      <form
        onSubmit={(event) => {
          void handleSubmit(event);
        }}
        className="w-full max-w-md space-y-4 rounded-lg border border-slate-200 bg-white p-6 shadow"
        aria-label="User sign-in"
      >
        <header className="space-y-1">
          <h1 className="text-lg font-semibold tracking-tight">Sign in</h1>
          <p className="text-sm text-slate-600">
            Your password unlocks your provider keys and EDGAR identity on
            this browser until you sign out. The server never sees the password.
          </p>
        </header>

        <div className="space-y-1">
          <label
            htmlFor={usernameFieldId}
            className="block text-sm font-medium text-slate-700"
          >
            Username
          </label>
          <input
            id={usernameFieldId}
            type="text"
            value={username}
            onChange={(event) => {
              setUsername(event.target.value);
            }}
            autoComplete="username"
            required
            maxLength={64}
            className="w-full rounded border border-slate-300 px-3 py-2 text-sm focus:border-slate-500 focus:outline-none"
          />
        </div>

        <div className="space-y-1">
          <label
            htmlFor={passwordFieldId}
            className="block text-sm font-medium text-slate-700"
          >
            Password
          </label>
          <input
            id={passwordFieldId}
            type="password"
            value={password}
            onChange={(event) => {
              setPassword(event.target.value);
            }}
            autoComplete="current-password"
            required
            className="w-full rounded border border-slate-300 px-3 py-2 text-sm focus:border-slate-500 focus:outline-none"
          />
        </div>

        {errorMessage !== null ? (
          <p
            className="rounded border border-red-200 bg-red-50 px-3 py-2 text-sm text-red-700"
            role="alert"
          >
            {errorMessage}
          </p>
        ) : null}

        <button
          type="submit"
          disabled={submitting}
          className="w-full rounded bg-slate-900 px-3 py-2 text-sm font-medium text-white hover:bg-slate-800 disabled:opacity-50"
        >
          {submitting ? "Signing in…" : "Sign in"}
        </button>

        <p className="text-center text-xs text-slate-500">
          Have an enrolment link?{" "}
          <Link href="/enrol" className="underline hover:text-slate-700">
            Complete enrolment
          </Link>
        </p>
      </form>
    </main>
  );
}

// Re-export for tests so they can read the vault snapshot without
// reaching into the user-vault module.
export const _internals = { snapshot } as const;
